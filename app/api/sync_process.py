"""
Synchronous processing API — runs in background threads, no Redis/Celery needed.
Supports FFmpeg-only features AND the full clip discovery pipeline (with NVIDIA API fallback).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.services.ingestion import (
    local_uploader,
    youtube_downloader,
    _generate_job_id,
    _safe_job_dir,
    TMP_DIR,
)
from app.services.video_processor import (
    assemble_script_video,
    burn_captions,
    burn_script_captions,
    compute_crop_dims,
    create_ken_burns_clip,
    enhance_speech_audio,
    extract_clip_previews,
    extract_clip_thumbnails,
    extract_keyframes,
    generate_random_effects,
    get_audio_duration,
    get_video_dimensions,
    get_video_duration,
    overlay_hook_text,
    process_clip_final,
    reframe_video,
    trim_video,
    upscale_video,
)
from app.workers.state import set_job_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

SYNC_FEATURES = {
    "video-editor", "enhance-speech", "ai-reframe", "upscale", "discover-clips",
    "script-to-video",
}


def _run_sync_feature(
    job_id: str, feature: str, video_path: str, options: dict
):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)

    try:
        if feature == "video-editor":
            set_job_state(job_id, {"status": "processing", "stage": "trimming"})
            duration = get_video_duration(source)
            start = float(options.get("start_time", 0))
            end = float(options.get("end_time", duration))
            if end > duration:
                end = duration
            if start >= end:
                raise ValueError(f"Invalid time range: {start}s - {end}s")
            out = output_dir / "trimmed.mp4"
            trim_video(source, start, end, out)

        elif feature == "enhance-speech":
            set_job_state(job_id, {"status": "processing", "stage": "speech_enhancement"})
            out = output_dir / "enhanced.mp4"
            enhance_speech_audio(source, out)

        elif feature == "ai-reframe":
            set_job_state(job_id, {"status": "processing", "stage": "reframing"})
            ratio = options.get("aspect_ratio", "9:16")
            out = output_dir / "reframed.mp4"
            reframe_video(source, ratio, out)

        elif feature == "upscale":
            set_job_state(job_id, {"status": "processing", "stage": "upscaling"})
            resolution = options.get("target_resolution", "1080p")
            out = output_dir / "upscaled.mp4"
            upscale_video(source, resolution, out)

        else:
            raise ValueError(f"Unknown sync feature: {feature}")

        result = {
            "status": "done",
            "output_url": f"/media/{job_id}/output/{out.name}",
        }
        set_job_state(job_id, result)
        logger.info("[%s] %s complete: %s", job_id, feature, out.name)

    except Exception as exc:
        logger.exception("[%s] %s failed: %s", job_id, feature, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})


def _run_sync_discovery(
    job_id: str,
    video_path: str,
    source_title: str,
    logo_path: str | None = None,
    logo_position: str = "top-right",
    logo_width: int | None = None,
    remove_regions: list[dict] | None = None,
):
    """Full clip discovery pipeline: transcribe → analyze → extract clips."""
    source = Path(video_path)

    try:
        # Stage 1 — Get video duration + extract keyframes
        set_job_state(job_id, {"status": "processing", "stage": "keyframe_extraction"})
        source_duration = get_video_duration(source)
        kf_interval = 3.0 if source_duration < 120 else 10.0 if source_duration < 600 else 20.0
        logger.info("[%s] Extracting keyframes (interval=%.0fs for %.0fs video)...", job_id, kf_interval, source_duration)
        keyframes = extract_keyframes(source, interval_seconds=kf_interval)

        full_text = ""
        segments_dicts: list[dict] = []

        # Stage 2 — Use a single event loop for all async NVIDIA calls

        async def _run_nvidia_stages():
            nonlocal segments_dicts, full_text
            from app.services.nvidia import nemotron

            if not segments_dicts and keyframes:
                try:
                    ai_captions = await nemotron.generate_captions_from_keyframes(
                        keyframes, source_duration
                    )
                    segments_dicts = ai_captions
                    full_text = " ".join(s.get("text", "") for s in ai_captions)
                    logger.info("[%s] Nemotron generated %d caption segments", job_id, len(ai_captions))
                except Exception as e:
                    logger.warning("[%s] Nemotron caption fallback failed: %s", job_id, e)

            set_job_state(job_id, {"status": "processing", "stage": "clip_discovery"})
            return await nemotron.discover_clips(
                job_id=job_id,
                source_title=source_title,
                source_duration=source_duration,
                keyframes_b64=keyframes,
                transcript_segments=segments_dicts,
            )

        try:
            loop = asyncio.new_event_loop()
            discovery = loop.run_until_complete(_run_nvidia_stages())
            loop.close()
            clips = discovery.clips
            content_type = discovery.content_type
            logger.info("[%s] Nemotron found %d clips", job_id, len(clips))
        except Exception as e:
            logger.warning("[%s] Nemotron unavailable, using basic split: %s", job_id, e)
            set_job_state(job_id, {"status": "processing", "stage": "clip_discovery"})
            clips, content_type = _basic_clip_split(source_duration, segments_dicts)

        # Cap clips to top 5 — processing 16+ clips takes too long
        MAX_CLIPS = 5
        if len(clips) > MAX_CLIPS:
            logger.info("[%s] Capping from %d to %d clips", job_id, len(clips), MAX_CLIPS)
            clips = clips[:MAX_CLIPS]

        # Stage 5 — Thumbnails
        set_job_state(job_id, {"status": "processing", "stage": "thumbnails"})
        thumb_dir = source.parent / "thumbnails"
        extract_clip_thumbnails(source, clips, thumb_dir)

        # Stage 6 — Preview clips (stream-copy, fast)
        set_job_state(job_id, {"status": "processing", "stage": "clip_extraction"})
        preview_dir = source.parent / "previews"
        extract_clip_previews(source, clips, preview_dir)

        # Stage 7 — Generate vertical (9:16) versions with captions
        set_job_state(job_id, {"status": "processing", "stage": "caption_generation"})
        captioned_dir = source.parent / "captioned"
        captioned_dir.mkdir(exist_ok=True)
        resolved_logo = Path(logo_path) if logo_path else None

        for clip in clips:
            preview_path = preview_dir / f"clip_{clip.clip_index:03d}.mp4"

            try:
                clip_dur = clip.source_end - clip.source_start
                orig_w, orig_h = get_video_dimensions(preview_path)
            except Exception as e:
                logger.warning("[%s] Could not probe clip %d: %s", job_id, clip.clip_index, e)
                continue

            clip_segs = [
                {
                    "start": max(0, s["start"] - clip.source_start),
                    "end": min(clip.source_end - clip.source_start, s["end"] - clip.source_start),
                    "text": s["text"],
                }
                for s in segments_dicts
                if s["end"] > clip.source_start and s["start"] < clip.source_end
            ]

            # Only vertical (9:16) — square/grid generated on-demand later
            out_path = captioned_dir / f"vertical_clip_{clip.clip_index:03d}.mp4"
            eff_w, eff_h = orig_w, orig_h
            max_h = 720
            if eff_h > max_h:
                eff_w = int(orig_w * (max_h / orig_h)) // 2 * 2
                eff_h = max_h
            cw, ch = compute_crop_dims(eff_w, eff_h, "9:16")
            effects_vf = generate_random_effects(clip_dur, cw, ch)

            try:
                process_clip_final(
                    preview_path,
                    out_path,
                    target_ratio="9:16",
                    effects_vf=effects_vf,
                    word_segments=clip_segs or None,
                    logo_path=resolved_logo,
                    logo_position=logo_position,
                    logo_width=logo_width,
                    remove_regions=remove_regions,
                )
                logger.info("[%s] Clip %d captioned", job_id, clip.clip_index)
            except Exception as e:
                logger.warning("[%s] Clip %d captioning failed: %s", job_id, clip.clip_index, e)
                import shutil
                shutil.copy2(preview_path, out_path)

        logger.info("[%s] Vertical versions created for %d clips", job_id, len(clips))

        clips_data = []
        for clip in clips:
            d = clip.model_dump()
            idx = f"{clip.clip_index:03d}"
            d["thumbnail_url"] = f"/media/{job_id}/thumbnails/thumb_{idx}.jpg"
            d["preview_url_vertical"] = f"/media/{job_id}/captioned/vertical_clip_{idx}.mp4"
            d["preview_url"] = d["preview_url_vertical"]
            d["raw_preview_url"] = f"/media/{job_id}/previews/clip_{idx}.mp4"
            clips_data.append(d)

        result = {
            "status": "done",
            "clip_count": len(clips_data),
            "content_type": content_type,
            "source_duration": source_duration,
            "clips": clips_data,
        }
        set_job_state(job_id, result)
        logger.info("[%s] Discovery complete: %d clips", job_id, len(clips_data))

    except Exception as exc:
        logger.exception("[%s] Discovery failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})


def _basic_clip_split(
    duration: float, transcript_segments: list[dict]
) -> tuple[list, str]:
    """Fallback: split video into ~30s clips when NVIDIA APIs aren't available."""
    from app.schemas.clips import ViralClip

    clip_len = 30.0
    if duration < 15:
        clip_len = duration
    num_clips = max(1, min(int(duration / clip_len), 10))

    clips = []
    for i in range(num_clips):
        start = i * clip_len
        end = min(start + clip_len, duration)
        if end - start < 5:
            continue

        transcript = " ".join(
            s["text"] for s in transcript_segments
            if s["end"] > start and s["start"] < end
        )

        clips.append(ViralClip(
            clip_index=i,
            title=f"Clip {i + 1}",
            virality_score=max(50, 95 - i * 8),
            hook_score="B",
            flow_score="B",
            value_score="B",
            trend_score="B",
            source_start=start,
            source_end=end,
            scene_analysis="Auto-segmented clip. Connect NVIDIA APIs for AI-powered viral clip discovery.",
            transcript=transcript,
        ))

    return clips, "general"


def _parse_screenplay(script_text: str) -> list[dict] | None:
    """Parse a timestamped screenplay into structured scenes."""
    import re

    script_text = script_text.replace("\u201c", '"').replace("\u201d", '"')
    script_text = script_text.replace("\u2018", "'").replace("\u2019", "'")
    script_text = script_text.replace("\u2013", "-").replace("\u2014", "-")

    time_pattern = re.compile(
        r'(\d{1,2}:\d{2})\s*[-]\s*(\d{1,2}:\d{2})'
    )

    def _ts_to_seconds(ts: str) -> float:
        parts = ts.split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return float(ts)

    all_lines = script_text.strip().split("\n")

    raw_scenes: list[dict] = []
    current_scene = None

    for line in all_lines:
        line_s = line.strip()
        if not line_s:
            continue

        tm = time_pattern.search(line_s)
        if tm:
            if current_scene:
                raw_scenes.append(current_scene)
            current_scene = {
                "_time_start": _ts_to_seconds(tm.group(1)),
                "_time_end": _ts_to_seconds(tm.group(2)),
                "_raw_lines": [],
            }
        elif current_scene is not None:
            current_scene["_raw_lines"].append(line_s)

    if current_scene and current_scene["_raw_lines"]:
        raw_scenes.append(current_scene)

    if len(raw_scenes) < 2:
        return None

    dialogue_pattern = re.compile(
        r'^([\w\s]+?):\s*"(.+?)"',
    )
    both_pattern = re.compile(
        r'^Both:\s*"(.+?)"',
    )

    result: list[dict] = []
    for i, scene in enumerate(raw_scenes):
        start = scene["_time_start"]
        end = scene["_time_end"]
        duration = max(3.0, end - start)

        dialogues: list[str] = []
        actions: list[str] = []
        characters: list[str] = []

        for line in scene["_raw_lines"]:
            bm = both_pattern.match(line)
            if bm:
                dialogues.append(bm.group(1))
                continue

            dm = dialogue_pattern.match(line)
            if dm:
                char_name = dm.group(1).strip()
                dialogue_text = dm.group(2).strip()
                dialogues.append(dialogue_text)
                if char_name not in characters:
                    characters.append(char_name)
            else:
                actions.append(line)

        narration = " ".join(dialogues) if dialogues else " ".join(actions)
        action_desc = " ".join(actions) if actions else narration

        result.append({
            "scene_index": i,
            "narration_text": narration,
            "cosmos_prompt": (
                f"3D animated characters, Pixar style. {action_desc}. "
                f"Cinematic lighting, vibrant colors, detailed render."
            ),
            "duration_seconds": duration,
            "characters": characters,
        })

    return result


def _basic_script_split(script_text: str) -> list[dict]:
    """Fallback scene split for plain text scripts."""
    import re

    screenplay = _parse_screenplay(script_text)
    if screenplay:
        return screenplay

    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', script_text) if p.strip()]
    if len(paragraphs) < 2:
        sentences = re.split(r'(?<=[.!?])\s+', script_text.strip())
        paragraphs = []
        for i in range(0, len(sentences), 3):
            chunk = " ".join(sentences[i:i + 3]).strip()
            if chunk:
                paragraphs.append(chunk)
    if not paragraphs:
        paragraphs = [script_text.strip()]

    total_words = max(1, sum(len(p.split()) for p in paragraphs))
    scenes = []
    for i, para in enumerate(paragraphs):
        words = len(para.split())
        dur = max(4.0, (words / total_words) * 105.0)
        scenes.append({
            "scene_index": i,
            "narration_text": para,
            "cosmos_prompt": para,
            "duration_seconds": dur,
        })
    return scenes


def _run_script_to_video(
    job_id: str,
    image_paths: list[str],
    script_text: str,
):
    """Script-to-video pipeline: parse → generate images → TTS → captions → assemble."""
    job_dir = TMP_DIR / job_id
    images = [Path(p) for p in image_paths]

    try:
        # Stage 1 — Parse script into structured scenes
        set_job_state(job_id, {"status": "processing", "stage": "script_processing"})

        screenplay = _parse_screenplay(script_text)
        if screenplay and len(screenplay) >= 2:
            scenes = screenplay
            logger.info("[%s] Parsed screenplay into %d scenes", job_id, len(scenes))
        else:
            try:
                from app.services.nvidia import nemotron
                loop = asyncio.new_event_loop()
                scenes = loop.run_until_complete(nemotron.script_to_scenes(script_text))
                loop.close()
                logger.info("[%s] Nemotron split script into %d scenes", job_id, len(scenes))
            except Exception as e:
                logger.warning("[%s] Nemotron unavailable, basic split: %s", job_id, e)
                scenes = _basic_script_split(script_text)

        # Build character→image mapping from scene data + uploaded images
        all_characters: list[str] = []
        for sc in scenes:
            for ch in sc.get("characters", []):
                if ch not in all_characters:
                    all_characters.append(ch)

        char_to_image: dict[str, Path] = {}
        for ci, ch in enumerate(all_characters):
            char_to_image[ch] = images[ci % len(images)]

        if char_to_image:
            logger.info("[%s] Character mapping: %s", job_id,
                        {k: v.name for k, v in char_to_image.items()})

        def _pick_scene_image(scene: dict, idx: int) -> Path:
            chars = scene.get("characters", [])
            if chars and chars[0] in char_to_image:
                return char_to_image[chars[0]]
            return images[idx % len(images)]

        # Stage 2 — Generate scene-specific character images via SDXL
        set_job_state(job_id, {"status": "processing", "stage": "image_generation"})
        gen_img_dir = job_dir / "generated_images"
        gen_img_dir.mkdir(parents=True, exist_ok=True)
        scene_images: list[Path] = []

        for i, scene in enumerate(scenes):
            ref_img = _pick_scene_image(scene, i)
            scene_prompt = scene.get("cosmos_prompt", scene.get("narration_text", ""))
            gen_path = gen_img_dir / f"scene_{i:03d}.png"
            try:
                from app.services.nvidia import sdxl
                loop = asyncio.new_event_loop()
                loop.run_until_complete(
                    sdxl.generate_scene_image(ref_img, scene_prompt, gen_path)
                )
                loop.close()
                scene_images.append(gen_path)
                logger.info("[%s] SDXL scene %d generated from %s", job_id, i, ref_img.name)
            except Exception as e:
                logger.warning("[%s] SDXL scene %d failed, using original: %s", job_id, i, e)
                scene_images.append(ref_img)

        # Stage 3 — Generate TTS narration per scene
        set_job_state(job_id, {"status": "processing", "stage": "tts_synthesis"})
        audio_dir = job_dir / "scene_audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        scene_audios: list[Path | None] = []
        scene_durations: list[float] = []

        for i, scene in enumerate(scenes):
            narration = scene.get("narration_text", "")
            audio_path = audio_dir / f"scene_{i:03d}.wav"
            try:
                from app.services.nvidia import riva_tts
                loop = asyncio.new_event_loop()
                loop.run_until_complete(riva_tts.synthesize(narration, audio_path))
                loop.close()
                dur = get_audio_duration(audio_path)
                scene_audios.append(audio_path)
                scene_durations.append(dur)
                logger.info("[%s] TTS scene %d: %.1fs", job_id, i, dur)
            except Exception as e:
                logger.warning("[%s] TTS scene %d failed: %s", job_id, i, e)
                words = len(narration.split())
                dur = max(4.0, words / 2.5)
                scene_audios.append(None)
                scene_durations.append(scene.get("duration_seconds", dur))

        # Stage 4 — Transcribe TTS audio for word-level timestamps
        set_job_state(job_id, {"status": "processing", "stage": "transcription"})
        all_word_segments: list[dict] = []
        time_offset = 0.0

        for i, (audio, dur) in enumerate(zip(scene_audios, scene_durations)):
            narration = scenes[i].get("narration_text", "") if i < len(scenes) else ""
            if audio and audio.exists():
                try:
                    from app.services.nvidia import whisper
                    _, segments = whisper.transcribe(audio)
                    for seg in segments:
                        all_word_segments.append({
                            "start": seg.start + time_offset,
                            "end": seg.end + time_offset,
                            "text": seg.text,
                        })
                    logger.info("[%s] Whisper scene %d: %d segments", job_id, i, len(segments))
                except Exception as e:
                    logger.warning("[%s] Whisper scene %d failed, estimating: %s", job_id, i, e)
                    all_word_segments.append({
                        "start": time_offset,
                        "end": time_offset + dur,
                        "text": narration,
                    })
            elif narration:
                all_word_segments.append({
                    "start": time_offset,
                    "end": time_offset + dur,
                    "text": narration,
                })
            time_offset += dur

        logger.info("[%s] Total word segments: %d", job_id, len(all_word_segments))

        # Stage 5 — Generate video clips per scene (Cosmos → Ken Burns fallback)
        set_job_state(job_id, {"status": "processing", "stage": "video_generation"})
        clips_dir = job_dir / "scene_clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        scene_clips: list[Path] = []

        for i, dur in enumerate(scene_durations):
            img = scene_images[i] if i < len(scene_images) else images[i % len(images)]
            clip_path = clips_dir / f"scene_{i:03d}.mp4"
            scene_prompt = scenes[i].get("cosmos_prompt", "") if i < len(scenes) else ""

            cosmos_ok = False
            try:
                from app.services.nvidia import cosmos
                loop = asyncio.new_event_loop()
                loop.run_until_complete(
                    cosmos.image_to_video(img, scene_prompt, clip_path, target_duration=dur)
                )
                loop.close()
                cosmos_ok = True
                logger.info("[%s] Cosmos scene %d: %.1fs video from %s", job_id, i, dur, img.name)
            except Exception as e:
                logger.warning("[%s] Cosmos scene %d failed, using Ken Burns: %s", job_id, i, e)

            if not cosmos_ok:
                try:
                    create_ken_burns_clip(img, clip_path, dur, subtle=True)
                    logger.info("[%s] Ken Burns fallback scene %d: %.1fs", job_id, i, dur)
                except Exception as e:
                    logger.error("[%s] Ken Burns scene %d failed: %s", job_id, i, e)
                    raise

            scene_clips.append(clip_path)

        # Stage 6 — Assemble video + burn karaoke captions + mux audio
        set_job_state(job_id, {"status": "processing", "stage": "assembly"})
        output_dir = job_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_video = output_dir / "raw_assembled.mp4"
        output_path = output_dir / "script_video.mp4"

        assemble_script_video(scene_clips, [], scene_durations, raw_video)

        # Concat all scene audio into one track
        import shutil
        work_dir = output_dir / "_assembly"
        work_dir.mkdir(exist_ok=True)
        valid_audios = [a for a in scene_audios if a and a.exists()]

        if valid_audios:
            prepared: list[Path] = []
            for i, (audio, dur) in enumerate(zip(scene_audios, scene_durations)):
                if audio and audio.exists():
                    prepared.append(audio)
                else:
                    silence = work_dir / f"silence_{i:03d}.wav"
                    import subprocess as _sp
                    _sp.run(
                        ["ffmpeg", "-y", "-f", "lavfi",
                         "-i", "anullsrc=r=44100:cl=mono",
                         "-t", str(dur), str(silence)],
                        check=True, capture_output=True,
                    )
                    prepared.append(silence)

            audio_list = work_dir / "audio_concat.txt"
            with open(audio_list, "w") as f:
                for a in prepared:
                    f.write(f"file '{a}'\n")

            full_audio = work_dir / "full_audio.wav"
            import subprocess as _sp
            _sp.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                 "-i", str(audio_list), "-c", "copy", str(full_audio)],
                check=True, capture_output=True,
            )
        else:
            full_audio = None

        if all_word_segments:
            burn_script_captions(raw_video, full_audio, all_word_segments, output_path)
        elif full_audio:
            import subprocess as _sp
            _sp.run(
                ["ffmpeg", "-y", "-i", str(raw_video), "-i", str(full_audio),
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-shortest", "-movflags", "+faststart", str(output_path)],
                check=True, capture_output=True,
            )
        else:
            shutil.copy2(raw_video, output_path)

        logger.info("[%s] Script video complete: %s", job_id, output_path)

        result = {
            "status": "done",
            "output_url": f"/media/{job_id}/output/script_video.mp4",
        }
        set_job_state(job_id, result)

    except Exception as exc:
        logger.exception("[%s] Script-to-video failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})


@router.post("/sync-feature/{feature_name}")
async def sync_feature(
    feature_name: str,
    file: UploadFile | None = File(default=None),
    youtube_url: str | None = Form(default=None),
    job_id: str | None = Form(default=None),
    start_time: float | None = Form(default=None),
    end_time: float | None = Form(default=None),
    aspect_ratio: str | None = Form(default=None),
    target_resolution: str | None = Form(default=None),
    logo_file: UploadFile | None = File(default=None),
    logo_position: str | None = Form(default=None),
    logo_width: int | None = Form(default=None),
    remove_regions_json: str | None = Form(default=None),
    script_text: str | None = Form(default=None),
    image_files: list[UploadFile] = File(default=[]),
):
    if feature_name not in SYNC_FEATURES:
        raise HTTPException(status_code=400, detail=f"Feature '{feature_name}' requires Celery. Use /api/feature/{feature_name} instead.")

    # --- Script-to-video: images + script, no source video needed ---
    if feature_name == "script-to-video":
        if not script_text or not script_text.strip():
            raise HTTPException(status_code=400, detail="Script text is required.")
        real_images = [f for f in image_files if f.filename]
        if not real_images:
            raise HTTPException(status_code=400, detail="At least one image is required.")

        job_id = _generate_job_id()
        job_dir = _safe_job_dir(job_id)
        img_dir = job_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        saved_images: list[str] = []
        for i, img_file in enumerate(real_images):
            ext = Path(img_file.filename).suffix or ".jpg"
            dest = img_dir / f"img_{i:03d}{ext}"
            dest.write_bytes(await img_file.read())
            saved_images.append(str(dest))

        set_job_state(job_id, {"status": "processing", "stage": "starting"})
        thread = threading.Thread(
            target=_run_script_to_video,
            args=(job_id, saved_images, script_text),
            daemon=True,
        )
        thread.start()
        return {"job_id": job_id, "status": "processing", "message": "Generating video from script. Poll /api/job/{} for status.".format(job_id)}

    source_title = "uploaded_video"

    if job_id:
        job_dir = TMP_DIR / job_id
        video_files = list(job_dir.glob("source.*"))
        if not video_files:
            raise HTTPException(status_code=404, detail=f"No video found for job '{job_id}'.")
        video_path = str(video_files[0])
        source_title = video_files[0].name
    elif file:
        job_id, video_path = await local_uploader.save(file)
        video_path = str(video_path)
        source_title = file.filename or "uploaded_video"
    elif youtube_url:
        job_id, video_path = youtube_downloader.download(youtube_url)
        video_path = str(video_path)
        source_title = youtube_url
    else:
        raise HTTPException(status_code=400, detail="Provide file, youtube_url, or job_id.")

    # Save logo if provided
    saved_logo_path: str | None = None
    if logo_file and logo_file.filename:
        logo_dir = TMP_DIR / job_id / "branding"
        logo_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(logo_file.filename).suffix or ".png"
        logo_dest = logo_dir / f"logo{ext}"
        logo_dest.write_bytes(await logo_file.read())
        saved_logo_path = str(logo_dest)

    # Parse removal regions
    remove_regions: list[dict] | None = None
    if remove_regions_json:
        import json as _json
        try:
            remove_regions = _json.loads(remove_regions_json)
        except _json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid remove_regions_json")

    set_job_state(job_id, {"status": "processing", "stage": "starting"})

    if feature_name == "discover-clips":
        thread = threading.Thread(
            target=_run_sync_discovery,
            args=(job_id, video_path, source_title),
            kwargs={
                "logo_path": saved_logo_path,
                "logo_position": logo_position or "top-right",
                "logo_width": logo_width,
                "remove_regions": remove_regions,
            },
            daemon=True,
        )
    else:
        options = {}
        if start_time is not None:
            options["start_time"] = start_time
        if end_time is not None:
            options["end_time"] = end_time
        if aspect_ratio:
            options["aspect_ratio"] = aspect_ratio
        if target_resolution:
            options["target_resolution"] = target_resolution

        thread = threading.Thread(
            target=_run_sync_feature,
            args=(job_id, feature_name, video_path, options),
            daemon=True,
        )

    thread.start()

    return {"job_id": job_id, "status": "processing", "message": f"Processing '{feature_name}'. Poll /api/job/{job_id} for status."}
