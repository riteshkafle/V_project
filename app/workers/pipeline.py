"""
Celery Pipeline Worker
Executes the full video→reel pipeline asynchronously.

Why Celery + Redis?
  FastAPI is async but still single-process. A 500 MB video download + Cosmos
  inference + FFmpeg encode can take 5–20 minutes. If you block the request
  handler the server will timeout and the client gets a 504. Celery moves the
  heavy work onto a separate worker pool; the API returns a job_id in <200 ms.

Worker pool recommendation:
  celery -A app.workers.pipeline worker --concurrency=2 --pool=gevent -l info
  (gevent lets I/O-bound tasks — NVIDIA API calls — overlap without extra threads)
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from celery import Celery

from app.services.nvidia import cosmos, nemotron, riva_tts, whisper
from app.services.video_processor import (
    assemble_reel,
    burn_captions,
    enhance_speech_audio,
    extract_audio,
    extract_clip_previews,
    extract_clip_thumbnails,
    extract_keyframes,
    get_video_duration,
    overlay_hook_text,
    reframe_video,
    slice_segments,
    trim_video,
    upscale_video,
)
from app.workers.state import set_job_state

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Celery app — broker and result backend both point at Redis
# ---------------------------------------------------------------------------

celery_app = Celery(
    "aivideogen",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1",
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_acks_late=True,        # only ack after task completes (no lost jobs on crash)
    worker_prefetch_multiplier=1,  # one task at a time per worker — GPU contention
)


# ---------------------------------------------------------------------------
# Helper: run async service calls from synchronous Celery task
# ---------------------------------------------------------------------------

def _run(coro):
    """Execute an async coroutine from a sync context."""
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# Main pipeline task
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    max_retries=2,
    default_retry_delay=30,
    name="pipeline.run_pipeline",
)
def run_pipeline(self, *, job_id: str, video_path: str, source_title: str) -> dict:
    """
    Full pipeline stages:
      1. Extract keyframes          → Nemotron input
      2. Nemotron scene analysis    → VideoTimeline JSON
      3. Slice source video         → per-segment MP4 chunks
      4. Cosmos Video2Video         → refined stylized clips
      5. Riva TTS                   → per-segment WAV voiceovers
      6. FFmpeg assembly            → final 9:16 reel MP4
    """
    source = Path(video_path)
    job_dir = source.parent
    output_dir = job_dir / "output"
    output_dir.mkdir(exist_ok=True)

    try:
        # ------------------------------------------------------------------
        # Stage 1 — Keyframe extraction
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "keyframe_extraction"})
        logger.info("[%s] Extracting keyframes from %s", job_id, source)
        keyframes = extract_keyframes(source, interval_seconds=3.0)
        logger.info("[%s] Extracted %d keyframes", job_id, len(keyframes))

        # ------------------------------------------------------------------
        # Stage 2 — Nemotron scene analysis → VideoTimeline
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "scene_analysis"})
        logger.info("[%s] Sending to Nemotron for analysis...", job_id)
        timeline = _run(
            nemotron.analyze(
                job_id=job_id,
                source_title=source_title,
                keyframes_b64=keyframes,
            )
        )
        logger.info(
            "[%s] Timeline: %d segments, sport=%s",
            job_id, len(timeline.segments), timeline.sport_type,
        )

        # ------------------------------------------------------------------
        # Stage 3 — Slice source into chunks
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "slicing"})
        chunks_dir = job_dir / "chunks"
        chunk_paths = slice_segments(source, timeline, chunks_dir)

        # ------------------------------------------------------------------
        # Stage 4 — Cosmos Video2Video refinement (per segment, sequential)
        #
        # Sequential is safer on a single GPU node. For parallel refinement
        # across multiple GPU workers, split timeline.segments into sub-tasks
        # using Celery chord/group primitives.
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "cosmos_refinement"})
        refined_dir = job_dir / "refined"
        refined_dir.mkdir(exist_ok=True)
        refined_clips: list[Path] = []

        for seg, chunk_path in zip(timeline.segments, chunk_paths):
            refined_path = refined_dir / f"refined_{seg.segment_index:03d}.mp4"
            logger.info(
                "[%s] Cosmos refining segment %d — prompt: %s",
                job_id, seg.segment_index, seg.cosmos_video2video_prompt[:60],
            )
            _run(
                cosmos.refine_clip(
                    clip_path=chunk_path,
                    prompt=seg.cosmos_video2video_prompt,
                    output_path=refined_path,
                )
            )
            refined_clips.append(refined_path)

        # ------------------------------------------------------------------
        # Stage 5 — Riva TTS voiceover per segment
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "tts_synthesis"})
        audio_dir = job_dir / "audio"
        audio_dir.mkdir(exist_ok=True)
        audio_files: list[Path] = []

        for seg in timeline.segments:
            wav_path = audio_dir / f"vo_{seg.segment_index:03d}.wav"
            logger.info(
                "[%s] Riva TTS segment %d: '%s'",
                job_id, seg.segment_index, seg.voiceover_text,
            )
            _run(riva_tts.synthesize(text=seg.voiceover_text, output_path=wav_path))
            audio_files.append(wav_path)

        # ------------------------------------------------------------------
        # Stage 6 — FFmpeg assembly → final 9:16 reel
        # ------------------------------------------------------------------
        set_job_state(job_id, {"status": "processing", "stage": "assembly"})
        final_path = output_dir / "reel_final.mp4"
        assemble_reel(
            refined_clips=refined_clips,
            audio_files=audio_files,
            segments=timeline.segments,
            output_path=final_path,
        )
        logger.info("[%s] Reel assembled at %s", job_id, final_path)

        # ------------------------------------------------------------------
        # Done — persist result location
        # ------------------------------------------------------------------
        result = {
            "status": "done",
            "output_url": f"/media/{job_id}/reel_final.mp4",
            "sport_type": timeline.sport_type,
            "segment_count": len(timeline.segments),
            "reel_duration": timeline.total_reel_duration_estimate,
        }
        set_job_state(job_id, result)
        return result

    except Exception as exc:
        logger.exception("[%s] Pipeline failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


# ---------------------------------------------------------------------------
# Clip discovery pipeline
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    max_retries=2,
    default_retry_delay=30,
    name="pipeline.discover_clips",
)
def discover_clips_pipeline(
    self, *, job_id: str, video_path: str, source_title: str
) -> dict:
    """
    Clip discovery stages:
      1. Extract audio              → WAV for Whisper
      2. Whisper transcription      → timestamped transcript
      3. Extract keyframes          → Nemotron vision input
      4. Nemotron clip discovery    → ranked viral clips with scores
    """
    source = Path(video_path)

    try:
        # Stage 1 — Extract audio from video
        set_job_state(job_id, {"status": "processing", "stage": "audio_extraction"})
        logger.info("[%s] Extracting audio from %s", job_id, source)
        audio_path = extract_audio(source)

        # Stage 2 — Whisper transcription
        set_job_state(job_id, {"status": "processing", "stage": "transcription"})
        logger.info("[%s] Transcribing audio with Whisper...", job_id)
        full_text, transcript_segments = whisper.transcribe(audio_path)
        segments_dicts = [s.to_dict() for s in transcript_segments]
        logger.info(
            "[%s] Transcript: %d segments, %d chars",
            job_id, len(segments_dicts), len(full_text),
        )

        # Stage 3 — Keyframe extraction
        set_job_state(job_id, {"status": "processing", "stage": "keyframe_extraction"})
        logger.info("[%s] Extracting keyframes...", job_id)
        keyframes = extract_keyframes(source, interval_seconds=3.0)
        logger.info("[%s] Extracted %d keyframes", job_id, len(keyframes))

        # Stage 4 — Nemotron viral clip discovery
        set_job_state(job_id, {"status": "processing", "stage": "clip_discovery"})
        logger.info("[%s] Sending to Nemotron for clip discovery...", job_id)
        source_duration = get_video_duration(source)
        discovery = _run(
            nemotron.discover_clips(
                job_id=job_id,
                source_title=source_title,
                source_duration=source_duration,
                keyframes_b64=keyframes,
                transcript_segments=segments_dicts,
            )
        )
        logger.info(
            "[%s] Discovered %d clips, top score: %d",
            job_id,
            len(discovery.clips),
            discovery.clips[0].virality_score if discovery.clips else 0,
        )

        # Stage 5 — Generate thumbnails for each clip
        set_job_state(job_id, {"status": "processing", "stage": "thumbnails"})
        logger.info("[%s] Extracting thumbnails...", job_id)
        thumb_dir = source.parent / "thumbnails"
        extract_clip_thumbnails(source, discovery.clips, thumb_dir)

        # Stage 6 — Cut preview clips from source video
        set_job_state(job_id, {"status": "processing", "stage": "clip_extraction"})
        logger.info("[%s] Extracting clip previews...", job_id)
        preview_dir = source.parent / "previews"
        extract_clip_previews(source, discovery.clips, preview_dir)

        clips_data = []
        for clip in discovery.clips:
            d = clip.model_dump()
            d["thumbnail_url"] = f"/media/{job_id}/thumbnails/thumb_{clip.clip_index:03d}.jpg"
            d["preview_url"] = f"/media/{job_id}/previews/clip_{clip.clip_index:03d}.mp4"
            clips_data.append(d)

        result = {
            "status": "done",
            "clip_count": len(discovery.clips),
            "content_type": discovery.content_type,
            "source_duration": source_duration,
            "clips": clips_data,
        }
        set_job_state(job_id, result)
        return result

    except Exception as exc:
        logger.exception("[%s] Clip discovery failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


# ---------------------------------------------------------------------------
# Feature pipeline tasks
# ---------------------------------------------------------------------------

def _done(job_id: str, output_path: Path) -> dict:
    result = {"status": "done", "output_url": f"/media/{job_id}/output/{output_path.name}"}
    set_job_state(job_id, result)
    return result


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30, name="pipeline.long_to_shorts")
def long_to_shorts_task(self, *, job_id, video_path, source_title, options=None):
    return discover_clips_pipeline(
        job_id=job_id, video_path=video_path, source_title=source_title,
    )


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30, name="pipeline.ai_captions")
def ai_captions_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    try:
        set_job_state(job_id, {"status": "processing", "stage": "audio_extraction"})
        audio_path = extract_audio(source)

        set_job_state(job_id, {"status": "processing", "stage": "transcription"})
        _, segments = whisper.transcribe(audio_path)
        word_dicts = [s.to_dict() for s in segments]

        set_job_state(job_id, {"status": "processing", "stage": "caption_generation"})
        out = output_dir / "captioned.mp4"
        burn_captions(source, word_dicts, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] AI Captions failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=1, default_retry_delay=10, name="pipeline.video_editor")
def video_editor_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    opts = options or {}
    try:
        set_job_state(job_id, {"status": "processing", "stage": "trimming"})
        duration = get_video_duration(source)
        start = float(opts.get("start_time", 0))
        end = float(opts.get("end_time", duration))
        if end > duration:
            end = duration
        if start >= end:
            raise ValueError(f"Invalid time range: {start}s - {end}s")

        out = output_dir / "trimmed.mp4"
        trim_video(source, start, end, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] Video editor failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=1, default_retry_delay=10, name="pipeline.enhance_speech")
def enhance_speech_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    try:
        set_job_state(job_id, {"status": "processing", "stage": "speech_enhancement"})
        out = output_dir / "enhanced.mp4"
        enhance_speech_audio(source, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] Enhance speech failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=1, default_retry_delay=10, name="pipeline.ai_reframe")
def ai_reframe_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    opts = options or {}
    try:
        set_job_state(job_id, {"status": "processing", "stage": "face_detection"})
        ratio = opts.get("aspect_ratio", "9:16")

        set_job_state(job_id, {"status": "processing", "stage": "reframing"})
        out = output_dir / "reframed.mp4"
        reframe_video(source, ratio, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] AI Reframe failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30, name="pipeline.ai_broll")
def ai_broll_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    try:
        set_job_state(job_id, {"status": "processing", "stage": "audio_extraction"})
        audio_path = extract_audio(source)

        set_job_state(job_id, {"status": "processing", "stage": "transcription"})
        full_text, _ = whisper.transcribe(audio_path)

        set_job_state(job_id, {"status": "processing", "stage": "broll_generation"})
        scenes = _run(nemotron.generate_broll_descriptions(full_text))

        broll_dir = source.parent / "broll"
        broll_dir.mkdir(exist_ok=True)
        broll_clips = []

        for i, scene in enumerate(scenes):
            set_job_state(job_id, {"status": "processing", "stage": f"scene_generation"})
            prompt = scene.get("cosmos_prompt", scene.get("description", ""))
            dur = float(scene.get("duration_seconds", 5))
            insert_at = float(scene.get("insert_after_seconds", 0))

            chunk_start = max(0, insert_at - dur / 2)
            chunk_path = broll_dir / f"src_{i:03d}.mp4"
            trim_video(source, chunk_start, chunk_start + dur, chunk_path)

            refined_path = broll_dir / f"broll_{i:03d}.mp4"
            _run(cosmos.refine_clip(
                clip_path=chunk_path, prompt=prompt, output_path=refined_path,
            ))
            broll_clips.append(refined_path)

        set_job_state(job_id, {"status": "processing", "stage": "assembly"})
        import shutil
        if broll_clips:
            concat_list = output_dir / "concat.txt"
            with open(concat_list, "w") as f:
                f.write(f"file '{source.resolve()}'\n")
                for clip in broll_clips:
                    f.write(f"file '{clip.resolve()}'\n")
            import subprocess
            out = output_dir / "with_broll.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                 "-i", str(concat_list), "-c", "copy", str(out)],
                check=True, capture_output=True,
            )
        else:
            out = output_dir / "with_broll.mp4"
            shutil.copy2(source, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] AI B-Roll failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30, name="pipeline.ai_hook")
def ai_hook_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    try:
        set_job_state(job_id, {"status": "processing", "stage": "audio_extraction"})
        audio_path = extract_audio(source)

        set_job_state(job_id, {"status": "processing", "stage": "transcription"})
        full_text, _ = whisper.transcribe(audio_path)

        set_job_state(job_id, {"status": "processing", "stage": "hook_generation"})
        hook = _run(nemotron.generate_hook(full_text))
        hook_text = hook.get("hook_text", "WATCH THIS")
        voiceover_text = hook.get("voiceover_text", hook_text)

        set_job_state(job_id, {"status": "processing", "stage": "tts_synthesis"})
        vo_dir = source.parent / "audio"
        vo_dir.mkdir(exist_ok=True)
        vo_path = vo_dir / "hook_vo.wav"
        _run(riva_tts.synthesize(text=voiceover_text, output_path=vo_path))

        set_job_state(job_id, {"status": "processing", "stage": "assembly"})
        out = output_dir / "hooked.mp4"
        overlay_hook_text(source, hook_text, vo_path, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] AI Hook failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=1, default_retry_delay=10, name="pipeline.upscale")
def upscale_task(self, *, job_id, video_path, source_title, options=None):
    source = Path(video_path)
    output_dir = source.parent / "output"
    output_dir.mkdir(exist_ok=True)
    opts = options or {}
    try:
        set_job_state(job_id, {"status": "processing", "stage": "upscaling"})
        resolution = opts.get("target_resolution", "1080p")
        out = output_dir / "upscaled.mp4"
        upscale_video(source, resolution, out)

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] Upscale failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30, name="pipeline.script_to_video")
def script_to_video_task(self, *, job_id, video_path, source_title, options=None):
    from app.services.ingestion import TMP_DIR
    import subprocess

    job_dir = TMP_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    output_dir = job_dir / "output"
    output_dir.mkdir(exist_ok=True)
    opts = options or {}
    script_text = opts.get("script_text", "")

    try:
        set_job_state(job_id, {"status": "processing", "stage": "script_processing"})
        scenes = _run(nemotron.script_to_scenes(script_text))

        scene_dir = job_dir / "scenes"
        scene_dir.mkdir(exist_ok=True)
        scene_clips = []

        for scene in scenes:
            idx = scene.get("scene_index", len(scene_clips))
            narration = scene.get("narration_text", "")
            dur = float(scene.get("duration_seconds", 5))
            prompt = scene.get("cosmos_prompt", "")

            # Generate voiceover
            set_job_state(job_id, {"status": "processing", "stage": "tts_synthesis"})
            vo_path = scene_dir / f"vo_{idx:03d}.wav"
            _run(riva_tts.synthesize(text=narration, output_path=vo_path))

            # Generate seed video (gradient + text) then refine with Cosmos
            set_job_state(job_id, {"status": "processing", "stage": "scene_generation"})
            seed_path = scene_dir / f"seed_{idx:03d}.mp4"
            safe = narration[:40].replace("'", "")
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i",
                    f"color=c=0x1a1a2e:s=1080x1920:d={dur}:r=24",
                    "-vf", f"drawtext=text='{safe}':fontcolor=white:fontsize=36:x=(w-text_w)/2:y=(h-text_h)/2",
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p",
                    str(seed_path),
                ],
                check=True, capture_output=True,
            )

            refined_path = scene_dir / f"scene_{idx:03d}.mp4"
            try:
                _run(cosmos.refine_clip(
                    clip_path=seed_path, prompt=prompt, output_path=refined_path,
                ))
            except Exception:
                import shutil
                shutil.copy2(seed_path, refined_path)

            # Mux voiceover onto scene clip
            final_scene = scene_dir / f"final_{idx:03d}.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(refined_path), "-i", str(vo_path),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest",
                    str(final_scene),
                ],
                check=True, capture_output=True,
            )
            scene_clips.append(final_scene)

        set_job_state(job_id, {"status": "processing", "stage": "assembly"})
        concat_list = output_dir / "concat.txt"
        with open(concat_list, "w") as f:
            for clip in scene_clips:
                f.write(f"file '{clip.resolve()}'\n")

        out = output_dir / "script_video.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_list), "-c", "copy", str(out)],
            check=True, capture_output=True,
        )

        return _done(job_id, out)
    except Exception as exc:
        logger.exception("[%s] Script to Video failed: %s", job_id, exc)
        set_job_state(job_id, {"status": "failed", "error": str(exc)})
        raise self.retry(exc=exc)


# ---------------------------------------------------------------------------
# Feature task dispatch
# ---------------------------------------------------------------------------

FEATURE_TASKS = {
    "long-to-shorts": long_to_shorts_task,
    "ai-captions": ai_captions_task,
    "video-editor": video_editor_task,
    "enhance-speech": enhance_speech_task,
    "ai-reframe": ai_reframe_task,
    "ai-broll": ai_broll_task,
    "ai-hook": ai_hook_task,
    "upscale": upscale_task,
    "script-to-video": script_to_video_task,
}
