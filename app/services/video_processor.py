"""
Video Processor
- Extracts keyframes for Nemotron vision analysis
- Extracts thumbnails and preview clips for discovered viral clips
- Slices source video into per-segment chunks for Cosmos
- Assembles the final 9:16 reel with FFmpeg
"""

from __future__ import annotations

import base64
import json
import logging
import random
import shutil
import subprocess
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)

from app.schemas.clips import ViralClip
from app.schemas.timeline import VideoSegment, VideoTimeline


# ---------------------------------------------------------------------------
# Keyframe Extraction (feeds Nemotron)
# ---------------------------------------------------------------------------

def extract_keyframes(
    video_path: Path,
    interval_seconds: float = 3.0,
    max_dimension: int = 512,
) -> list[str]:
    """
    Sample one frame every *interval_seconds* and return them as a list of
    base64-encoded JPEG strings.

    We cap the long edge at 512 px so the vision payload stays under Nemotron's
    image token budget while still giving enough detail for scene recognition.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = int(fps * interval_seconds)
    frames_b64: list[str] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Resize preserving aspect ratio
            h, w = frame.shape[:2]
            scale = max_dimension / max(h, w)
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frames_b64.append(base64.b64encode(buf).decode())

        frame_idx += 1

    cap.release()
    return frames_b64


def get_video_duration(video_path: Path) -> float:
    """Return duration in seconds using ffprobe (more accurate than OpenCV)."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def get_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Return (width, height) of the first video stream."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(result.stdout)["streams"][0]
    return int(info["width"]), int(info["height"])


def compute_crop_dims(w: int, h: int, ratio: str) -> tuple[int, int]:
    """Return (crop_w, crop_h) for a target aspect ratio, keeping center crop."""
    if ratio == "9:16":
        cw = int(h * 9 / 16) // 2 * 2
        return cw, h
    if ratio == "1:1":
        side = min(w, h) // 2 * 2
        return side, side
    return w, h


def generate_random_effects(duration: float, width: int, height: int) -> str:
    """Pick a random pan + color grade combo and return an FFmpeg -vf string.

    Uses crop-based pans (no scale=eval=frame) to avoid FFmpeg crashes and keep
    processing fast on all clip lengths.
    """
    import random

    crop_w = max(2, int(width * 0.85) // 2 * 2)
    crop_h = max(2, int(height * 0.85) // 2 * 2)

    motion_choices = [
        # pan left to right
        (
            f"crop={crop_w}:{crop_h}:"
            f"x='(iw-{crop_w})*t/{duration}':y='(ih-{crop_h})/2',"
            f"scale={width}:{height}"
        ),
        # pan right to left
        (
            f"crop={crop_w}:{crop_h}:"
            f"x='(iw-{crop_w})*(1-t/{duration})':y='(ih-{crop_h})/2',"
            f"scale={width}:{height}"
        ),
        # pan top to bottom
        (
            f"crop={crop_w}:{crop_h}:"
            f"x='(iw-{crop_w})/2':y='(ih-{crop_h})*t/{duration}',"
            f"scale={width}:{height}"
        ),
        # no motion, just color
        "",
    ]

    color_choices = [
        "",
        "colorbalance=rs=0.1:gs=0.05:bs=-0.1",
        "colorbalance=rs=-0.1:gs=0.0:bs=0.12",
        "eq=contrast=1.2:brightness=0.03",
        "eq=saturation=1.3:contrast=1.1",
        "eq=saturation=0.8:contrast=1.15:brightness=-0.02",
        "curves=vintage",
    ]

    motion = random.choice(motion_choices)
    color = random.choice(color_choices)
    parts = [p for p in [motion, color] if p]
    return ",".join(parts)


def generate_grid_layout(
    video_path: Path,
    output_path: Path,
    grid: str = "2x2",
    duration: float | None = None,
) -> Path:
    """Create a 2x2 or 3x3 grid of the same clip with different effects."""
    w, h = get_video_dimensions(video_path)
    dur = duration or get_video_duration(video_path)

    if grid == "2x2":
        cols, rows = 2, 2
    else:
        cols, rows = 3, 3

    cell_w = w // cols // 2 * 2
    cell_h = h // rows // 2 * 2

    inputs: list[str] = []
    filter_parts: list[str] = []

    effects = [
        "negate",
        "hflip",
        f"eq=saturation=0:contrast=1.3",
        "edgedetect=low=0.1:high=0.3",
    ]

    n = cols * rows
    for i in range(n):
        inputs += ["-i", str(video_path)]
        eff = effects[i % len(effects)] if i > 0 else "null"
        filter_parts.append(f"[{i}:v]{eff},scale={cell_w}:{cell_h}[c{i}]")

    if grid == "2x2":
        filter_parts.append(f"[c0][c1]hstack=inputs=2[top]")
        filter_parts.append(f"[c2][c3]hstack=inputs=2[bot]")
        filter_parts.append(f"[top][bot]vstack=inputs=2[out]")
    else:
        for r in range(rows):
            cells = "".join(f"[c{r*cols+c}]" for c in range(cols))
            filter_parts.append(f"{cells}hstack=inputs={cols}[row{r}]")
        rows_str = "".join(f"[row{r}]" for r in range(rows))
        filter_parts.append(f"{rows_str}vstack=inputs={rows}[out]")

    subprocess.run(
        ["ffmpeg", "-y"] + inputs + [
            "-filter_complex", ";".join(filter_parts),
            "-map", "[out]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "copy", "-t", str(dur),
            "-movflags", "+faststart",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def extract_audio(video_path: Path, output_path: Path | None = None) -> Path:
    """Extract audio from a video file as mono 16-bit 16kHz WAV (Whisper input format)."""
    if output_path is None:
        output_path = video_path.parent / "audio_full.wav"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-sample_fmt", "s16",
            "-f", "wav",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


# ---------------------------------------------------------------------------
# Clip Thumbnails & Previews (feeds the discovery grid UI)
# ---------------------------------------------------------------------------

def extract_clip_thumbnails(
    video_path: Path,
    clips: list[ViralClip],
    output_dir: Path,
    width: int = 640,
) -> list[Path]:
    """
    Grab a single representative frame from the middle of each clip's
    time range and save as JPEG. Uses OpenCV (no ffmpeg needed).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    thumb_paths: list[Path] = []

    for clip in clips:
        mid_time = (clip.source_start + clip.source_end) / 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(mid_time * fps))
        ret, frame = cap.read()

        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(clip.source_start * fps))
            ret, frame = cap.read()

        out_path = output_dir / f"thumb_{clip.clip_index:03d}.jpg"

        if ret:
            h, w = frame.shape[:2]
            scale = width / w
            frame = cv2.resize(frame, (width, int(h * scale)))
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        thumb_paths.append(out_path)

    cap.release()
    return thumb_paths


def extract_clip_previews(
    video_path: Path,
    clips: list[ViralClip],
    output_dir: Path,
) -> list[Path]:
    """
    Cut each discovered clip from the source video as a standalone MP4
    using FFmpeg stream-copy (fast, no re-encode).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_paths: list[Path] = []

    for clip in clips:
        out_path = output_dir / f"clip_{clip.clip_index:03d}.mp4"
        duration = clip.source_end - clip.source_start

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", str(clip.source_start),
                "-i", str(video_path),
                "-t", str(duration),
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                str(out_path),
            ],
            check=True, capture_output=True,
        )
        preview_paths.append(out_path)

    return preview_paths


# ---------------------------------------------------------------------------
# Feature Processing Functions
# ---------------------------------------------------------------------------

def burn_captions(
    video_path: Path,
    word_segments: list[dict],
    output_path: Path,
) -> Path:
    """Burn word-by-word captions onto video using ASS subtitles."""
    import shutil
    if not word_segments:
        shutil.copy2(video_path, output_path)
        return output_path

    ass_path = output_path.parent / "captions.ass"
    _write_ass_subtitles(word_segments, ass_path)

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"ass={ass_path}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def _write_ass_subtitles(segments: list[dict], output_path: Path) -> None:
    """Generate an ASS subtitle file from transcript segments."""
    def _ts(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,"
        "Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        "Style: Default,Arial,56,&H0000FFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,3,0,2,10,10,60,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )

    lines = []
    for seg in segments:
        text = seg["text"].replace("\n", "\\N")
        start = _ts(seg["start"])
        end = _ts(seg["end"])
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}")

    output_path.write_text(header + "\n".join(lines), encoding="utf-8")


LOGO_OVERLAY_POSITIONS = {
    "top-left": "20:20",
    "top-right": "W-w-20:20",
    "bottom-left": "20:H-h-20",
    "bottom-right": "W-w-20:H-h-20",
    "top-center": "(W-w)/2:20",
    "bottom-center": "(W-w)/2:H-h-20",
}


def process_clip_final(
    video_path: Path,
    output_path: Path,
    target_ratio: str | None = None,
    effects_vf: str = "",
    word_segments: list[dict] | None = None,
    words_per_group: int = 4,
    logo_path: Path | None = None,
    logo_position: str = "top-right",
    logo_width: int | None = None,
    remove_regions: list[dict] | None = None,
) -> Path:
    """Apply delogo + crop + effects + logo overlay + captions in one FFmpeg pass.

    Downscales to 720p before effects to keep processing fast on low-RAM machines.
    """
    import shutil

    pre_filters: list[str] = []

    # Downscale to 720p first — massive speed improvement for 1080p+ sources
    w, h = get_video_dimensions(video_path)
    max_h = 720
    if h > max_h:
        scale_factor = max_h / h
        new_w = int(w * scale_factor) // 2 * 2
        pre_filters.append(f"scale={new_w}:{max_h}")
        w, h = new_w, max_h

    if remove_regions:
        for r in remove_regions:
            pre_filters.append(
                f"delogo=x={int(r['x'])}:y={int(r['y'])}:w={int(r['w'])}:h={int(r['h'])}"
            )
    if target_ratio:
        cw, ch = compute_crop_dims(w, h, target_ratio)
        pre_filters.append(f"crop={cw}:{ch}:(iw-{cw})/2:(ih-{ch})/2")
    if effects_vf:
        pre_filters.append(effects_vf)

    ass_path = None
    if word_segments:
        ass_path = output_path.parent / f"captions_{output_path.stem}.ass"
        _write_karaoke_ass(word_segments, ass_path, words_per_group)

    has_logo = logo_path is not None and logo_path.exists()

    if has_logo:
        pre = ",".join(pre_filters) if pre_filters else "null"
        logo_scale = f"scale={logo_width}:-1:flags=lanczos" if logo_width else "null"
        pos = LOGO_OVERLAY_POSITIONS.get(logo_position, LOGO_OVERLAY_POSITIONS["top-right"])
        post = f",ass={ass_path}" if ass_path else ""

        fc = (
            f"[0:v]{pre}[vid];"
            f"[1:v]{logo_scale}[logo];"
            f"[vid][logo]overlay={pos}{post}[out]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(logo_path),
            "-filter_complex", fc,
            "-map", "[out]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "copy",
            str(output_path),
        ]
    else:
        vf_parts = list(pre_filters)
        if ass_path:
            vf_parts.append(f"ass={ass_path}")
        if not vf_parts:
            shutil.copy2(video_path, output_path)
            return output_path
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", ",".join(vf_parts),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "copy",
            str(output_path),
        ]

    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def _write_karaoke_ass(
    segments: list[dict],
    output_path: Path,
    words_per_group: int = 4,
) -> None:
    """Generate ASS with word-by-word color highlighting — active word in yellow, rest white."""
    def _ts(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,"
        "Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        "Style: Default,Arial Black,52,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,1,2,20,20,80,1\n\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )

    all_words: list[dict] = []
    for seg in segments:
        words = seg["text"].split()
        if not words:
            continue
        seg_dur = seg["end"] - seg["start"]
        word_dur = seg_dur / len(words)
        for i, word in enumerate(words):
            all_words.append({
                "text": word,
                "start": seg["start"] + i * word_dur,
                "end": seg["start"] + (i + 1) * word_dur,
            })

    if not all_words:
        output_path.write_text(header, encoding="utf-8")
        return

    lines: list[str] = []
    for i in range(0, len(all_words), words_per_group):
        group = all_words[i:i + words_per_group]

        for j, active in enumerate(group):
            parts = []
            for k, w in enumerate(group):
                upper = w["text"].upper()
                if k == j:
                    parts.append(f"{{\\c&H00FFFF&}}{upper}{{\\c&HFFFFFF&}}")
                else:
                    parts.append(upper)

            text = " ".join(parts)
            lines.append(
                f"Dialogue: 0,{_ts(active['start'])},{_ts(active['end'])},"
                f"Default,,0,0,0,,{text}"
            )

    output_path.write_text(header + "\n".join(lines), encoding="utf-8")


def _write_script_karaoke_ass(
    word_segments: list[dict],
    output_path: Path,
    words_per_group: int = 3,
    width: int = 1080,
    height: int = 1920,
) -> None:
    """Karaoke ASS for vertical video — pink box highlight on the active word."""
    def _ts(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    font_size = 62 if width >= 1080 else 48
    margin_v = int(height * 0.12)

    header = (
        f"[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,"
        "Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,Arial Black,{font_size},&H00FFFFFF,&H000000FF,"
        f"&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,4,1,2,20,20,{margin_v},1\n"
        f"Style: Highlight,Arial Black,{font_size},&H00FFFFFF,&H000000FF,"
        f"&H001440E6,&H001440E6,-1,0,0,0,100,100,2,0,3,12,0,2,20,20,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )

    all_words: list[dict] = []
    for seg in word_segments:
        words = seg["text"].split()
        if not words:
            continue
        seg_dur = seg["end"] - seg["start"]
        word_dur = seg_dur / len(words)
        for i, word in enumerate(words):
            all_words.append({
                "text": word,
                "start": seg["start"] + i * word_dur,
                "end": seg["start"] + (i + 1) * word_dur,
            })

    if not all_words:
        output_path.write_text(header, encoding="utf-8")
        return

    lines: list[str] = []
    for i in range(0, len(all_words), words_per_group):
        group = all_words[i:i + words_per_group]

        for j, active in enumerate(group):
            parts = []
            for k, w in enumerate(group):
                upper = w["text"].upper()
                if k == j:
                    parts.append(f"{{\\rHighlight}}{upper}{{\\r}}")
                else:
                    parts.append(upper)

            text = " ".join(parts)
            lines.append(
                f"Dialogue: 0,{_ts(active['start'])},{_ts(active['end'])},"
                f"Default,,0,0,0,,{text}"
            )

    output_path.write_text(header + "\n".join(lines), encoding="utf-8")


def burn_script_captions(
    video_path: Path,
    audio_path: Path | None,
    word_segments: list[dict],
    output_path: Path,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Burn karaoke captions + mux audio onto a video."""
    ass_path = output_path.parent / "script_captions.ass"
    _write_script_karaoke_ass(word_segments, ass_path, width=width, height=height)

    inputs = ["-i", str(video_path)]
    maps = ["-map", "0:v"]
    if audio_path and audio_path.exists():
        inputs += ["-i", str(audio_path)]
        maps += ["-map", "1:a"]
        audio_opts = ["-c:a", "aac", "-b:a", "192k"]
    else:
        audio_opts = []

    subprocess.run(
        ["ffmpeg", "-y"] + inputs + [
            "-vf", f"ass={ass_path}",
        ] + maps + [
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        ] + audio_opts + [
            "-shortest", "-movflags", "+faststart",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def trim_video(
    video_path: Path,
    start_time: float,
    end_time: float,
    output_path: Path,
) -> Path:
    """Trim video using FFmpeg stream-copy (no re-encode)."""
    duration = end_time - start_time
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", str(start_time),
            "-i", str(video_path),
            "-t", str(duration),
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def enhance_speech_audio(video_path: Path, output_path: Path) -> Path:
    """Enhance speech clarity with FFmpeg noise reduction + normalization + EQ."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-c:v", "copy",
            "-af", "afftdn=nf=-25,equalizer=f=3000:t=q:w=1:g=5,loudnorm=I=-14:TP=-1:LRA=11",
            "-c:a", "aac", "-b:a", "192k",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def detect_face_region(
    video_path: Path,
    sample_count: int = 10,
) -> tuple[int, int]:
    """Detect average face center across sampled frames. Returns (center_x, center_y)."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    interval = max(1, total_frames // sample_count)

    cx_sum, cy_sum, detections = 0, 0, 0

    for i in range(0, total_frames, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        for (fx, fy, fw, fh) in faces:
            cx_sum += fx + fw // 2
            cy_sum += fy + fh // 2
            detections += 1

    cap.release()

    if detections == 0:
        return w // 2, h // 2

    return cx_sum // detections, cy_sum // detections


def reframe_video(
    video_path: Path,
    target_ratio: str,
    output_path: Path,
) -> Path:
    """Crop and scale video to target aspect ratio centered on detected face."""
    cap = cv2.VideoCapture(str(video_path))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    ratios = {"9:16": (9, 16), "1:1": (1, 1), "16:9": (16, 9)}
    rw, rh = ratios.get(target_ratio, (9, 16))

    crop_h = src_h
    crop_w = int(crop_h * rw / rh)
    if crop_w > src_w:
        crop_w = src_w
        crop_h = int(crop_w * rh / rw)

    cx, cy = detect_face_region(video_path)
    x = max(0, min(cx - crop_w // 2, src_w - crop_w))
    y = max(0, min(cy - crop_h // 2, src_h - crop_h))

    out_sizes = {"9:16": "1080:1920", "1:1": "1080:1080", "16:9": "1920:1080"}
    scale = out_sizes.get(target_ratio, "1080:1920")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"crop={crop_w}:{crop_h}:{x}:{y},scale={scale}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "copy",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def upscale_video(
    video_path: Path,
    target_resolution: str,
    output_path: Path,
) -> Path:
    """Upscale video using FFmpeg lanczos resampling."""
    sizes = {"1080p": "1920:-2", "4k": "3840:-2"}
    scale = sizes.get(target_resolution, "1920:-2")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"scale={scale}:flags=lanczos",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-c:a", "copy",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def overlay_hook_text(
    video_path: Path,
    hook_text: str,
    voiceover_path: Path | None,
    output_path: Path,
    duration: float = 5.0,
) -> Path:
    """Overlay hook text on first N seconds and mix voiceover audio."""
    ass_path = output_path.parent / "hook.ass"
    _write_ass_subtitles(
        [{"start": 0.0, "end": duration, "text": hook_text}],
        ass_path,
    )
    vf = f"ass={ass_path}"

    cmd = ["ffmpeg", "-y", "-i", str(video_path)]

    if voiceover_path and voiceover_path.exists():
        cmd += [
            "-i", str(voiceover_path),
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-vf", vf,
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k",
        ]
    else:
        cmd += ["-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "22"]

    cmd.append(str(output_path))
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


# ---------------------------------------------------------------------------
# Source Clip Slicing (one chunk per VideoSegment, feeds Cosmos)
# ---------------------------------------------------------------------------

def slice_segments(
    source_path: Path,
    timeline: VideoTimeline,
    output_dir: Path,
) -> list[Path]:
    """
    Cut the source video into per-segment MP4 chunks using FFmpeg's
    stream-copy mode (no re-encode, lossless and fast).

    Returns an ordered list of chunk paths matching timeline.segments order.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: list[Path] = []

    for seg in timeline.segments:
        out_path = output_dir / f"chunk_{seg.segment_index:03d}.mp4"
        duration = seg.source_timestamp_end - seg.source_timestamp_start

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(seg.source_timestamp_start),
            "-i", str(source_path),
            "-t", str(duration),
            "-c", "copy",           # stream copy — no quality loss
            "-avoid_negative_ts", "make_zero",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        chunk_paths.append(out_path)

    return chunk_paths


# ---------------------------------------------------------------------------
# Final Reel Assembly (FFmpeg)
# ---------------------------------------------------------------------------

def assemble_reel(
    refined_clips: list[Path],   # Cosmos output clips in order
    audio_files: list[Path],     # Riva WAV files in order
    segments: list[VideoSegment],
    output_path: Path,
    background_music: Path | None = None,
) -> Path:
    """
    Combine refined video clips + per-segment voiceover audio + captions
    into a single 9:16 MP4 reel using a two-pass FFmpeg complex filter graph.

    Pass 1  – concatenate video clips into a single stream
    Pass 2  – mix voiceover audio, add captions, pad/scale to 9:16
    """
    tmp_dir = output_path.parent / "assemble_tmp"
    tmp_dir.mkdir(exist_ok=True)

    # --- Pass 1: concat all refined clips -----------------------------------
    concat_list = tmp_dir / "concat.txt"
    with open(concat_list, "w") as f:
        for clip in refined_clips:
            f.write(f"file '{clip.resolve()}'\n")

    concat_output = tmp_dir / "concat.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(concat_output),
        ],
        check=True, capture_output=True,
    )

    # --- Pass 2: mix audio, add drawtext captions, enforce 9:16 ------------
    # Build drawtext filter for each segment caption
    drawtext_filters = _build_caption_filters(segments, refined_clips)

    # Build audio mixing inputs
    audio_inputs = []
    audio_amix_parts = []
    for i, wav in enumerate(audio_files):
        audio_inputs += ["-i", str(wav)]
        audio_amix_parts.append(f"[{i + 1}:a]")

    amix_filter = (
        "".join(audio_amix_parts) + f"amix=inputs={len(audio_files)}:duration=longest[aout]"
    )

    vf = ",".join(
        [
            # Scale to 9:16 with letterbox padding if needed
            "scale=1080:1920:force_original_aspect_ratio=decrease",
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black",
        ]
        + drawtext_filters
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", str(concat_output),
        *audio_inputs,
        "-filter_complex", amix_filter,
        "-vf", vf,
        "-map", "0:v",
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",   # optimise for streaming
        str(output_path),
    ]

    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def _build_caption_filters(
    segments: list[VideoSegment],
    clips: list[Path],
) -> list[str]:
    """
    Build FFmpeg drawtext filter strings with per-segment timing.
    Each caption appears for the duration of its corresponding clip.
    """
    filters: list[str] = []
    cursor = 0.0  # running time offset in the concatenated stream

    for seg, clip_path in zip(segments, clips):
        # Probe refined clip duration (Cosmos may slightly change it)
        try:
            clip_duration = get_video_duration(clip_path)
        except Exception:
            clip_duration = seg.source_timestamp_end - seg.source_timestamp_start

        y_position = {
            "top": "h*0.05",
            "center": "(h-text_h)/2",
            "bottom": "h*0.85",
        }.get(seg.caption_position, "h*0.85")

        # Escape single quotes in caption text
        safe_caption = seg.on_screen_caption.replace("'", r"\'")

        filters.append(
            f"drawtext=text='{safe_caption}'"
            f":fontcolor=white:fontsize=72:font='Impact'"
            f":borderw=4:bordercolor=black"
            f":x=(w-text_w)/2:y={y_position}"
            f":enable='between(t,{cursor:.3f},{cursor + clip_duration:.3f})'"
        )
        cursor += clip_duration

    return filters


# ---------------------------------------------------------------------------
# Ken Burns — Image-to-Video with pan/zoom + text overlays + transitions
# ---------------------------------------------------------------------------

# Eased motion (cosine ease-in-out) for smooth, professional feel
_EASE = "(1-cos(on/{d}*3.14159))/2"

KEN_BURNS_EFFECTS = [
    # zoom in center (eased)
    f"zoompan=z='1+0.5*{_EASE}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    ":d={d}:s={w}x{h}:fps=25",
    # zoom out center (eased)
    f"zoompan=z='1.5-0.5*{_EASE}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    ":d={d}:s={w}x{h}:fps=25",
    # pan left to right (eased)
    f"zoompan=z='1.3':x='(iw-iw/zoom)*{_EASE}':y='(ih-ih/zoom)/2'"
    ":d={d}:s={w}x{h}:fps=25",
    # pan right to left (eased)
    f"zoompan=z='1.3':x='(iw-iw/zoom)*(1-{_EASE})':y='(ih-ih/zoom)/2'"
    ":d={d}:s={w}x{h}:fps=25",
    # pan down (eased)
    f"zoompan=z='1.3':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*{_EASE}'"
    ":d={d}:s={w}x{h}:fps=25",
    # pan up (eased)
    f"zoompan=z='1.3':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*(1-{_EASE})'"
    ":d={d}:s={w}x{h}:fps=25",
]

FADE_DUR = 0.4


def _escape_drawtext(text: str) -> str:
    for ch in ("\\", "'", ":", ";", "[", "]", ",", "="):
        text = text.replace(ch, f"\\{ch}")
    return text


def _wrap_lines(text: str, max_chars: int = 32) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip() if cur else w
        if len(test) > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)
    return lines or [""]


def create_ken_burns_clip(
    image_path: Path,
    output_path: Path,
    duration: float,
    width: int = 1080,
    height: int = 1920,
    narration_text: str | None = None,
    subtle: bool = False,
) -> Path:
    fps = 25
    d = max(int(duration * fps), fps)

    if subtle:
        _E = "(1-cos(on/{d}*3.14159))/2"
        subtle_effects = [
            f"zoompan=z='1+0.15*{_E}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            ":d={d}:s={w}x{h}:fps=25",
            f"zoompan=z='1.15-0.15*{_E}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            ":d={d}:s={w}x{h}:fps=25",
            f"zoompan=z='1.12':x='(iw-iw/zoom)*{_E}':y='(ih-ih/zoom)/2'"
            ":d={d}:s={w}x{h}:fps=25",
        ]
        effect = random.choice(subtle_effects).format(d=d, w=width, h=height)
    else:
        effect = random.choice(KEN_BURNS_EFFECTS).format(d=d, w=width, h=height)

    scale_w = width * 3
    scale_h = height * 3
    fade_out_start = max(0, duration - FADE_DUR)

    vf_parts = [
        f"scale={scale_w}:{scale_h}:force_original_aspect_ratio=increase",
        f"crop={scale_w}:{scale_h}",
        effect,
        f"fade=t=in:st=0:d={FADE_DUR}",
        f"fade=t=out:st={fade_out_start:.3f}:d={FADE_DUR}",
    ]

    if narration_text and narration_text.strip():
        lines = _wrap_lines(narration_text.strip(), max_chars=30)
        escaped = "\\n".join(_escape_drawtext(ln) for ln in lines)
        font_size = 40 if len(lines) <= 3 else 34
        y_base = height * 0.78 if len(lines) <= 2 else height * 0.72
        text_fade_in = min(0.6, duration * 0.1)
        text_fade_out = max(0, duration - 0.6)

        vf_parts.append(
            f"drawtext=text='{escaped}'"
            f":fontcolor=white:fontsize={font_size}"
            f":font=Arial:line_spacing=8"
            f":x=(w-text_w)/2:y={y_base:.0f}"
            f":box=1:boxcolor=black@0.45:boxborderw=16"
            f":borderw=2:bordercolor=black@0.6"
            f":alpha='if(lt(t,{text_fade_in:.2f}),t/{text_fade_in:.2f},"
            f"if(gt(t,{text_fade_out:.2f}),(1-(t-{text_fade_out:.2f})/{FADE_DUR:.2f}),1))'"
        )

    vf = ",".join(vf_parts)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1",
            "-i", str(image_path),
            "-vf", vf,
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "medium",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ],
        check=True, capture_output=True,
    )
    return output_path


def get_audio_duration(audio_path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(audio_path)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def assemble_script_video(
    scene_clips: list[Path],
    scene_audios: list[Path | None],
    scene_durations: list[float],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_path.parent / "_assembly"
    work_dir.mkdir(exist_ok=True)

    n = len(scene_clips)

    if n <= 1:
        video_out = scene_clips[0] if scene_clips else output_path
    elif n <= 8:
        # Use xfade for smooth crossfade transitions between scenes
        inputs: list[str] = []
        for clip in scene_clips:
            inputs += ["-i", str(clip)]

        xfade_dur = min(0.5, min(scene_durations) * 0.3)
        transitions = [
            "fade", "wipeleft", "wiperight", "wipeup", "wipedown",
            "slideleft", "slideright", "slideup", "slidedown",
            "circlecrop", "rectcrop", "distance", "fadeblack",
            "fadewhite", "radial", "smoothleft", "smoothright",
            "smoothup", "smoothdown", "dissolve",
        ]
        fc_parts: list[str] = []
        offset = scene_durations[0] - xfade_dur
        prev = "[0:v]"

        for i in range(1, n):
            out_label = f"[v{i}]" if i < n - 1 else "[vout]"
            tr = transitions[i % len(transitions)]
            fc_parts.append(
                f"{prev}[{i}:v]xfade=transition={tr}:duration={xfade_dur:.3f}"
                f":offset={offset:.3f}{out_label}"
            )
            prev = out_label
            if i < n - 1:
                offset += scene_durations[i] - xfade_dur

        video_out = work_dir / "video_xfade.mp4"
        subprocess.run(
            ["ffmpeg", "-y"] + inputs + [
                "-filter_complex", ";".join(fc_parts),
                "-map", "[vout]",
                "-c:v", "libx264", "-preset", "medium",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(video_out),
            ],
            check=True, capture_output=True,
        )
    else:
        # Too many inputs for xfade — fall back to concat (clips already have fades)
        concat_file = work_dir / "concat.txt"
        with open(concat_file, "w") as f:
            for clip in scene_clips:
                f.write(f"file '{clip}'\n")
        video_out = work_dir / "video_concat.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_file), "-c", "copy", str(video_out)],
            check=True, capture_output=True,
        )

    # Prepare audio
    valid_audios = [a for a in scene_audios if a and a.exists()]
    if not valid_audios:
        if video_out != output_path:
            shutil.copy2(video_out, output_path)
        return output_path

    prepared: list[Path] = []
    for i, (audio, dur) in enumerate(zip(scene_audios, scene_durations)):
        if audio and audio.exists():
            prepared.append(audio)
        else:
            silence = work_dir / f"silence_{i:03d}.wav"
            subprocess.run(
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

    audio_only = work_dir / "audio_concat.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
         "-i", str(audio_list), "-c", "copy", str(audio_only)],
        check=True, capture_output=True,
    )

    subprocess.run(
        ["ffmpeg", "-y",
         "-i", str(video_out), "-i", str(audio_only),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart",
         str(output_path)],
        check=True, capture_output=True,
    )
    return output_path
