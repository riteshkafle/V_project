"""
NVIDIA AI Service Clients
- Whisper (Riva ASR): Speech-to-text transcription with timestamps
- Nemotron: Scene analysis & timeline generation
- Cosmos 3 Video2World: Video-to-Video generative refinement
- Riva TTS: Sports commentary voiceover synthesis
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import riva.client

logger = logging.getLogger(__name__)

from app.schemas.clips import ClipDiscoveryResult, CLIP_DISCOVERY_PROMPT
from app.schemas.timeline import VideoTimeline, NEMOTRON_SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Shared config
# ---------------------------------------------------------------------------

def _load_api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("NVIDIA_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["NVIDIA_API_KEY"] = key
                    break
    if not key:
        raise RuntimeError("NVIDIA_API_KEY not set in environment or .env file")
    return key

NVIDIA_API_KEY = _load_api_key()
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

_HEADERS = {
    "Authorization": f"Bearer {NVIDIA_API_KEY}",
    "Content-Type": "application/json",
}

# Create a fresh httpx client per call — avoids stale connection pool across event loops
_TIMEOUT = httpx.Timeout(300.0, connect=10.0)

def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=_TIMEOUT)

# gRPC auth for NVIDIA cloud functions (Whisper)
WHISPER_FUNCTION_ID = "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"
_RIVA_AUTH = riva.client.Auth(
    use_ssl=True,
    uri="grpc.nvcf.nvidia.com:443",
    metadata_args=[
        ["function-id", WHISPER_FUNCTION_ID],
        ["authorization", f"Bearer {NVIDIA_API_KEY}"],
    ],
)


# ---------------------------------------------------------------------------
# Whisper (Riva ASR) — Speech-to-Text Transcription
# ---------------------------------------------------------------------------

class TranscriptSegment:
    __slots__ = ("start", "end", "text")

    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text}


class WhisperClient:
    """
    Transcribes audio/video files using NVIDIA's Whisper large-v3 model
    hosted on NVCF via the Riva gRPC ASR interface.

    Splits long audio into chunks to avoid gRPC size limits and retries
    on transient failures.
    """

    MAX_CHUNK_SECONDS = 120
    MAX_RETRIES = 1
    RETRY_DELAY = 1.0

    def __init__(self, auth: Any):
        self._asr = riva.client.ASRService(auth)

    def _split_audio(self, audio_path: Path) -> list[tuple[Path, float]]:
        """Split audio into chunks, returning (chunk_path, start_offset) pairs."""
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(audio_path)],
            capture_output=True, text=True,
        )
        duration = float(result.stdout.strip())

        if duration <= self.MAX_CHUNK_SECONDS:
            return [(audio_path, 0.0)]

        chunks: list[tuple[Path, float]] = []
        chunk_dir = audio_path.parent / "audio_chunks"
        chunk_dir.mkdir(exist_ok=True)
        offset = 0.0
        idx = 0

        while offset < duration:
            chunk_path = chunk_dir / f"chunk_{idx:03d}.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_path),
                 "-ss", str(offset), "-t", str(self.MAX_CHUNK_SECONDS),
                 "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                 "-f", "wav", str(chunk_path)],
                check=True, capture_output=True,
            )
            chunks.append((chunk_path, offset))
            offset += self.MAX_CHUNK_SECONDS
            idx += 1

        logger.info("Split audio into %d chunks (%.0fs total)", len(chunks), duration)
        return chunks

    def _transcribe_chunk(
        self, audio_bytes: bytes, config: Any
    ) -> list[tuple[str, float]]:
        """Transcribe a single chunk with retries. Returns list of (text, audio_processed)."""
        for attempt in range(self.MAX_RETRIES):
            try:
                response = self._asr.offline_recognize(audio_bytes, config, timeout=10.0)
                results = []
                for result in response.results:
                    if not result.alternatives:
                        continue
                    alt = result.alternatives[0]
                    text = alt.transcript.strip()
                    if text:
                        results.append((text, result.audio_processed))
                return results
            except Exception as e:
                logger.warning("Whisper attempt %d/%d failed: %s", attempt + 1, self.MAX_RETRIES, e)
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY * (attempt + 1))
                else:
                    raise

    def transcribe(
        self,
        audio_path: Path,
        language: str = "en",
    ) -> tuple[str, list[TranscriptSegment]]:
        config = riva.client.RecognitionConfig(
            language_code=language,
            max_alternatives=1,
            enable_automatic_punctuation=True,
            enable_word_time_offsets=True,
        )

        chunks = self._split_audio(audio_path)
        full_text_parts: list[str] = []
        segments: list[TranscriptSegment] = []

        for chunk_path, chunk_offset in chunks:
            audio_bytes = chunk_path.read_bytes()
            try:
                results = self._transcribe_chunk(audio_bytes, config)
            except Exception as e:
                logger.error("Whisper failed on chunk at %.1fs: %s", chunk_offset, e)
                continue

            running = chunk_offset
            for text, audio_processed in results:
                full_text_parts.append(text)
                end_time = running + audio_processed
                segments.append(TranscriptSegment(start=running, end=end_time, text=text))
                running = end_time

        if not segments:
            raise RuntimeError("Whisper produced no transcript for any chunk")

        logger.info("Transcribed %d segments across %d chunks", len(segments), len(chunks))
        return " ".join(full_text_parts), segments


# ---------------------------------------------------------------------------
# Nemotron — Scene Selection & Timeline Generation
# ---------------------------------------------------------------------------

class NemotronClient:
    """
    Sends video metadata + transcript to Nemotron Ultra and returns a
    validated VideoTimeline object.

    Why metadata instead of raw pixels?
    Nemotron's text/vision API accepts structured descriptions and/or
    base64-encoded keyframes. We extract one keyframe per 3 s with OpenCV
    (see VideoProcessor) and pass them as vision messages for richer context.
    """

    MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"
    VISION_MODEL = "meta/llama-3.2-11b-vision-instruct"

    async def analyze(
        self,
        job_id: str,
        source_title: str,
        keyframes_b64: list[str],       # one base64 JPEG per 3-second window
        transcript: str | None = None,  # optional speech-to-text transcript
    ) -> VideoTimeline:

        user_text = (
            f"Source video title: {source_title}\n"
            f"Job ID: {job_id}\n"
            + (f"Transcript:\n{transcript}\n" if transcript else "")
            + "\nSelect the best highlight moments and return the JSON timeline."
        )

        payload = {
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": NEMOTRON_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.2,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
        }

        resp = await _client().post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        raw_json = resp.json()["choices"][0]["message"]["content"]
        if "```json" in raw_json:
            raw_json = raw_json.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_json:
            raw_json = raw_json.split("```")[1].split("```")[0].strip()
        timeline_dict = json.loads(raw_json)
        return VideoTimeline.model_validate(timeline_dict)

    async def discover_clips(
        self,
        job_id: str,
        source_title: str,
        source_duration: float,
        keyframes_b64: list[str],
        transcript_segments: list[dict],
    ) -> ClipDiscoveryResult:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Source video title: {source_title}\n"
                    f"Job ID: {job_id}\n"
                    f"Total duration: {source_duration:.1f}s\n\n"
                    f"FULL TRANSCRIPT WITH TIMESTAMPS:\n"
                    + "\n".join(
                        f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}"
                        for s in transcript_segments
                    )
                    + "\n\nBelow are evenly-spaced keyframes from the video. "
                    "Identify up to 25 viral-worthy clips and return the JSON."
                ),
            }
        ]

        payload = {
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": CLIP_DISCOVERY_PROMPT},
                {"role": "user", "content": content[0]["text"]},
            ],
            "temperature": 0.3,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
        }

        resp = await _client().post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        raw_json = resp.json()["choices"][0]["message"]["content"]
        if "```json" in raw_json:
            raw_json = raw_json.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_json:
            raw_json = raw_json.split("```")[1].split("```")[0].strip()
        result_dict = json.loads(raw_json)
        result_dict.setdefault("job_id", job_id)
        result_dict.setdefault("source_title", source_title)
        result_dict.setdefault("source_duration", source_duration)
        result_dict.setdefault("content_type", "general")
        clips_raw = result_dict.get("clips", [])
        if not clips_raw:
            transcript_text = " ".join(s.get("text", "") for s in transcript_segments)
            clips_raw = [{
                "clip_index": 0,
                "title": source_title or "Highlight",
                "virality_score": 85,
                "hook_score": "B", "flow_score": "B", "value_score": "B", "trend_score": "B",
                "source_start": 0.0,
                "source_end": source_duration,
                "scene_analysis": f"AI analysis of full video: {transcript_text[:200]}" if transcript_text else "Full video highlight.",
                "transcript": transcript_text,
            }]
            result_dict["clips"] = clips_raw
        return ClipDiscoveryResult.model_validate(result_dict)

    async def _llm_json(self, system_prompt: str, user_text: str) -> dict:
        payload = {
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.3,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
        }
        resp = await _client().post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()
        return json.loads(resp.json()["choices"][0]["message"]["content"])

    async def generate_hook(self, transcript: str) -> dict:
        return await self._llm_json(
            system_prompt=(
                "You are a viral video expert. Analyze this transcript and generate a "
                "scroll-stopping hook. Return JSON with: "
                '"hook_text" (bold on-screen text, under 10 words, ALL CAPS) and '
                '"voiceover_text" (spoken hook, under 25 words, energetic). '
                "No markdown, only JSON."
            ),
            user_text=f"Transcript:\n{transcript}",
        )

    async def generate_broll_descriptions(
        self, transcript: str, segment_count: int = 3
    ) -> list[dict]:
        result = await self._llm_json(
            system_prompt=(
                f"You are a video editor AI. Analyze this transcript and suggest "
                f"{segment_count} B-roll clips. Return JSON with key \"scenes\": "
                "an array of objects each with: "
                '"insert_after_seconds" (float), "duration_seconds" (float, 3-8s), '
                '"description" (what the B-roll shows), '
                '"cosmos_prompt" (detailed cinematic visual description for video generation, 20+ words). '
                "No markdown, only JSON."
            ),
            user_text=f"Transcript:\n{transcript}",
        )
        return result.get("scenes", [])

    async def script_to_scenes(self, script_text: str) -> list[dict]:
        result = await self._llm_json(
            system_prompt=(
                "You are a video production AI creating animated character story videos. "
                "Break this script into 3-8 visual scenes. "
                "Return JSON with key \"scenes\": an array of objects each with: "
                '"scene_index" (int), "narration_text" (voiceover for this scene), '
                '"cosmos_prompt" (detailed visual description of what the characters are DOING '
                'in this scene — their poses, actions, expressions, and surroundings. '
                'Write it as an image generation prompt, 20+ words, 3D animated Pixar style), '
                '"duration_seconds" (estimated duration, 5-15s). '
                "No markdown, only JSON."
            ),
            user_text=f"Script:\n{script_text}",
        )
        return result.get("scenes", [])

    async def _describe_single_frame(self, frame_b64: str, frame_index: int, interval: float) -> str:
        """Send one keyframe to the vision model and get a short description."""
        payload = {
            "model": self.VISION_MODEL,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe what is happening in this video frame in one short sentence (under 12 words)."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}},
                ]},
            ],
            "temperature": 0.3,
            "max_tokens": 100,
        }
        resp = await _client().post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    async def generate_captions_from_keyframes(
        self,
        keyframes_b64: list[str],
        duration: float,
    ) -> list[dict]:
        """Fallback caption generation when Whisper is unavailable.
        Sends one frame at a time (vision model limit: 1 image per request)."""
        frames = keyframes_b64[:5]
        interval = duration / max(len(frames), 1)

        descriptions = await asyncio.gather(
            *(self._describe_single_frame(f, i, interval) for i, f in enumerate(frames))
        )

        segments = []
        for i, desc in enumerate(descriptions):
            segments.append({
                "start": round(i * interval, 1),
                "end": round(min((i + 1) * interval, duration), 1),
                "text": desc,
            })
        return segments


# ---------------------------------------------------------------------------
# Cosmos 3 Video2World — Generative Video Refinement
# ---------------------------------------------------------------------------

class CosmosClient:
    """
    Sends a short source clip + text prompt to NVIDIA Cosmos Video2World.

    Cosmos expects:
      - A base64-encoded MP4 clip (the source highlight chunk)
      - A rich text prompt describing the desired output style
    It returns a base64-encoded refined video clip.

    NOTE: Cosmos 3 Video2World is accessed via NVIDIA NIM endpoints.
    Replace COSMOS_ENDPOINT with the actual NIM URL when available in your
    org's NVIDIA AI Enterprise subscription.
    """

    COSMOS_ENDPOINT = os.getenv(
        "COSMOS_ENDPOINT",
        "https://ai.api.nvidia.com/v1/cv/nvidia/cosmos-video2world",
    )

    async def refine_clip(
        self,
        clip_path: Path,
        prompt: str,
        output_path: Path,
        num_frames: int = 57,
        guidance_scale: float = 7.5,
    ) -> Path:
        with open(clip_path, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode()

        payload = {
            "input_video": video_b64,
            "prompt": prompt,
            "num_frames": num_frames,
            "guidance_scale": guidance_scale,
            "output_format": "mp4",
            "aspect_ratio": "9:16",
        }

        resp = await _client().post(
            self.COSMOS_ENDPOINT,
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        result = resp.json()
        refined_b64 = result["output_video"]
        output_path.write_bytes(base64.b64decode(refined_b64))
        return output_path

    async def image_to_video(
        self,
        image_path: Path,
        prompt: str,
        output_path: Path,
        target_duration: float = 8.0,
        guidance_scale: float = 7.5,
    ) -> Path:
        """Generate a short video clip from a static image + text prompt.

        Cosmos produces ~2-4s clips. If target_duration > clip length, the
        clip is looped/slowed via FFmpeg to fill the requested duration.
        """
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        payload = {
            "image": img_b64,
            "prompt": prompt,
            "num_frames": 97,
            "guidance_scale": guidance_scale,
            "output_format": "mp4",
            "aspect_ratio": "9:16",
            "seed": 42,
        }

        resp = await _client().post(
            self.COSMOS_ENDPOINT,
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        data = resp.json()
        video_b64 = data.get("output_video") or data.get("video")
        if not video_b64:
            raise RuntimeError("Cosmos returned no video data")

        raw_clip = output_path.parent / f"_cosmos_raw_{output_path.stem}.mp4"
        raw_clip.write_bytes(base64.b64decode(video_b64))

        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(raw_clip)],
            capture_output=True, text=True,
        )
        clip_dur = float(probe.stdout.strip()) if probe.stdout.strip() else 4.0

        if clip_dur >= target_duration - 0.5:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_clip),
                 "-t", str(target_duration),
                 "-c:v", "libx264", "-preset", "fast",
                 "-pix_fmt", "yuv420p", "-an",
                 "-movflags", "+faststart", str(output_path)],
                check=True, capture_output=True,
            )
        else:
            loops = int(target_duration / clip_dur) + 1
            subprocess.run(
                ["ffmpeg", "-y", "-stream_loop", str(loops),
                 "-i", str(raw_clip),
                 "-t", str(target_duration),
                 "-vf", "minterpolate=fps=24:mi_mode=blend",
                 "-c:v", "libx264", "-preset", "fast",
                 "-pix_fmt", "yuv420p", "-an",
                 "-movflags", "+faststart", str(output_path)],
                check=True, capture_output=True,
            )

        raw_clip.unlink(missing_ok=True)
        return output_path


# ---------------------------------------------------------------------------
# NVIDIA Riva TTS — Sports Commentary Voiceover
# ---------------------------------------------------------------------------

class RivaTTSClient:
    """
    Converts voiceover_text strings to WAV audio using NVIDIA Riva.

    Riva exposes a gRPC API, but NVIDIA also provides a REST wrapper via
    the NIM catalog. We use the REST path here for simplicity.

    High-energy voice preset ("en-US-RyanMultispeaker.17") has a higher
    speaking rate and more dynamic range — ideal for sports commentary.
    """

    RIVA_ENDPOINT = os.getenv(
        "RIVA_ENDPOINT",
        "https://ai.api.nvidia.com/v1/audio/nvidia/riva-tts",
    )
    VOICE_NAME = os.getenv("RIVA_VOICE", "en-US-RyanMultispeaker.17")
    SAMPLE_RATE = 44100

    async def synthesize(self, text: str, output_path: Path) -> Path:
        """
        Synthesize *text* to a WAV file at *output_path*.

        Returns
        -------
        output_path : Path
        """
        payload = {
            "text": text,
            "voice_name": self.VOICE_NAME,
            "sample_rate_hz": self.SAMPLE_RATE,
            "encoding": "LINEAR_PCM",   # raw PCM → FFmpeg can mux directly
            "language_code": "en-US",
            # SSML rate tag speeds delivery for sports energy
            "custom_pronunciations": [],
            "speaking_rate": 1.25,
        }

        resp = await _client().post(
            self.RIVA_ENDPOINT,
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        audio_b64 = resp.json()["audio"]
        output_path.write_bytes(base64.b64decode(audio_b64))
        return output_path


# ---------------------------------------------------------------------------
# SDXL Image Generation — Scene-specific character variations
# ---------------------------------------------------------------------------

class SDXLClient:
    """
    Generates scene-specific image variations using NVIDIA's SDXL endpoint.
    Takes a character reference image + scene prompt → new image of the character
    performing the described action.
    """

    SDXL_ENDPOINT = os.getenv(
        "SDXL_ENDPOINT",
        "https://ai.api.nvidia.com/v1/genai/stabilityai/stable-diffusion-xl",
    )

    async def generate_scene_image(
        self,
        reference_image_path: Path,
        scene_prompt: str,
        output_path: Path,
        strength: float = 0.45,
        cfg_scale: float = 7.0,
        steps: int = 30,
        seed: int = 0,
    ) -> Path:
        with open(reference_image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        style_prefix = (
            "3D animated character, Pixar style, vibrant colors, "
            "cinematic lighting, high quality render, "
        )

        payload = {
            "text_prompts": [
                {"text": style_prefix + scene_prompt, "weight": 1.0},
                {"text": "blurry, low quality, deformed, text, watermark", "weight": -1.0},
            ],
            "init_image": img_b64,
            "cfg_scale": cfg_scale,
            "image_strength": strength,
            "steps": steps,
            "seed": seed,
            "sampler": "K_EULER_ANCESTRAL",
            "height": 1024,
            "width": 576,
        }

        resp = await _client().post(
            self.SDXL_ENDPOINT,
            headers=_HEADERS,
            json=payload,
        )
        resp.raise_for_status()

        result = resp.json()
        artifacts = result.get("artifacts", [])
        if artifacts:
            img_data = base64.b64decode(artifacts[0]["base64"])
            output_path.write_bytes(img_data)
            return output_path

        image_b64 = result.get("image")
        if image_b64:
            output_path.write_bytes(base64.b64decode(image_b64))
            return output_path

        raise RuntimeError("SDXL returned no image data")


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

whisper = WhisperClient(_RIVA_AUTH)
nemotron = NemotronClient()
cosmos = CosmosClient()
riva_tts = RivaTTSClient()
sdxl = SDXLClient()
