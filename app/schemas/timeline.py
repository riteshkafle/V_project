"""
Pydantic schemas for the video timeline JSON that Nemotron must produce.

The LLM is given the schema definition (as a JSON Schema string) inside its
system prompt so it can self-validate its output before returning it.
"""

from __future__ import annotations

from typing import Annotated
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Per-segment schema
# ---------------------------------------------------------------------------

class VideoSegment(BaseModel):
    """
    Represents one highlight clip within the final reel.

    All timestamps are in seconds (float) relative to the *source* video.
    The LLM must keep each segment between 2 s and 8 s — long enough to be
    readable, short enough to stay punchy on Reels/Shorts.
    """

    segment_index: Annotated[int, Field(ge=0, description="Zero-based position in the final reel")]

    source_timestamp_start: Annotated[
        float, Field(ge=0.0, description="Start time in the source video (seconds)")
    ]
    source_timestamp_end: Annotated[
        float, Field(gt=0.0, description="End time in the source video (seconds)")
    ]

    highlight_score: Annotated[
        float,
        Field(ge=0.0, le=10.0, description="LLM-rated excitement score. Used to order segments."),
    ]

    scene_description: str = Field(
        description="One sentence describing exactly what is happening on screen (for logging/debug)."
    )

    voiceover_text: str = Field(
        description=(
            "High-energy sports commentary for this segment, ≤15 words. "
            "Passed verbatim to NVIDIA Riva TTS. Avoid filler words."
        )
    )

    cosmos_video2video_prompt: str = Field(
        description=(
            "Detailed visual style prompt for NVIDIA Cosmos Video2World. "
            "Must include: sport type, action, cinematic style, lighting, camera motion. "
            "Example: 'Slow-motion basketball slam dunk, golden-hour arena lighting, "
            "Dutch angle tracking shot, hyper-realistic 4K, motion blur on crowd.'"
        )
    )

    on_screen_caption: str = Field(
        description=(
            "Short caption burned into the video (≤6 words, ALL CAPS). "
            "Example: 'WHAT A FINISH 🔥'"
        )
    )

    caption_position: Annotated[
        str,
        Field(
            pattern="^(top|center|bottom)$",
            description="Vertical position of the caption overlay.",
            default="bottom",
        ),
    ] = "bottom"

    @model_validator(mode="after")
    def end_after_start(self) -> "VideoSegment":
        duration = self.source_timestamp_end - self.source_timestamp_start
        if duration <= 0:
            raise ValueError("source_timestamp_end must be greater than source_timestamp_start.")
        if duration < 2.0 or duration > 8.0:
            raise ValueError(
                f"Segment duration {duration:.1f}s is out of the allowed 2–8 s range."
            )
        return self


# ---------------------------------------------------------------------------
# Top-level timeline schema
# ---------------------------------------------------------------------------

class VideoTimeline(BaseModel):
    """
    Root object that Nemotron returns after analyzing a source video.
    The entire reel assembly is driven from this single document.
    """

    job_id: str = Field(description="UUID from the ingestion step, echoed back for traceability.")

    source_title: str = Field(description="Title or filename of the original source video.")

    total_reel_duration_estimate: float = Field(
        description="Sum of all segment durations (seconds). Used for progress reporting."
    )

    sport_type: str = Field(
        description="Detected sport (e.g. 'basketball', 'soccer', 'tennis')."
    )

    overall_energy_level: Annotated[
        str,
        Field(
            pattern="^(low|medium|high|ultra)$",
            description="Controls TTS speaking rate and music BPM selection.",
        ),
    ]

    segments: Annotated[
        list[VideoSegment],
        Field(min_length=3, max_length=10, description="Ordered list of highlight segments."),
    ]

    background_music_style: str = Field(
        description=(
            "Descriptor for the music bed (e.g. 'trap hi-hats, heavy bass, 140 BPM'). "
            "Used as a prompt for a future music generation call."
        )
    )

    @model_validator(mode="after")
    def recalculate_duration(self) -> "VideoTimeline":
        calculated = sum(
            s.source_timestamp_end - s.source_timestamp_start for s in self.segments
        )
        self.total_reel_duration_estimate = round(calculated, 2)
        return self


# ---------------------------------------------------------------------------
# JSON Schema export — injected into the Nemotron system prompt
# ---------------------------------------------------------------------------

TIMELINE_JSON_SCHEMA: str = VideoTimeline.model_json_schema().__str__()

NEMOTRON_SYSTEM_PROMPT = f"""
You are a professional sports video editor AI.
Your task: analyze the provided video metadata/transcript and select the most exciting highlight moments.

OUTPUT RULES:
1. Return ONLY a single JSON object that strictly conforms to this JSON Schema — no markdown fences, no explanation.
2. Every field is required unless marked optional.
3. Keep each segment between 2 and 8 seconds.
4. Choose 3–10 segments that together build narrative arc: hook → escalation → climax.
5. cosmos_video2video_prompt must be cinematic and specific (minimum 20 words).
6. voiceover_text must be punchy and ≤15 words.

JSON SCHEMA:
{VideoTimeline.model_json_schema()}
""".strip()
