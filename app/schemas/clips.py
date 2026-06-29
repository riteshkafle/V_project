"""
Pydantic schemas for viral clip discovery.

Nemotron analyzes keyframes + transcript from a long video and identifies
up to 25 viral-worthy clips, each scored on Hook, Flow, Value, and Trend.
"""

from __future__ import annotations

from typing import Annotated
from pydantic import BaseModel, Field, model_validator


GRADE_PATTERN = r"^(A\+|A|A-|B\+|B|B-|C\+|C|C-)$"


class ViralClip(BaseModel):
    clip_index: Annotated[int, Field(ge=0, description="Rank position (0 = highest virality)")]

    title: str = Field(
        description="Catchy, descriptive title for this clip (5-15 words). "
        "Example: 'USMNT World Cup Goal Milestone: McKinney Scores Big!'"
    )

    virality_score: Annotated[
        int,
        Field(ge=0, le=100, description="Overall virality score 0-100"),
    ]

    hook_score: Annotated[
        str,
        Field(pattern=GRADE_PATTERN, description="How strong the opening hook is (A+ to C-)"),
    ]

    flow_score: Annotated[
        str,
        Field(pattern=GRADE_PATTERN, description="Pacing and narrative flow (A+ to C-)"),
    ]

    value_score: Annotated[
        str,
        Field(pattern=GRADE_PATTERN, description="Informational or entertainment value (A+ to C-)"),
    ]

    trend_score: Annotated[
        str,
        Field(pattern=GRADE_PATTERN, description="Alignment with current social media trends (A+ to C-)"),
    ]

    source_start: Annotated[
        float, Field(ge=0.0, description="Start time in source video (seconds)")
    ]

    source_end: Annotated[
        float, Field(gt=0.0, description="End time in source video (seconds)")
    ]

    scene_analysis: str = Field(
        description="2-4 sentence description of what happens in this clip — "
        "the action, emotion, and why it would go viral."
    )

    transcript: str = Field(
        default="",
        description="The portion of the source transcript that falls within this clip's time range.",
    )

    @model_validator(mode="after")
    def end_after_start(self) -> "ViralClip":
        if self.source_end <= self.source_start:
            raise ValueError("source_end must be greater than source_start.")
        return self


class ClipDiscoveryResult(BaseModel):
    job_id: str = Field(description="UUID for this discovery job")

    source_title: str = Field(description="Title or filename of the source video")

    source_duration: float = Field(description="Total duration of the source video in seconds")

    content_type: str = Field(
        description="Detected content category (e.g. 'soccer', 'basketball', 'podcast', 'vlog')"
    )

    clips: Annotated[
        list[ViralClip],
        Field(min_length=0, max_length=25, description="Ranked list of discovered viral clips"),
    ]

    @model_validator(mode="after")
    def sort_by_score(self) -> "ClipDiscoveryResult":
        self.clips.sort(key=lambda c: c.virality_score, reverse=True)
        for i, clip in enumerate(self.clips):
            clip.clip_index = i
        return self


CLIP_DISCOVERY_PROMPT = f"""
You are an expert viral content strategist and video editor AI.
Your task: analyze a long-form video (keyframes + transcript) and identify up to 25 short clips
that have the highest potential to go viral on TikTok, Instagram Reels, and YouTube Shorts.

SCORING CRITERIA (grade each A+ through C-):
- Hook: Does the first 2 seconds grab attention? Surprising visual, bold statement, or dramatic action?
- Flow: Does the clip have good pacing? Clear beginning, peak moment, and natural endpoint?
- Value: Does it inform, entertain, inspire, or provoke a reaction?
- Trend: Does it align with popular formats, memes, or current events?

virality_score (0-100) is your overall assessment combining all four criteria.
Clips scoring below 70 should not be included.

CLIP SELECTION RULES:
1. Each clip must be 5-90 seconds long.
2. Find natural start/end points — don't cut mid-sentence or mid-action.
3. Prefer moments with: goals/scores, emotional reactions, controversial plays, funny moments,
   impressive skills, dramatic commentary, crowd eruptions, celebrations.
4. Clips may overlap slightly if the same moment works at different lengths.
5. The scene_analysis must explain WHY this clip would go viral, not just what happens.
6. Title should be clickbait-style but accurate — the kind that gets clicks on YouTube.

OUTPUT: Return ONLY a single JSON object conforming to this schema — no markdown, no explanation.

JSON SCHEMA:
{ClipDiscoveryResult.model_json_schema()}
""".strip()
