"""
API endpoints for video processing and viral clip discovery.

Celery-dependent endpoints (process-video, discover-clips, feature/*) import
the pipeline module lazily so the server starts even without Redis.
"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.services.ingestion import local_uploader, youtube_downloader, _generate_job_id, _safe_job_dir

router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ProcessResponse(BaseModel):
    job_id: str
    status: str = "queued"
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str          # queued | processing | done | failed
    stage: str | None = None
    output_url: str | None = None
    clips: list | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_pipeline():
    try:
        from app.workers.pipeline import run_pipeline, discover_clips_pipeline, FEATURE_TASKS
        return run_pipeline, discover_clips_pipeline, FEATURE_TASKS
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Celery/Redis not available. Use /api/sync-feature/ for FFmpeg features. ({exc})",
        )


async def _ingest(
    file: UploadFile | None,
    youtube_url: str | None,
) -> tuple[str, str, str]:
    if file is None and youtube_url is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either a 'file' upload or a 'youtube_url' form field.",
        )
    if file is not None and youtube_url is not None:
        raise HTTPException(
            status_code=400,
            detail="Provide only one of 'file' or 'youtube_url', not both.",
        )

    if youtube_url:
        job_id, video_path = youtube_downloader.download(youtube_url)
        source_title = youtube_url
    else:
        job_id, video_path = await local_uploader.save(file)
        source_title = file.filename or "uploaded_video"

    return job_id, str(video_path), source_title


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/process-video", response_model=ProcessResponse)
async def process_video(
    file: UploadFile | None = File(default=None),
    youtube_url: str | None = Form(default=None),
):
    run_pipeline, _, _ = _get_pipeline()
    job_id, video_path, source_title = await _ingest(file, youtube_url)

    run_pipeline.delay(
        job_id=job_id,
        video_path=video_path,
        source_title=source_title,
    )

    return ProcessResponse(
        job_id=job_id,
        status="queued",
        message=f"Video received and queued. Poll /api/job/{job_id} for status.",
    )


@router.post("/discover-clips", response_model=ProcessResponse)
async def discover_clips(
    file: UploadFile | None = File(default=None),
    youtube_url: str | None = Form(default=None),
):
    _, discover_clips_pipeline, _ = _get_pipeline()
    job_id, video_path, source_title = await _ingest(file, youtube_url)

    discover_clips_pipeline.delay(
        job_id=job_id,
        video_path=video_path,
        source_title=source_title,
    )

    return ProcessResponse(
        job_id=job_id,
        status="queued",
        message=f"Clip discovery queued. Poll /api/job/{job_id} for results.",
    )


VALID_FEATURES = {
    "long-to-shorts", "ai-captions", "video-editor", "enhance-speech",
    "ai-reframe", "ai-broll", "ai-hook", "upscale", "script-to-video",
}


@router.post("/feature/{feature_name}", response_model=ProcessResponse)
async def run_feature(
    feature_name: str,
    file: UploadFile | None = File(default=None),
    youtube_url: str | None = Form(default=None),
    script_text: str | None = Form(default=None),
    start_time: float | None = Form(default=None),
    end_time: float | None = Form(default=None),
    aspect_ratio: str | None = Form(default=None),
    target_resolution: str | None = Form(default=None),
):
    if feature_name not in VALID_FEATURES:
        raise HTTPException(status_code=404, detail=f"Unknown feature: {feature_name}")

    _, _, FEATURE_TASKS = _get_pipeline()

    if feature_name == "script-to-video":
        if not script_text:
            raise HTTPException(status_code=400, detail="script_text is required.")
        job_id = _generate_job_id()
        _safe_job_dir(job_id)
        video_path = None
        source_title = "script"
    else:
        job_id, video_path, source_title = await _ingest(file, youtube_url)

    options: dict = {}
    if start_time is not None:
        options["start_time"] = start_time
    if end_time is not None:
        options["end_time"] = end_time
    if aspect_ratio:
        options["aspect_ratio"] = aspect_ratio
    if target_resolution:
        options["target_resolution"] = target_resolution
    if script_text:
        options["script_text"] = script_text

    FEATURE_TASKS[feature_name].delay(
        job_id=job_id,
        video_path=str(video_path) if video_path else None,
        source_title=source_title,
        options=options,
    )

    return ProcessResponse(
        job_id=job_id,
        status="queued",
        message=f"Feature '{feature_name}' queued. Poll /api/job/{job_id} for status.",
    )


@router.get("/job/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Poll the status of any pipeline job."""
    from app.workers.state import get_job_state

    state = get_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    return JobStatusResponse(**state)


@router.get("/job/{job_id}/clips/{clip_index}")
async def get_clip_detail(job_id: str, clip_index: int):
    """Get full detail for a single discovered clip."""
    from app.workers.state import get_job_state

    state = get_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if state.get("status") != "done" or not state.get("clips"):
        raise HTTPException(status_code=400, detail="Clips not available yet.")

    clips = state["clips"]
    if clip_index < 0 or clip_index >= len(clips):
        raise HTTPException(status_code=404, detail=f"Clip index {clip_index} not found.")

    return clips[clip_index]
