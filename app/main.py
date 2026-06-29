"""FastAPI application entry point."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.process import router as process_router
from app.api.social import router as social_router
from app.api.upload import router as upload_router
from app.api.sync_process import router as sync_router
from app.workers.state import cleanup_zombie_jobs

app = FastAPI(
    title="AI Sports Reel Generator",
    description="NVIDIA-powered short-form sports highlight engine",
    version="0.1.0",
)

cleaned = cleanup_zombie_jobs()
if cleaned:
    import logging
    logging.getLogger(__name__).info("Cleaned up %d zombie jobs from previous run", cleaned)

app.include_router(process_router)
app.include_router(social_router)
app.include_router(upload_router)
app.include_router(sync_router)

STATIC_DIR = Path(__file__).parent / "static"

# Serve generated media (thumbnails, previews, reels)
Path("/tmp/aivideogen").mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory="/tmp/aivideogen"), name="media")

# Serve frontend static assets (CSS, JS)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/clips.html")
async def clips_page():
    return FileResponse(STATIC_DIR / "clips.html")
