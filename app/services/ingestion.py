"""
Video Ingestion Service
Handles YouTube downloads and local file uploads with security validation.
"""

import os
import uuid
import hashlib
import mimetypes
from pathlib import Path
from typing import Optional

import yt_dlp
from fastapi import UploadFile, HTTPException

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TMP_DIR = Path(os.getenv("VIDEO_TMP_DIR", "/tmp/aivideogen"))
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_FILE_SIZE_MB", 102400)) * 1024 * 1024  # 100 GB
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_MIME_TYPES = {
    "video/mp4", "video/quicktime", "video/x-msvideo",
    "video/x-matroska", "video/webm",
}

TMP_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _generate_job_id() -> str:
    return str(uuid.uuid4())


def _safe_job_dir(job_id: str) -> Path:
    """Create and return an isolated scratch directory for one job."""
    job_dir = TMP_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def _verify_file_extension(filename: str) -> str:
    """Return the lowercased extension or raise if not allowed."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )
    return ext


def _verify_mime_type(file_path: Path) -> None:
    """
    Double-check the MIME type from the file content, not just the extension.
    Guards against renamed files (e.g. shell script saved as .mp4).
    """
    mime, _ = mimetypes.guess_type(str(file_path))
    if mime not in ALLOWED_MIME_TYPES:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=415,
            detail=f"File content does not match an allowed video MIME type (got {mime}).",
        )


def _sha256(file_path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# YouTube Download
# ---------------------------------------------------------------------------

class YouTubeDownloader:
    """
    Wraps yt-dlp to pull a video to a local temp directory.

    We request the best video+audio stream up to 1080p so Cosmos has
    enough detail to work with. yt-dlp merges streams into a single .mp4.
    """

    YDL_OPTS_BASE = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,         # never pull a whole playlist
        "max_filesize": MAX_FILE_SIZE_BYTES,
    }

    def download(self, url: str) -> tuple[str, Path]:
        """
        Download *url* to a unique job directory.

        Returns
        -------
        job_id : str
            UUID that tracks this job through the pipeline.
        video_path : Path
            Absolute path to the downloaded .mp4 file.
        """
        job_id = _generate_job_id()
        job_dir = _safe_job_dir(job_id)
        output_template = str(job_dir / "source.%(ext)s")

        opts = {
            **self.YDL_OPTS_BASE,
            "outtmpl": output_template,
        }

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                # yt-dlp resolves the final filename after merging
                downloaded_path = Path(ydl.prepare_filename(info))
                # If merge happened, the ext is always mp4
                if not downloaded_path.exists():
                    downloaded_path = downloaded_path.with_suffix(".mp4")
        except yt_dlp.utils.DownloadError as exc:
            raise HTTPException(status_code=422, detail=f"YouTube download failed: {exc}")

        if not downloaded_path.exists():
            raise HTTPException(status_code=500, detail="Download completed but output file not found.")

        _verify_mime_type(downloaded_path)
        return job_id, downloaded_path


# ---------------------------------------------------------------------------
# Local File Upload
# ---------------------------------------------------------------------------

class LocalFileUploader:
    """
    Accepts a FastAPI UploadFile, streams it to disk with size enforcement,
    then runs format validation.
    """

    async def save(self, upload: UploadFile) -> tuple[str, Path]:
        """
        Stream the uploaded file to disk.

        Returns
        -------
        job_id : str
        video_path : Path
        """
        if not upload.filename:
            raise HTTPException(status_code=400, detail="Uploaded file has no filename.")

        ext = _verify_file_extension(upload.filename)

        job_id = _generate_job_id()
        job_dir = _safe_job_dir(job_id)
        dest = job_dir / f"source{ext}"

        bytes_written = 0
        chunk_size = 1 << 20  # 1 MB chunks

        with open(dest, "wb") as out_file:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_FILE_SIZE_BYTES:
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_FILE_SIZE_BYTES // (1024**2)} MB limit.",
                    )
                out_file.write(chunk)

        _verify_mime_type(dest)
        return job_id, dest


# ---------------------------------------------------------------------------
# Unified entry point used by the API layer
# ---------------------------------------------------------------------------

youtube_downloader = YouTubeDownloader()
local_uploader = LocalFileUploader()
