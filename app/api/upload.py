"""
Chunked upload API for large video files (up to 100 GB).

Flow:
  1. POST /api/upload/init   → creates upload session, returns upload_id
  2. POST /api/upload/chunk  → sends one chunk (10 MB default)
  3. POST /api/upload/finish  → assembles chunks, validates, returns job_id
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections import defaultdict
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.services.ingestion import (
    TMP_DIR,
    MAX_FILE_SIZE_BYTES,
    ALLOWED_EXTENSIONS,
    _verify_file_extension,
    _verify_mime_type,
    _generate_job_id,
    _safe_job_dir,
)

router = APIRouter(prefix="/api/upload")

UPLOAD_SESSIONS_DIR = TMP_DIR / "_uploads"
UPLOAD_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

_upload_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def _session_dir(upload_id: str) -> Path:
    d = UPLOAD_SESSIONS_DIR / upload_id
    if not d.exists():
        raise HTTPException(status_code=404, detail=f"Upload session '{upload_id}' not found.")
    return d


def _session_meta(upload_id: str) -> dict:
    meta_file = _session_dir(upload_id) / "meta.json"
    return json.loads(meta_file.read_text())


def _save_session_meta(upload_id: str, meta: dict) -> None:
    meta_file = UPLOAD_SESSIONS_DIR / upload_id / "meta.json"
    meta_file.write_text(json.dumps(meta))


@router.post("/init")
async def init_upload(
    filename: str = Form(...),
    file_size: int = Form(...),
    chunk_size: int = Form(default=10 * 1024 * 1024),
):
    ext = _verify_file_extension(filename)

    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File size ({file_size / (1024**3):.1f} GB) exceeds the {MAX_FILE_SIZE_BYTES / (1024**3):.0f} GB limit.",
        )

    upload_id = str(uuid.uuid4())[:12]
    session_dir = UPLOAD_SESSIONS_DIR / upload_id
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "chunks").mkdir()

    total_chunks = (file_size + chunk_size - 1) // chunk_size

    meta = {
        "upload_id": upload_id,
        "filename": filename,
        "extension": ext,
        "file_size": file_size,
        "chunk_size": chunk_size,
        "total_chunks": total_chunks,
        "received_chunks": [],
        "bytes_received": 0,
        "status": "uploading",
    }
    _save_session_meta(upload_id, meta)

    return {
        "upload_id": upload_id,
        "chunk_size": chunk_size,
        "total_chunks": total_chunks,
    }


@router.post("/chunk")
async def upload_chunk(
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
):
    meta = _session_meta(upload_id)

    if meta["status"] != "uploading":
        raise HTTPException(status_code=400, detail="Upload session is not active.")

    if chunk_index < 0 or chunk_index >= meta["total_chunks"]:
        raise HTTPException(status_code=400, detail=f"Invalid chunk index {chunk_index}.")

    # Save chunk file first (unique path per chunk — no race here)
    chunk_path = _session_dir(upload_id) / "chunks" / f"{chunk_index:06d}"
    data = await chunk.read()
    chunk_path.write_bytes(data)

    # Update metadata under lock to prevent concurrent overwrites
    async with _upload_locks[upload_id]:
        meta = _session_meta(upload_id)
        if chunk_index not in meta["received_chunks"]:
            meta["received_chunks"].append(chunk_index)
            meta["received_chunks"].sort()
            meta["bytes_received"] += len(data)
            _save_session_meta(upload_id, meta)

    return {
        "status": "ok",
        "chunk_index": chunk_index,
        "received": len(meta["received_chunks"]),
        "total": meta["total_chunks"],
        "progress": round(len(meta["received_chunks"]) / meta["total_chunks"] * 100, 1),
    }


@router.post("/finish")
async def finish_upload(upload_id: str = Form(...)):
    meta = _session_meta(upload_id)

    # Verify chunks by scanning actual files on disk (not metadata, which can race)
    chunks_dir = _session_dir(upload_id) / "chunks"
    existing = {int(f.name) for f in chunks_dir.iterdir() if f.name.isdigit()}
    expected = set(range(meta["total_chunks"]))
    missing = expected - existing
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing {len(missing)} chunks: {sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}",
        )

    job_id = _generate_job_id()
    job_dir = _safe_job_dir(job_id)
    dest = job_dir / f"source{meta['extension']}"

    chunks_dir = _session_dir(upload_id) / "chunks"
    with open(dest, "wb") as out:
        for i in range(meta["total_chunks"]):
            chunk_path = chunks_dir / f"{i:06d}"
            out.write(chunk_path.read_bytes())
            chunk_path.unlink()

    _verify_mime_type(dest)

    meta["status"] = "complete"
    meta["job_id"] = job_id
    _save_session_meta(upload_id, meta)

    import shutil
    shutil.rmtree(_session_dir(upload_id), ignore_errors=True)
    _upload_locks.pop(upload_id, None)

    return {
        "job_id": job_id,
        "video_path": str(dest),
        "file_size": meta["file_size"],
        "status": "ready",
    }


@router.get("/status/{upload_id}")
async def upload_status(upload_id: str):
    meta = _session_meta(upload_id)
    chunks_dir = _session_dir(upload_id) / "chunks"
    received = sum(1 for f in chunks_dir.iterdir() if f.name.isdigit())
    return {
        "upload_id": upload_id,
        "status": meta["status"],
        "received": received,
        "total": meta["total_chunks"],
        "bytes_received": meta["bytes_received"],
        "file_size": meta["file_size"],
        "progress": round(received / meta["total_chunks"] * 100, 1),
    }
