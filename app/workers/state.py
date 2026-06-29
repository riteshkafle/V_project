"""
Job state storage.
Uses Redis when available, falls back to JSON files for local dev.
"""

import json
import os
from pathlib import Path

_TTL = 60 * 60 * 24  # 24 hours

_redis = None
try:
    import redis
    _redis = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/2"))
    _redis.ping()
except Exception:
    _redis = None

_STATE_DIR = Path("/tmp/aivideogen/_state")
_STATE_DIR.mkdir(parents=True, exist_ok=True)


def set_job_state(job_id: str, state: dict) -> None:
    if _redis:
        _redis.set(f"job:{job_id}", json.dumps(state), ex=_TTL)
    else:
        (_STATE_DIR / f"{job_id}.json").write_text(json.dumps(state))


def cleanup_zombie_jobs() -> int:
    """Mark any 'processing' jobs as failed on server startup (threads died)."""
    count = 0
    if _redis:
        return 0
    for f in _STATE_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text())
            if data.get("status") == "processing":
                data["status"] = "failed"
                data["error"] = "Server restarted while processing. Please re-upload."
                f.write_text(json.dumps(data))
                count += 1
        except Exception:
            pass
    return count


def get_job_state(job_id: str) -> dict | None:
    if _redis:
        raw = _redis.get(f"job:{job_id}")
        if raw is None:
            return None
        data = json.loads(raw)
    else:
        state_file = _STATE_DIR / f"{job_id}.json"
        if not state_file.exists():
            return None
        data = json.loads(state_file.read_text())
    data["job_id"] = job_id
    return data
