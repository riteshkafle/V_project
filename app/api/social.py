"""
Social account connections API.

Manages linked social media accounts for publishing clips.
Accounts are persisted to a JSON file (no Redis dependency).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/social")

ACCOUNTS_FILE = Path("/tmp/aivideogen/social_accounts.json")

PLATFORMS = {
    "youtube":    {"name": "YouTube",            "color": "#FF0000"},
    "tiktok":     {"name": "TikTok",             "color": "#000000"},
    "instagram":  {"name": "Instagram Business",  "color": "#E1306C"},
    "facebook":   {"name": "Facebook Page",       "color": "#1877F2"},
    "linkedin":   {"name": "LinkedIn",            "color": "#0A66C2"},
    "x":          {"name": "X",                   "color": "#000000"},
}


class ConnectRequest(BaseModel):
    platform: str
    account_name: str
    account_handle: str | None = None


class AccountResponse(BaseModel):
    id: str
    platform: str
    platform_label: str
    account_name: str
    account_handle: str
    connected_at: str
    status: str = "active"


def _load_accounts() -> list[dict]:
    if not ACCOUNTS_FILE.exists():
        return []
    return json.loads(ACCOUNTS_FILE.read_text())


def _save_accounts(accounts: list[dict]) -> None:
    ACCOUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps(accounts, indent=2))


@router.get("/platforms")
async def list_platforms():
    return PLATFORMS


@router.get("/accounts")
async def list_accounts(platform: str | None = None):
    accounts = _load_accounts()
    if platform and platform != "all":
        accounts = [a for a in accounts if a["platform"] == platform]
    return accounts


@router.post("/accounts", response_model=AccountResponse)
async def connect_account(req: ConnectRequest):
    if req.platform not in PLATFORMS:
        raise HTTPException(status_code=400, detail=f"Unknown platform: {req.platform}")

    accounts = _load_accounts()

    existing = [
        a for a in accounts
        if a["platform"] == req.platform
        and a["account_name"] == req.account_name
    ]
    if existing:
        raise HTTPException(status_code=409, detail="Account already connected.")

    account = {
        "id": str(uuid.uuid4())[:8],
        "platform": req.platform,
        "platform_label": PLATFORMS[req.platform]["name"],
        "account_name": req.account_name,
        "account_handle": req.account_handle or f"@{req.account_name.lower().replace(' ', '')}",
        "connected_at": datetime.now().isoformat(),
        "status": "active",
    }
    accounts.append(account)
    _save_accounts(accounts)
    return AccountResponse(**account)


@router.delete("/accounts/{account_id}")
async def disconnect_account(account_id: str):
    accounts = _load_accounts()
    before = len(accounts)
    accounts = [a for a in accounts if a["id"] != account_id]
    if len(accounts) == before:
        raise HTTPException(status_code=404, detail="Account not found.")
    _save_accounts(accounts)
    return {"status": "disconnected", "id": account_id}
