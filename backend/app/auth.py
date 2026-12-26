"""Per-user token authentication and profile isolation."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import Depends, Header, HTTPException, status

from .db import db_manager
from .models import EvalTokenRequest
from .safety import SafetyGuardian

CITY_COORDS: dict[str, tuple[float, float]] = {
    "hyderabad": (17.4350, 78.3800),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "mumbai": (19.0760, 72.8777),
    "chennai": (13.0827, 80.2707),
    "delhi": (28.6139, 77.2090),
    "pune": (18.5204, 73.8567),
}


def create_eval_user_and_token(req: EvalTokenRequest) -> str:
    """Create a fresh isolated user and return a unique bearer token."""
    user_id = f"usr_{secrets.token_hex(8)}"
    token = f"tg_{secrets.token_urlsafe(32)}"
    city_key = req.city.strip().lower()
    lat, lon = CITY_COORDS.get(city_key, (17.4350, 78.3800))
    safety = SafetyGuardian()

    user_doc = {
        "user_id": user_id,
        "diet": req.diet.value,
        "allergens": safety.normalize_allergens(req.allergens),
        "city": req.city.strip(),
        "budget": float(req.budget),
        "lat": lat,
        "lon": lon,
        "preferred_language": "en",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    db_manager.collection("users").insert_one(user_doc)
    db_manager.collection("tokens").insert_one(
        {
            "token": token,
            "user_id": user_id,
            "created_at": user_doc["created_at"],
        }
    )
    return token


def resolve_user_from_token(token: str) -> Optional[dict[str, Any]]:
    if not token:
        return None
    tok_doc = db_manager.collection("tokens").find_one({"token": token})
    if not tok_doc:
        return None
    return db_manager.collection("users").find_one({"user_id": tok_doc["user_id"]})


async def get_current_user(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token.",
        )
    token = authorization.split(" ", 1)[1].strip()
    user = resolve_user_from_token(token)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Bearer token.",
        )
    return user
