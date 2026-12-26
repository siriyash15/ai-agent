"""Per-user authentication (signup, login, profile, eval tokens) and profile isolation."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any, Optional

import bcrypt
from fastapi import Depends, Header, HTTPException, status

from .db import db_manager
from .models import EvalTokenRequest, LoginRequest, ProfileUpdateRequest, SignupRequest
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


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def sanitize_user(user_doc: dict[str, Any]) -> dict[str, Any]:
    """Return user profile without sensitive fields like password_hash or internal _id."""
    return {k: v for k, v in user_doc.items() if k not in ("password_hash", "_id")}


def _issue_token_for_user(user_id: str) -> str:
    token = f"tg_{secrets.token_urlsafe(32)}"
    db_manager.collection("tokens").insert_one(
        {
            "token": token,
            "user_id": user_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return token


def create_eval_user_and_token(req: EvalTokenRequest) -> str:
    """Create a fresh isolated user and return a unique bearer token."""
    user_id = f"usr_{secrets.token_hex(8)}"
    city_key = req.city.strip().lower()
    lat, lon = CITY_COORDS.get(city_key, (17.4350, 78.3800))
    safety = SafetyGuardian()

    user_doc = {
        "user_id": user_id,
        "role": "eval",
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
    return _issue_token_for_user(user_id)


def signup_user(req: SignupRequest) -> tuple[str, dict[str, Any]]:
    email = req.email.strip().lower()
    existing = db_manager.collection("users").find_one({"email": email})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_id = f"usr_{secrets.token_hex(8)}"
    city_clean = req.city.strip()
    lat, lon = CITY_COORDS.get(city_clean.lower(), (17.4350, 78.3800))
    safety = SafetyGuardian()

    user_doc = {
        "user_id": user_id,
        "role": "customer",
        "name": req.name.strip(),
        "email": email,
        "password_hash": hash_password(req.password),
        "diet": req.diet.value,
        "allergens": safety.normalize_allergens(req.allergens),
        "city": city_clean,
        "budget": float(req.budget),
        "lat": lat,
        "lon": lon,
        "preferred_language": "en",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    db_manager.collection("users").insert_one(user_doc)
    token = _issue_token_for_user(user_id)
    return token, sanitize_user(user_doc)


def login_user(req: LoginRequest) -> tuple[str, dict[str, Any]]:
    email = req.email.strip().lower()
    user_doc = db_manager.collection("users").find_one({"email": email})
    if not user_doc or not user_doc.get("password_hash") or not verify_password(req.password, user_doc["password_hash"]):
        # Generic error to avoid account enumeration
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    token = _issue_token_for_user(user_doc["user_id"])
    return token, sanitize_user(user_doc)


def update_user_profile(user_id: str, req: ProfileUpdateRequest) -> dict[str, Any]:
    safety = SafetyGuardian()
    updates: dict[str, Any] = {}
    if req.name is not None:
        updates["name"] = req.name.strip()
    if req.city is not None:
        city_clean = req.city.strip()
        lat, lon = CITY_COORDS.get(city_clean.lower(), (17.4350, 78.3800))
        updates["city"] = city_clean
        updates["lat"] = lat
        updates["lon"] = lon
    if req.diet is not None:
        updates["diet"] = req.diet.value
    if req.allergens is not None:
        updates["allergens"] = safety.normalize_allergens(req.allergens)
    if req.budget is not None:
        updates["budget"] = float(req.budget)
    if req.preferred_language is not None:
        updates["preferred_language"] = req.preferred_language

    if updates:
        db_manager.collection("users").update_one({"user_id": user_id}, {"$set": updates})
    updated = db_manager.collection("users").find_one({"user_id": user_id})
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return sanitize_user(updated)


def logout_token(token: str) -> None:
    if token:
        db_manager.collection("tokens").delete_one({"token": token})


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
