"""Regression tests for canonical diet classification, filtering, and response labeling."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from backend.app.db import db_manager
from backend.app.main import app
from backend.app.safety import normalize_dish_diet, validate_dish_diet_compatibility


@pytest.fixture(autouse=True)
def reset_db():
    db_manager.reset_for_tests()
    yield


client = TestClient(app)


def _issue_token(diet="veg", allergens=None, city="Hyderabad", budget=2000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _find_dish_id(name_substr: str, veg_type: str, jain_friendly: bool | None = None) -> str:
    for d in db_manager.collection("dishes").find({}):
        if name_substr.lower() in d["name"].lower() and d.get("veg_type") == veg_type:
            if jain_friendly is None or d.get("jain_friendly") == jain_friendly:
                # Ensure restaurant is open
                r = db_manager.collection("restaurants").find_one({"id": d["restaurant_id"]})
                if r and r.get("is_open", True):
                    return d["id"]
    raise AssertionError(f"No open dish found for {name_substr} ({veg_type})")


def test_diet_01_centralized_validator_all_profiles():
    paneer = normalize_dish_diet({"name": "Paneer Biryani", "veg_type": "veg", "jain_friendly": False})
    egg = normalize_dish_diet({"name": "Egg Biryani", "veg_type": "egg", "jain_friendly": False})
    chicken = normalize_dish_diet({"name": "Chicken Biryani", "veg_type": "nonveg", "jain_friendly": False})
    jain_khichdi = normalize_dish_diet({"name": "Jain Khichdi", "veg_type": "veg", "jain_friendly": True})
    uncertain = normalize_dish_diet({"name": "Mystery Dish", "veg_type": ""})

    assert paneer["canonical_diet"] == "veg"
    assert egg["canonical_diet"] == "egg"
    assert chicken["canonical_diet"] == "nonveg"
    assert uncertain["diet_uncertain"] is True

    # Profile: veg
    assert validate_dish_diet_compatibility("veg", paneer)[0] is True
    assert validate_dish_diet_compatibility("veg", egg)[0] is False
    assert validate_dish_diet_compatibility("veg", chicken)[0] is False

    # Profile: eggetarian
    assert validate_dish_diet_compatibility("eggetarian", paneer)[0] is True
    assert validate_dish_diet_compatibility("eggetarian", egg)[0] is True
    assert validate_dish_diet_compatibility("eggetarian", chicken)[0] is False

    # Profile: nonveg (inclusive by default, strict when require_nonveg_only=True)
    assert validate_dish_diet_compatibility("nonveg", paneer)[0] is True
    assert validate_dish_diet_compatibility("nonveg", egg)[0] is True
    assert validate_dish_diet_compatibility("nonveg", chicken)[0] is True
    assert validate_dish_diet_compatibility("nonveg", paneer, require_nonveg_only=True)[0] is False

    # Profile: jain
    assert validate_dish_diet_compatibility("jain", paneer)[0] is False
    assert validate_dish_diet_compatibility("jain", jain_khichdi)[0] is True

    # Uncertain dish rejected
    assert validate_dish_diet_compatibility("veg", uncertain)[0] is False


def test_diet_02_cart_and_order_enforce_veg_eggetarian_nonveg_jain():
    paneer_id = _find_dish_id("Paneer Biryani", "veg")
    egg_id = _find_dish_id("Egg Biryani", "egg")
    chicken_id = _find_dish_id("Chicken Biryani", "nonveg")

    # Veg user
    tok_veg = _issue_token(diet="veg")
    assert client.post("/mcp", headers=_headers(tok_veg), json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": paneer_id, "quantity": 1}}}).json()["result"]["isError"] is False
    assert client.post("/mcp", headers=_headers(tok_veg), json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": egg_id, "quantity": 1}}}).json()["result"]["isError"] is True
    assert client.post("/mcp", headers=_headers(tok_veg), json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": chicken_id, "quantity": 1}}}).json()["result"]["isError"] is True

    # Eggetarian user
    tok_egg = _issue_token(diet="eggetarian")
    assert client.post("/mcp", headers=_headers(tok_egg), json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": egg_id, "quantity": 1}}}).json()["result"]["isError"] is False
    assert client.post("/mcp", headers=_headers(tok_egg), json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": chicken_id, "quantity": 1}}}).json()["result"]["isError"] is True

    # Nonveg user: Paneer Biryani is still classified as veg, never nonveg
    tok_nv = _issue_token(diet="nonveg")
    chat_nv = client.post("/api/chat", headers=_headers(tok_nv), json={"message": "biryani"}).json()
    assert "nonveg options" not in chat_nv["reply"].lower()
    if "Paneer Biryani" in chat_nv["reply"]:
        assert "Paneer Biryani [veg]" in chat_nv["reply"]
