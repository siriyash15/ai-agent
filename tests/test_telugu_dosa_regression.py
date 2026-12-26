"""Regression tests for Telugu 'ఒక దోశ కావాలి', 'నాకు మసాలా దోశ కావాలి', and stale-card isolation."""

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


@pytest.fixture(autouse=True)
def reset_db():
    db_manager.reset_for_tests()
    yield


client = TestClient(app)


def _issue_token(diet="nonveg", allergens=None, city="Hyderabad", budget=2000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_telugu_01_oka_dosa_kavali_after_biryani_returns_only_dosa():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)

    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "I want chicken biryani."}).json()
    sid = r1["session_id"]
    assert all("biryani" in d["dish_name"].lower() for d in r1["recommended_dishes"])

    r2 = client.post("/api/chat", headers=_headers(tok), json={"message": "ఒక దోశ కావాలి", "session_id": sid}).json()
    assert r2["detected_language"] == "te"
    assert r2["response_language"] == "te"
    c = r2["normalized_constraints"]
    assert c["food_item"] == "dosa"
    assert c["quantity"] == 1
    assert len(r2["recommended_dishes"]) > 0
    assert all("dosa" in d["dish_name"].lower() for d in r2["recommended_dishes"])
    assert not any("biryani" in d["dish_name"].lower() for d in r2["recommended_dishes"])


def test_telugu_02_all_6_phrases_extract_correct_dish_and_language():
    cases = [
        ("ఒక దోశ కావాలి", "te", "dosa", "dosa"),
        ("నాకు దోష కావాలి", "te", "dosa", "dosa"),
        ("నాకు ద చ కావాలి", "te", "dosa", "dosa"),
        ("నాకు మసాలా దోశ కావాలి", "te", "masala dosa", "dosa"),
        ("నాకు చికెన్ బిర్యానీ కావాలి", "te", "chicken biryani", "biryani"),
        ("I want dosa.", "en", "dosa", "dosa"),
        ("I want chicken biryani.", "en", "chicken biryani", "biryani"),
        ("मुझे डोसा चाहिए", "hi", "dosa", "dosa"),
        ("मुझे दोषा चाहिए", "hi", "dosa", "dosa"),
    ]
    for msg, expected_lang, expected_food, dish_kw in cases:
        tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
        r = client.post("/api/chat", headers=_headers(tok), json={"message": msg}).json()
        assert r["detected_language"] == expected_lang
        assert r["response_language"] == expected_lang
        assert r["normalized_constraints"]["food_item"] == expected_food
        assert len(r["recommended_dishes"]) > 0
        assert all(dish_kw in d["dish_name"].lower() for d in r["recommended_dishes"])
