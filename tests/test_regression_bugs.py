"""Regression tests covering Bugs 1-8: add_to_cart, multi-turn yes, gluten false positive, deduplication, and multilingual cart ops."""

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


def _issue_token(diet="veg", allergens=None, city="Hyderabad", budget=1000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_reg_01_want_noodles_does_not_invent_gluten_allergen():
    tok = _issue_token(diet="veg", allergens=[], city="Hyderabad", budget=500)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "want noodles"})
    assert resp.status_code == 200
    data = resp.json()
    assert "excluded_allergens" not in data["normalized_constraints"] or data["normalized_constraints"]["excluded_allergens"] == []
    assert data["normalized_constraints"]["food_item"] == "noodles"


def test_reg_02_want_biryani_then_add_paneer_biryani_and_make_it_two_and_remove():
    tok = _issue_token(diet="veg", allergens=[], city="Hyderabad", budget=1000)

    # 1. Search biryani
    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "want biryani"})
    assert r1.status_code == 200
    sid = r1.json()["session_id"]
    assert "Paneer Biryani" in r1.json()["reply"]

    # 2. Add paneer biryani (with common typo "panner")
    r2 = client.post(
        "/api/chat",
        headers=_headers(tok),
        json={"message": "add panner biryani to cart", "session_id": sid},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert any(tc["tool"] == "add_to_cart" for tc in d2["tool_calls"])
    assert d2["cart"]["item_count"] == 1
    assert "Paneer Biryani" in d2["cart"]["items"][0]["dish_name"]

    # 3. Verify GET /api/cart matches
    c_resp = client.get("/api/cart", headers=_headers(tok))
    assert c_resp.status_code == 200
    assert c_resp.json()["item_count"] == 1

    # 4. Make it two
    r3 = client.post("/api/chat", headers=_headers(tok), json={"message": "make it two", "session_id": sid})
    assert r3.status_code == 200
    assert r3.json()["cart"]["item_count"] == 2

    # 5. Remove that
    r4 = client.post("/api/chat", headers=_headers(tok), json={"message": "remove that", "session_id": sid})
    assert r4.status_code == 200
    assert r4.json()["cart"]["item_count"] == 0


def test_reg_03_followup_yes_adds_to_cart_and_never_auto_places_order():
    tok = _issue_token(diet="veg", allergens=[], city="Hyderabad", budget=1000)

    # Isolated "yes" with no prior search -> must NOT place order or add anything
    r0 = client.post("/api/chat", headers=_headers(tok), json={"message": "yes"})
    assert r0.status_code == 200
    assert not any(tc["tool"] == "place_order" for tc in r0.json()["tool_calls"])
    assert r0.json()["cart"]["item_count"] == 0

    # Search biryani, then "yes add to cart"
    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "want biryani"})
    sid = r1.json()["session_id"]
    r2 = client.post("/api/chat", headers=_headers(tok), json={"message": "yes add to cart", "session_id": sid})
    assert r2.status_code == 200
    assert any(tc["tool"] == "add_to_cart" for tc in r2.json()["tool_calls"])
    assert not any(tc["tool"] == "place_order" for tc in r2.json()["tool_calls"])
    assert r2.json()["cart"]["item_count"] == 1


def test_reg_04_multilingual_add_paneer_biryani_across_languages():
    phrases = [
        ("en", "Add paneer biryani to cart."),
        ("te", "పనీర్ బిర్యానీ కార్ట్‌లో యాడ్ చేయి."),
        ("hi-en", "Paneer biryani cart mein add karo."),
        ("hi", "पनीर बिरयानी कार्ट में जोड़ दो।"),
    ]
    for expected_lang, phrase in phrases:
        tok = _issue_token(diet="veg", allergens=[], city="Hyderabad", budget=1000)
        r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "want biryani"})
        sid = r1.json()["session_id"]

        r2 = client.post("/api/chat", headers=_headers(tok), json={"message": phrase, "session_id": sid})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["response_language"] == expected_lang
        assert any(tc["tool"] == "add_to_cart" for tc in d2["tool_calls"]), f"Failed for {phrase}"
        assert d2["cart"]["item_count"] == 1
        assert "Paneer Biryani" in d2["cart"]["items"][0]["dish_name"]


def test_reg_05_biryani_then_dosa_never_leaks_stale_results():
    tok = _issue_token(diet="nonveg", allergens=[], city="Hyderabad", budget=2000)

    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "I want mutton biryani."})
    assert r1.status_code == 200
    d1 = r1.json()
    sid = d1["session_id"]
    assert d1["request_id"].startswith("req_")
    assert all("mutton" in d["dish_name"].lower() for d in d1["recommended_dishes"])

    # Next turn: Masala Dosa -> must have a new request_id and zero biryani results
    r2 = client.post("/api/chat", headers=_headers(tok), json={"message": "I want masala dosa.", "session_id": sid})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["request_id"] != d1["request_id"]
    assert len(d2["recommended_dishes"]) > 0
    assert all("dosa" in d["dish_name"].lower() for d in d2["recommended_dishes"])
    assert not any("biryani" in d["dish_name"].lower() for d in d2["recommended_dishes"])

    # Next turn: Generic spicy veg under 300 -> must NOT leak dosa or biryani query
    r3 = client.post(
        "/api/chat",
        headers=_headers(tok),
        json={"message": "Find spicy vegetarian food under ₹300.", "session_id": sid},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    search_args = d3["tool_calls"][0]["arguments"]
    assert "query" not in search_args
