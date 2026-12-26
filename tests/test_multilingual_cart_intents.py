"""Regression tests for multilingual cart-action intents (English, Telugu, Hindi)."""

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


def _issue_token(diet="veg", allergens=None, city="Bengaluru", budget=2000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _seed_cart(headers: dict[str, str], qty: int = 2) -> None:
    # R001 / D0005 is Idli Sambar (veg)
    res = client.post(
        "/api/cart/add",
        headers=headers,
        json={"dish_id": "D0005", "quantity": qty, "restaurant_id": "R001"},
    )
    assert res.status_code == 200
    assert res.json()["item_count"] == qty


@pytest.mark.parametrize(
    "phrase,expected_lang,start_qty,expected_end_qty",
    [
        ("Remove one.", "en", 2, 1),
        ("ఒకటి తీసేయండి", "te", 2, 1),
        ("एक हटा दीजिए", "hi", 2, 1),
        ("రెండు తీసేయండి", "te", 3, 1),
        ("दो हटा दीजिए", "hi", 3, 1),
    ],
)
def test_cart_multilingual_remove_quantity(phrase: str, expected_lang: str, start_qty: int, expected_end_qty: int):
    tok = _issue_token()
    h = _headers(tok)
    _seed_cart(h, qty=start_qty)

    # First show cart
    v = client.post("/api/chat", headers=h, json={"message": "Show me my cart"}).json()
    sid = v["session_id"]
    assert v["cart"]["item_count"] == start_qty

    # Now remove quantity in target language
    r = client.post("/api/chat", headers=h, json={"message": phrase, "session_id": sid}).json()
    tools = [tc["tool"] for tc in r["tool_calls"]]
    assert r["detected_language"] == expected_lang
    assert "search_restaurants" not in tools
    assert "view_cart" in tools
    if expected_lang == "hi":
        assert "add_to_cart" not in tools
    else:
        assert "add_to_cart" in tools
    assert r["cart"]["item_count"] == expected_end_qty


def test_cart_telugu_view_and_clear():
    tok = _issue_token()
    h = _headers(tok)
    _seed_cart(h, qty=2)

    r_view = client.post("/api/chat", headers=h, json={"message": "కార్ట్ చూపించు"}).json()
    assert r_view["detected_language"] == "te"
    assert [tc["tool"] for tc in r_view["tool_calls"]] == ["view_cart"]
    assert r_view["cart"]["item_count"] == 2

    r_clear = client.post(
        "/api/chat",
        headers=h,
        json={"message": "కార్ట్ ఖాళీ చేయండి", "session_id": r_view["session_id"]},
    ).json()
    assert r_clear["detected_language"] == "te"
    assert r_clear["cart"]["item_count"] == 0
    assert "view_cart" in [tc["tool"] for tc in r_clear["tool_calls"]]


def test_cart_ambiguous_multi_item_remove_asks_clarification():
    tok = _issue_token()
    h = _headers(tok)
    # Add two different dishes from R001 (D0001 and D0005)
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 1, "restaurant_id": "R001"})
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0005", "quantity": 1, "restaurant_id": "R001"})

    r = client.post("/api/chat", headers=h, json={"message": "ఒకటి తీసేయండి"}).json()
    assert "which item" in r["reply"].lower()
    assert r["cart"]["item_count"] == 2


@pytest.mark.parametrize(
    "phrase",
    [
        "show me cart",
        "show me the cart",
        "show me my cart",
        "show cart",
        "view my cart",
        "what's in my cart?",
    ],
)
def test_cart_view_phrases_always_call_view_cart(phrase: str):
    tok = _issue_token()
    h = _headers(tok)
    r = client.post("/api/chat", headers=h, json={"message": phrase}).json()
    tools = [tc["tool"] for tc in r["tool_calls"]]
    assert tools == ["view_cart"]


def test_hindi_cart_intents_end_to_end():
    tok = _issue_token(budget=1000)
    h = _headers(tok)
    _seed_cart(h, qty=2)

    # 1. मेरा कार्ट दिखाओ -> view_cart
    r1 = client.post("/api/chat", headers=h, json={"message": "मेरा कार्ट दिखाओ"}).json()
    sid = r1["session_id"]
    assert r1["detected_language"] == "hi"
    assert [tc["tool"] for tc in r1["tool_calls"]] == ["view_cart"]
    assert r1["cart"]["item_count"] == 2

    # 2. मेरे कार्ट में क्या है? -> view_cart (not search_restaurants)
    r2 = client.post("/api/chat", headers=h, json={"message": "मेरे कार्ट में क्या है?", "session_id": sid}).json()
    assert r2["detected_language"] == "hi"
    assert [tc["tool"] for tc in r2["tool_calls"]] == ["view_cart"]
    assert r2["cart"]["item_count"] == 2

    # 3. एक हटा दीजिए -> removes 1, never calls add_to_cart, calls view_cart
    r3 = client.post("/api/chat", headers=h, json={"message": "एक हटा दीजिए", "session_id": sid}).json()
    t3 = [tc["tool"] for tc in r3["tool_calls"]]
    assert r3["detected_language"] == "hi"
    assert "add_to_cart" not in t3
    assert "search_restaurants" not in t3
    assert "view_cart" in t3
    assert r3["cart"]["item_count"] == 1

    # 4. एक और जोड़ दो -> add_to_cart (within 1000 budget)
    r4 = client.post("/api/chat", headers=h, json={"message": "एक और जोड़ दो", "session_id": sid}).json()
    t4 = [tc["tool"] for tc in r4["tool_calls"]]
    assert r4["detected_language"] == "hi"
    assert "add_to_cart" in t4
    assert r4["cart"]["item_count"] == 2

    # 4b. With ₹500 budget, एक और जोड़ दो is rejected by budget enforcement
    tok500 = _issue_token(budget=500)
    h500 = _headers(tok500)
    _seed_cart(h500, qty=1)
    r4_budget = client.post("/api/chat", headers=h500, json={"message": "एक और जोड़ दो"}).json()
    assert r4_budget["detected_language"] == "hi"
    assert "budget" in r4_budget["reply"].lower() or "500" in r4_budget["reply"]
    assert r4_budget["cart"]["item_count"] == 1

    # 5. कार्ट खाली कर दो -> clear_cart
    r5 = client.post("/api/chat", headers=h, json={"message": "कार्ट खाली कर दो", "session_id": sid}).json()
    assert r5["detected_language"] == "hi"
    assert r5["cart"]["item_count"] == 0

    # 6. मेरा कार्ट फिर दिखाओ -> view_cart (not search_restaurants)
    r6 = client.post("/api/chat", headers=h, json={"message": "मेरा कार्ट फिर दिखाओ", "session_id": sid}).json()
    assert r6["detected_language"] == "hi"
    assert [tc["tool"] for tc in r6["tool_calls"]] == ["view_cart"]
    assert r6["cart"]["item_count"] == 0


def test_hindi_ambiguous_multi_item_remove_asks_clarification():
    tok = _issue_token()
    h = _headers(tok)
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 1, "restaurant_id": "R001"})
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0005", "quantity": 1, "restaurant_id": "R001"})

    r = client.post("/api/chat", headers=h, json={"message": "एक हटा दीजिए"}).json()
    assert r["detected_language"] == "hi"
    assert "which item" in r["reply"].lower()
    assert r["cart"]["item_count"] == 2


@pytest.mark.parametrize("start_qty,expected_end_qty", [(1, 0), (2, 1), (3, 2)])
def test_hindi_remove_one_from_quantities_1_2_3(start_qty: int, expected_end_qty: int):
    tok = _issue_token(budget=2000)
    h = _headers(tok)
    _seed_cart(h, qty=start_qty)

    r = client.post("/api/chat", headers=h, json={"message": "एक हटा दीजिए"}).json()
    tools = [tc["tool"] for tc in r["tool_calls"]]
    assert r["detected_language"] == "hi"
    assert "add_to_cart" not in tools
    assert tools == ["view_cart", "remove_from_cart", "view_cart"]
    assert r["cart"]["item_count"] == expected_end_qty

    persisted = client.get("/api/cart", headers=h).json()
    assert persisted["item_count"] == expected_end_qty


@pytest.mark.parametrize(
    "phrase,expected_lang,expected_spice,check_high",
    [
        ("तीखा खाना दिखाइए", "hi", "high", True),
        ("मुझे बहुत तीखा खाना चाहिए", "hi", "high", True),
        ("Show me spicy veg food", "en", "high", True),
        ("I want mildly spicy food", "en", "mild", False),
    ],
)
def test_spicy_food_preference_uses_verified_metadata(phrase: str, expected_lang: str, expected_spice: str, check_high: bool):
    from backend.app.commerce import _spice_matches

    assert _spice_matches(None, expected_spice) is False

    tok = _issue_token(diet="veg", allergens=["peanuts"], city="Bengaluru", budget=500)
    h = _headers(tok)
    r = client.post("/api/chat", headers=h, json={"message": phrase}).json()
    assert r["detected_language"] == expected_lang
    tools = [tc["tool"] for tc in r["tool_calls"]]
    assert "search_restaurants" in tools
    search_args = next(tc["arguments"] for tc in r["tool_calls"] if tc["tool"] == "search_restaurants")
    assert search_args.get("spice_level") == expected_spice

    dishes = r["recommended_dishes"]
    assert len(dishes) > 0
    for d in dishes:
        assert d["diet"] == "veg"
        assert "peanuts" not in [a.lower() for a in d.get("allergens", [])]
        if check_high:
            assert int(d["spice_level"]) >= 4
        else:
            assert int(d["spice_level"]) <= 2
