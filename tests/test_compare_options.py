"""Tests for comparing similar menu options within a restaurant using actual DB IDs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from backend.app.commerce import CommerceService
from backend.app.db import db_manager
from backend.app.main import app


@pytest.fixture(autouse=True)
def reset_db():
    db_manager.reset_for_tests()
    yield


client = TestClient(app)


def _issue_token(diet="nonveg", allergens=None, city="Bengaluru", budget=2000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_compare_01_r001_menu_options_and_not_specified_fields():
    tok = _issue_token(diet="veg", allergens=[], city="Bengaluru", budget=1000)
    # R001 has D0003 (Rava Upma ₹343) and D0004 (Rava Upma ₹286)
    resp = client.get("/api/menu/R001/compare", headers=_headers(tok), params={"dish_name": "Rava Upma"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["restaurant_id"] == "R001"
    assert len(data["comparison_groups"]) >= 1
    grp = data["comparison_groups"][0]
    assert grp["restaurant_id"] == "R001"
    assert "not specified" in grp["explanation"].lower()

    ids = {o["dish_id"] for o in grp["options"]}
    assert "D0003" in ids and "D0004" in ids
    for opt in grp["options"]:
        assert opt["portion_size"] == "Not specified"
        assert opt["ingredients"] == "Not specified"
        assert opt["included_sides"] == "Not specified"
        assert opt["record_type"] in ("Genuine variant", "Duplicate dataset record")


def test_compare_02_duplicate_vs_genuine_variant_and_add_exact_id_to_cart():
    commerce = CommerceService()
    sample = [
        {
            "dish_id": "D_A",
            "dish_name": "Prawn Curry",
            "restaurant_id": "R_TEST",
            "restaurant_name": "Coastal Spice",
            "price": 395,
            "prep_minutes": 15,
            "rating": 4.2,
            "spice_level": 3,
            "allergens": ["shellfish"],
        },
        {
            "dish_id": "D_B",
            "dish_name": "Prawn Curry",
            "restaurant_id": "R_TEST",
            "restaurant_name": "Coastal Spice",
            "price": 395,
            "prep_minutes": 15,
            "rating": 4.2,
            "spice_level": 3,
            "allergens": ["shellfish"],
        },
        {
            "dish_id": "D_C",
            "dish_name": "Prawn Curry (Special)",
            "restaurant_id": "R_TEST",
            "restaurant_name": "Coastal Spice",
            "price": 395,
            "prep_minutes": 15,
            "rating": 4.5,
            "spice_level": 4,
            "allergens": ["shellfish"],
        },
    ]
    groups = commerce.build_comparison_groups(sample)
    assert len(groups) == 1
    opts = groups[0]["options"]
    assert opts[0]["record_type"] == "Genuine variant"
    assert opts[1]["record_type"] == "Duplicate dataset record"
    assert opts[2]["record_type"] == "Genuine variant"
    assert opts[2]["variant"] == "Special"

    # Verify selecting an exact dish_id from compare adds that exact dish_id to cart
    tok = _issue_token(diet="veg", allergens=[], city="Bengaluru", budget=1000)
    add_resp = client.post(
        "/api/cart/add",
        headers=_headers(tok),
        json={"dish_id": "D0004", "quantity": 1, "restaurant_id": "R001"},
    )
    assert add_resp.status_code == 200
    cart = add_resp.json()
    assert cart["items"][0]["dish_id"] == "D0004"
    assert cart["items"][0]["restaurant_id"] == "R001"
