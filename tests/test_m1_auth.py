"""M1 Authentication & Profile tests: signup, login, bcrypt hashing, profile CRUD, isolation, eval token & MCP."""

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


def test_m1_01_signup_and_duplicate_email_rejection():
    payload = {
        "name": "Aarav Sharma",
        "email": "Aarav@Example.com",
        "password": "StrongPassword123!",
        "city": "Hyderabad",
        "diet": "veg",
        "allergens": ["peanuts"],
        "budget": 600,
    }
    r1 = client.post("/api/auth/signup", json=payload)
    assert r1.status_code == 201
    d1 = r1.json()
    assert d1["token"].startswith("tg_")
    assert d1["user"]["email"] == "aarav@example.com"
    assert "password_hash" not in d1["user"]
    assert "password" not in d1["user"]

    # Stored password in DB must be bcrypt hash, never plaintext
    raw_user = db_manager.collection("users").find_one({"email": "aarav@example.com"})
    assert raw_user["password_hash"].startswith("$2b$")
    assert raw_user["password_hash"] != "StrongPassword123!"

    # Duplicate email (case-insensitive) -> 409
    r2 = client.post("/api/auth/signup", json=payload)
    assert r2.status_code == 409


def test_m1_02_login_success_and_generic_error_on_bad_credentials():
    client.post(
        "/api/auth/signup",
        json={
            "name": "Priya",
            "email": "priya@example.com",
            "password": "SecretPassword99",
            "city": "Bengaluru",
            "diet": "jain",
            "allergens": [],
            "budget": 500,
        },
    )

    ok = client.post("/api/auth/login", json={"email": "priya@example.com", "password": "SecretPassword99"})
    assert ok.status_code == 200
    assert ok.json()["token"].startswith("tg_")
    assert "password_hash" not in ok.json()["user"]

    bad_pw = client.post("/api/auth/login", json={"email": "priya@example.com", "password": "WrongPassword"})
    assert bad_pw.status_code == 401

    no_acct = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "WrongPassword"})
    assert no_acct.status_code == 401
    # Must never expose whether account exists
    assert bad_pw.json()["detail"] == no_acct.json()["detail"]


def test_m1_03_profile_get_update_and_unauthorized_rejection():
    # Unauthorized -> 401
    assert client.get("/api/auth/profile").status_code == 401
    assert client.put("/api/auth/profile", json={"budget": 999}).status_code == 401

    tok = client.post(
        "/api/auth/signup",
        json={
            "name": "Rohan",
            "email": "rohan@example.com",
            "password": "Password123",
            "city": "Hyderabad",
            "diet": "veg",
            "allergens": ["peanuts"],
            "budget": 400,
        },
    ).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    p1 = client.get("/api/auth/profile", headers=h)
    assert p1.status_code == 200
    orig_uid = p1.json()["user_id"]
    assert p1.json()["role"] == "customer"

    # Attempt to update diet, allergens, city, budget AND try to tamper user_id/role (ignored)
    p2 = client.put(
        "/api/auth/profile",
        headers=h,
        json={
            "city": "Bengaluru",
            "diet": "eggetarian",
            "allergens": ["dairy"],
            "budget": 850,
            "user_id": "usr_hacked",
            "role": "admin",
        },
    )
    assert p2.status_code == 200
    u2 = p2.json()
    assert u2["user_id"] == orig_uid
    assert u2["role"] == "customer"
    assert u2["city"] == "Bengaluru"
    assert u2["diet"] == "eggetarian"
    assert u2["allergens"] == ["dairy"]
    assert u2["budget"] == 850.0


def test_m1_04_user_isolation_and_all_8_mcp_tools_with_signup_token():
    tok_a = client.post(
        "/api/auth/signup",
        json={"name": "UserA", "email": "a@example.com", "password": "PasswordA1", "city": "Bengaluru", "diet": "nonveg", "budget": 2000},
    ).json()["token"]
    tok_b = client.post(
        "/api/auth/signup",
        json={"name": "UserB", "email": "b@example.com", "password": "PasswordB1", "city": "Bengaluru", "diet": "veg", "budget": 2000},
    ).json()["token"]
    ha = {"Authorization": f"Bearer {tok_a}"}
    hb = {"Authorization": f"Bearer {tok_b}"}

    # User A uses all 8 MCP tools: search_restaurants, get_menu, add_to_cart, view_cart, preview_order, place_order, track_order, cancel_order
    s_res = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_restaurants", "arguments": {"city": "Bengaluru"}}}).json()["result"]
    assert s_res["isError"] is False

    m_res = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_menu", "arguments": {"restaurant_id": "R001"}}}).json()["result"]
    assert m_res["isError"] is False

    a_res = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 1}}}).json()["result"]
    assert a_res["isError"] is False

    v_res = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "view_cart", "arguments": {}}}).json()["result"]
    assert v_res["structuredContent"]["item_count"] == 1

    # User B's cart must be completely isolated (empty)
    vb_res = client.post("/mcp", headers=hb, json={"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "view_cart", "arguments": {}}}).json()["result"]
    assert vb_res["structuredContent"]["item_count"] == 0

    prev = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}}).json()["result"]["structuredContent"]
    cid = prev["confirmation_id"]

    placed = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": cid, "user_approved": True}}}).json()["result"]["structuredContent"]
    oid = placed["order_id"]

    tr_a = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "track_order", "arguments": {"order_id": oid}}}).json()["result"]
    assert tr_a["isError"] is False

    # User B cannot track or cancel User A's order
    tr_b = client.post("/mcp", headers=hb, json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "track_order", "arguments": {"order_id": oid}}}).json()["result"]
    assert tr_b["isError"] is True

    ca_a = client.post("/mcp", headers=ha, json={"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "cancel_order", "arguments": {"order_id": oid}}}).json()["result"]
    assert ca_a["structuredContent"]["status"] == "CANCELLED"
