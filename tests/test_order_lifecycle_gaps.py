"""Automated tests for conversational order lifecycle, high-value confirmation, cancellation states, and order accounting."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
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


def _issue_token(diet="veg", allergens=None, city="Bengaluru", budget=5000):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _place_order_via_mcp(h: dict[str, str], dish_id: str = "D0001", qty: int = 1) -> tuple[str, str]:
    add_res = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add_to_cart", "arguments": {"dish_id": dish_id, "quantity": qty}}},
    ).json()["result"]
    assert add_res["isError"] is False

    prev = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}},
    ).json()["result"]["structuredContent"]
    cid = prev["confirmation_id"]
    hv = bool(prev.get("requires_high_value_confirmation"))

    placed = client.post(
        "/mcp",
        headers=h,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "place_order", "arguments": {"confirmation_id": cid, "user_approved": True, "high_value_confirmed": hv}},
        },
    ).json()["result"]["structuredContent"]
    return placed["order_id"], cid


def test_01_conversational_get_menu():
    tok = _issue_token()
    h = _headers(tok)

    r = client.post("/api/chat", headers=h, json={"message": "Show menu of R001"}).json()
    tools = [tc["tool"] for tc in r["tool_calls"]]
    assert "get_menu" in tools
    assert len(r["recommended_dishes"]) > 0
    assert all(d["restaurant_id"] == "R001" for d in r["recommended_dishes"])


def test_02_track_order_by_id_and_previous_session():
    tok = _issue_token()
    h = _headers(tok)
    oid1, _ = _place_order_via_mcp(h)

    # Fresh chat session (no sess["last_order_id"]), single order -> auto-tracks
    r1 = client.post("/api/chat", headers=h, json={"message": "Track my order"}).json()
    assert [tc["tool"] for tc in r1["tool_calls"]] == ["track_order"]
    assert oid1 in r1["reply"]

    # Place a second order, then track explicitly by ID in a fresh session
    oid2, _ = _place_order_via_mcp(h)
    r_multi = client.post("/api/chat", headers=h, json={"message": "Track my order"}).json()
    assert "which order id" in r_multi["reply"].lower()
    assert oid1 in r_multi["reply"] and oid2 in r_multi["reply"]

    r_by_id = client.post("/api/chat", headers=h, json={"message": f"Track order {oid1}"}).json()
    assert [tc["tool"] for tc in r_by_id["tool_calls"]] == ["track_order"]
    assert oid1 in r_by_id["reply"]


def test_03_cancel_order_by_id_and_cross_user_isolation():
    tok_a = _issue_token()
    tok_b = _issue_token()
    ha = _headers(tok_a)
    hb = _headers(tok_b)
    oid_a, _ = _place_order_via_mcp(ha)

    # User B cannot cancel User A's order via chat or MCP
    rb = client.post("/api/chat", headers=hb, json={"message": f"Cancel order {oid_a}"}).json()
    assert rb["tool_calls"][0]["result"]["code"] == "FORBIDDEN"

    # User A cancels by explicit ID in a fresh session
    ra = client.post("/api/chat", headers=ha, json={"message": f"Cancel order {oid_a}"}).json()
    assert [tc["tool"] for tc in ra["tool_calls"]] == ["cancel_order"]
    assert ra["tool_calls"][0]["result"]["status"] == "CANCELLED"


def test_04_high_value_order_conversational_confirmation_flow():
    tok = _issue_token(budget=5000)
    h = _headers(tok)
    # 7 x D0001 (₹343 each) = ₹2401 + fees > ₹2000
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 7, "restaurant_id": "R001"})

    # 1. Request place order without preview -> previews & asks for approval, does NOT place
    r1 = client.post("/api/chat", headers=h, json={"message": "Place my order"}).json()
    sid = r1["session_id"]
    assert [tc["tool"] for tc in r1["tool_calls"]] == ["preview_order"]
    assert r1["requires_high_value_confirmation"] is True
    assert len(client.get("/api/orders", headers=h).json()["orders"]) == 0

    # 2. First "yes" -> backend rejects HIGH_VALUE_CONFIRMATION_REQUIRED, asks for additional explicit confirmation
    r2 = client.post("/api/chat", headers=h, json={"message": "yes", "session_id": sid}).json()
    assert r2["requires_high_value_confirmation"] is True
    assert len(client.get("/api/orders", headers=h).json()["orders"]) == 0

    # 3. Second explicit "yes" -> places the high-value order
    r3 = client.post("/api/chat", headers=h, json={"message": "yes", "session_id": sid}).json()
    assert "place_order" in [tc["tool"] for tc in r3["tool_calls"]]
    orders = client.get("/api/orders", headers=h).json()["orders"]
    assert len(orders) == 1
    assert orders[0]["status"] == "PLACED"


def test_05_expired_reused_and_cart_modified_confirmations_rejected():
    tok = _issue_token()
    h = _headers(tok)
    oid, used_cid = _place_order_via_mcp(h)

    # Reused confirmation ID
    reuse = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": used_cid, "user_approved": True}}},
    ).json()["result"]
    assert reuse["isError"] is True
    assert reuse["structuredContent"]["code"] == "USED_CONFIRMATION"

    # Expired confirmation ID
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 1, "restaurant_id": "R001"})
    prev = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}}).json()["result"]["structuredContent"]
    exp_cid = prev["confirmation_id"]
    past = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    db_manager.collection("confirmations").update_one({"confirmation_id": exp_cid}, {"$set": {"expires_at": past}})

    exp_res = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": exp_cid, "user_approved": True}}},
    ).json()["result"]
    assert exp_res["isError"] is True
    assert exp_res["structuredContent"]["code"] == "EXPIRED_CONFIRMATION"

    # Cart modification after preview
    prev2 = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}}).json()["result"]["structuredContent"]
    cid2 = prev2["confirmation_id"]
    client.post("/api/cart/add", headers=h, json={"dish_id": "D0005", "quantity": 1, "restaurant_id": "R001"})
    mod_res = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": cid2, "user_approved": True}}},
    ).json()["result"]
    assert mod_res["isError"] is True


def test_06_reject_cancellation_in_preparing_and_out_for_delivery():
    tok = _issue_token()
    h = _headers(tok)
    oid, _ = _place_order_via_mcp(h)

    # PLACED -> ACCEPTED -> PREPARING
    client.post(f"/api/orders/{oid}/advance", headers=h)
    adv_prep = client.post(f"/api/orders/{oid}/advance", headers=h).json()
    assert adv_prep["status"] == "PREPARING"

    cancel_prep = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "cancel_order", "arguments": {"order_id": oid}}},
    ).json()["result"]
    assert cancel_prep["isError"] is True
    assert cancel_prep["structuredContent"]["code"] == "INVALID_STATE"

    # PREPARING -> OUT_FOR_DELIVERY
    adv_ofd = client.post(f"/api/orders/{oid}/advance", headers=h).json()
    assert adv_ofd["status"] == "OUT_FOR_DELIVERY"

    cancel_ofd = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "cancel_order", "arguments": {"order_id": oid}}},
    ).json()["result"]
    assert cancel_ofd["isError"] is True
    assert cancel_ofd["structuredContent"]["code"] == "INVALID_STATE"


def test_07_packaging_fee_persisted_and_total_reconciles():
    tok = _issue_token()
    h = _headers(tok)
    oid, _ = _place_order_via_mcp(h, dish_id="D0001", qty=2)

    order = client.post(
        "/mcp",
        headers=h,
        json={"jsonrpc": "2.0", "id": 30, "method": "tools/call", "params": {"name": "track_order", "arguments": {"order_id": oid}}},
    ).json()["result"]["structuredContent"]

    assert "packaging_fee" in order
    assert order["packaging_fee"] == 15.0
    expected_total = round(order["subtotal"] + order["delivery_fee"] + order["packaging_fee"] + order["taxes"], 2)
    assert order["total"] == expected_total
