"""Regression tests for language routing (EN/TE/HI), cart intents (remove 1, clear, set qty), and Chicken Biryani ranking."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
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


def test_task_01_english_real_voice_chicken_biryani_and_ranking():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "cb.wav")
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{wav_path}'); "
            "$s.Speak('I want chicken biryani.'); $s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        with open(wav_path, "rb") as f:
            stt = client.post(
                "/api/voice/transcribe",
                headers=_headers(tok),
                data={"language": "auto"},
                files={"audio": ("cb.wav", f.read(), "audio/wav")},
            ).json()

    assert stt["detected_language"] == "en"
    assert "chicken biryani" in stt["transcript"].lower()

    chat = client.post(
        "/api/chat",
        headers=_headers(tok),
        json={"message": stt["transcript"], "language": "en"},
    ).json()
    assert chat["response_language"] == "en"
    assert len(chat["recommended_dishes"]) > 0
    for d in chat["recommended_dishes"]:
        assert "chicken" in d["dish_name"].lower() and "biryani" in d["dish_name"].lower()
        assert "chettinad" not in d["dish_name"].lower()


def test_task_02_telugu_and_hindi_text_search_chicken_biryani():
    for lang, msg in [
        ("hi", "मुझे चिकन बिरयानी चाहिए"),
        ("te", "నాకు చికెన్ బిర్యానీ కావాలి"),
    ]:
        tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
        chat = client.post("/api/chat", headers=_headers(tok), json={"message": msg}).json()
        assert chat["response_language"] == lang
        assert len(chat["recommended_dishes"]) > 0
        for d in chat["recommended_dishes"]:
            assert "chicken" in d["dish_name"].lower() and "biryani" in d["dish_name"].lower()


def test_task_03_cart_intents_add_2_remove_1_increase_3_remove_dish_clear():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=5000)

    # 1. Add two chicken biryanis
    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "Add two chicken biryanis."}).json()
    sid = r1["session_id"]
    assert any(tc["tool"] == "add_to_cart" for tc in r1["tool_calls"])
    assert r1["cart"]["item_count"] == 2

    # 2. Remove 1 from cart -> MUST NOT trigger search_restaurants!
    r2 = client.post("/api/chat", headers=_headers(tok), json={"message": "Remove 1 from cart.", "session_id": sid}).json()
    tools2 = [tc["tool"] for tc in r2["tool_calls"]]
    assert "search_restaurants" not in tools2
    assert "add_to_cart" in tools2 and "view_cart" in tools2
    assert r2["cart"]["item_count"] == 1

    # 3. Increase quantity to three
    r3 = client.post("/api/chat", headers=_headers(tok), json={"message": "Increase quantity to three.", "session_id": sid}).json()
    assert r3["cart"]["item_count"] == 3

    # 4. Show my cart
    r4 = client.post("/api/chat", headers=_headers(tok), json={"message": "Show my cart.", "session_id": sid}).json()
    assert r4["cart"]["item_count"] == 3

    # 5. Clear my cart
    r5 = client.post("/api/chat", headers=_headers(tok), json={"message": "Clear my cart.", "session_id": sid}).json()
    assert r5["cart"]["item_count"] == 0


def test_task_04_search_different_dish_after_previous_search():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    r1 = client.post("/api/chat", headers=_headers(tok), json={"message": "I want chicken biryani."}).json()
    sid = r1["session_id"]
    assert all("biryani" in d["dish_name"].lower() for d in r1["recommended_dishes"])

    r2 = client.post("/api/chat", headers=_headers(tok), json={"message": "I want masala dosa.", "session_id": sid}).json()
    assert all("dosa" in d["dish_name"].lower() for d in r2["recommended_dishes"])
    assert not any("biryani" in d["dish_name"].lower() for d in r2["recommended_dishes"])
