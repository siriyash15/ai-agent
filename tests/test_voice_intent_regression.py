"""Regression tests for English/multilingual voice recognition, food intent extraction, and search relevance."""

from __future__ import annotations

import io
import os
import sys
import wave
from pathlib import Path

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.db import db_manager
from backend.app.main import app, stt_service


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


def test_reg_voice_01_mutton_biryani_never_returns_prawn_curry():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "I want a mutton biryani."})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "en"
    assert c["food_item"] == "mutton biryani"
    assert c["food_category"] == "biryani"
    assert c["protein"] == "mutton"
    assert c["diet"] == "nonveg"
    assert len(data["recommended_dishes"]) > 0
    for d in data["recommended_dishes"]:
        assert "mutton" in d["dish_name"].lower()
        assert "prawn" not in d["dish_name"].lower()


def test_reg_voice_02_chicken_noodles_unavailable_never_substitutes():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "I want chicken noodles."})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "en"
    assert c["food_item"] == "chicken noodles"
    assert c["food_category"] == "noodles"
    assert c["protein"] == "chicken"
    assert data["recommended_dishes"] == []
    assert "unavailable" in data["reply"].lower()


def test_reg_voice_03_spicy_paneer_pizza_unavailable_never_substitutes():
    tok = _issue_token(diet="veg", city="Hyderabad", budget=2000)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "Find me spicy paneer pizza."})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "en"
    assert c["food_item"] == "paneer pizza"
    assert c["food_category"] == "pizza"
    assert c["protein"] == "paneer"
    assert c["spice_level"] == "high"
    assert data["recommended_dishes"] == []
    assert "unavailable" in data["reply"].lower()


def test_reg_voice_04_egg_fried_rice_under_200():
    tok = _issue_token(diet="eggetarian", city="Hyderabad", budget=500)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "I need egg fried rice under 200 rupees."})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "en"
    assert c["food_item"] == "egg fried rice"
    assert c["food_category"] == "fried rice"
    assert c["protein"] == "egg"
    assert c["diet"] == "eggetarian"
    assert c["budget"] == 200
    for d in data["recommended_dishes"]:
        assert "egg" in d["dish_name"].lower() and "fried rice" in d["dish_name"].lower()
        assert d["price"] <= 200


def test_reg_voice_05_hindi_mutton_biryani_preserves_hindi():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "मुझे मटन बिरयानी चाहिए।"})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "hi"
    assert c["food_item"] == "mutton biryani"
    assert c["protein"] == "mutton"
    assert len(data["recommended_dishes"]) > 0
    for d in data["recommended_dishes"]:
        assert "mutton" in d["dish_name"].lower()


def test_reg_voice_06_telugu_chicken_biryani_preserves_telugu():
    tok = _issue_token(diet="nonveg", city="Hyderabad", budget=2000)
    resp = client.post("/api/chat", headers=_headers(tok), json={"message": "నాకు చికెన్ బిర్యానీ కావాలి."})
    assert resp.status_code == 200
    data = resp.json()
    c = data["normalized_constraints"]
    assert data["response_language"] == "te"
    assert c["food_item"] == "chicken biryani"
    assert c["protein"] == "chicken"
    assert len(data["recommended_dishes"]) > 0
    for d in data["recommended_dishes"]:
        assert "chicken" in d["dish_name"].lower()


def test_reg_voice_07_low_confidence_transcription_flags_for_correction():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        pcm = (0.2 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.3, 4800)) * 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())

    tok = _issue_token()
    orig_fn = stt_service._run_english_asr
    orig_mode = stt_service.settings.indic_conformer_mode
    try:
        stt_service.settings.indic_conformer_mode = "local"
        stt_service._run_english_asr = lambda _samples: ("uhh maybe", 0.41)
        resp = client.post(
            "/api/voice/transcribe",
            headers=_headers(tok),
            data={"language": "en"},
            files={"audio": ("unclear.wav", buf.getvalue(), "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["low_confidence"] is True
        assert data["raw_asr_transcript"] == "uhh maybe"
        assert data["detected_language"] == "en"
        assert "review" in data["code_mixed_warning"].lower()
    finally:
        stt_service._run_english_asr = orig_fn
        stt_service.settings.indic_conformer_mode = orig_mode
