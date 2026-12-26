"""Comprehensive tests for the Twiggy Genie voice pipeline (WAV decoding, IndicConformer, errors, and E2E ordering)."""

from __future__ import annotations

import io
import os
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.db import db_manager
from backend.app.main import app, stt_service
from backend.app.stt_indicconformer import AudioDecodeError, decode_audio_to_16k_mono


@pytest.fixture(autouse=True)
def reset_db():
    db_manager.reset_for_tests()
    yield


client = TestClient(app)


def _make_wav_bytes(
    duration_sec: float = 0.5,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.3,
    noise_level: float = 0.0,
) -> bytes:
    n_frames = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_frames, endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * 440.0 * t)
    if noise_level > 0:
        rng = np.random.default_rng(42)
        signal = signal + noise_level * rng.normal(0, 1, size=n_frames)
    signal = np.clip(signal, -1.0, 1.0)
    if channels > 1:
        signal = np.repeat(signal[:, None], channels, axis=1)
    pcm = (signal * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _issue_token(diet="veg", allergens=None, city="Hyderabad", budget=500):
    resp = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_voice_01_decode_48khz_stereo_to_16khz_mono():
    wav_48k = _make_wav_bytes(duration_sec=0.5, sample_rate=48000, channels=2, amplitude=0.4)
    samples, meta = decode_audio_to_16k_mono(wav_48k)
    assert meta["sample_rate"] == 16000
    assert meta["channels"] == 1
    assert meta["original_sample_rate"] == 48000
    assert meta["original_channels"] == 2
    assert len(samples) == 8000
    assert samples.dtype == np.float32
    assert meta["rms_energy"] > 0.1


def test_voice_02_empty_and_silent_and_long_audio_and_unsupported_lang():
    tok = _issue_token()

    # Unauthenticated -> 401
    unauth = client.post("/api/voice/transcribe", data={"language": "en"})
    assert unauth.status_code == 401

    # Empty audio -> 400
    empty_resp = client.post(
        "/api/voice/transcribe",
        headers=_headers(tok),
        data={"language": "en"},
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )
    assert empty_resp.status_code == 400

    # Unsupported language -> 400
    wav = _make_wav_bytes(duration_sec=0.2)
    bad_lang = client.post(
        "/api/voice/transcribe",
        headers=_headers(tok),
        data={"language": "fr"},
        files={"audio": ("test.wav", wav, "audio/wav")},
    )
    assert bad_lang.status_code == 400

    # Silent audio -> graceful silent warning
    silent_wav = _make_wav_bytes(duration_sec=0.3, amplitude=0.0)
    silent_resp = client.post(
        "/api/voice/transcribe",
        headers=_headers(tok),
        data={"language": "hi"},
        files={"audio": ("silent.wav", silent_wav, "audio/wav")},
    )
    assert silent_resp.status_code == 200
    assert silent_resp.json()["transcript"] == ""
    assert "silent" in silent_resp.json()["code_mixed_warning"].lower()

    # Long audio (>120s) -> 400
    with pytest.raises(AudioDecodeError):
        decode_audio_to_16k_mono(_make_wav_bytes(duration_sec=125.0, sample_rate=8000))


def test_voice_03_noisy_audio_and_inference_failure_does_not_pretend():
    tok = _issue_token()
    noisy_wav = _make_wav_bytes(duration_sec=0.4, amplitude=0.2, noise_level=0.15)

    orig_mode = stt_service.settings.indic_conformer_mode
    orig_key = stt_service.settings.gemini_api_key
    try:
        stt_service.settings.indic_conformer_mode = "local_transformers"
        stt_service.settings.gemini_api_key = ""
        stt_service._local_model = MagicMock(side_effect=RuntimeError("Model weights missing"))

        resp = client.post(
            "/api/voice/transcribe",
            headers=_headers(tok),
            data={"language": "te"},
            files={"audio": ("noisy.wav", noisy_wav, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_fallback"] is True
        assert "unavailable" in data["model_used"].lower()
    finally:
        stt_service.settings.indic_conformer_mode = orig_mode
        stt_service.settings.gemini_api_key = orig_key
        stt_service._local_model = None


def test_voice_04_indicconformer_tensor_and_multilingual_e2e_ordering():
    tok = _issue_token(diet="veg", allergens=["peanuts"], city="Hyderabad", budget=500)
    wav = _make_wav_bytes(duration_sec=0.5, sample_rate=16000, channels=1, amplitude=0.35)

    test_cases = [
        ("en", "en", "I want something spicy veg under 300 without peanuts."),
        ("te", "te", "నాకు ₹300 లోపు స్పైసీ వెజ్ ఫుడ్ కావాలి, వేరుశెనగ వద్దు."),
        ("hi", "hi", "मुझे 300 रुपये के अंदर तीखा शाकाहारी खाना चाहिए, मूंगफली के बिना।"),
        ("te-en", "te", "Naaku spicy biryani kavali under 300, but peanuts undakudadhu."),
    ]

    orig_mode = stt_service.settings.indic_conformer_mode
    orig_en_fn = stt_service._run_english_asr
    try:
        stt_service.settings.indic_conformer_mode = "local_transformers"
        for req_lang, expected_base_lang, expected_text in test_cases:
            captured = {}

            def fake_model(wav_tensor, lang, decoding):
                captured["shape"] = tuple(wav_tensor.shape)
                captured["lang"] = lang
                captured["decoding"] = decoding
                return expected_text

            stt_service._local_model = fake_model
            stt_service._run_english_asr = lambda _samples, t=expected_text: (t, 0.94)

            stt_resp = client.post(
                "/api/voice/transcribe",
                headers=_headers(tok),
                data={"language": req_lang},
                files={"audio": ("speech.wav", wav, "audio/wav")},
            )
            assert stt_resp.status_code == 200
            stt_data = stt_resp.json()
            assert stt_data["is_fallback"] is False
            assert stt_data["transcript"] == expected_text
            if req_lang != "en":
                assert captured["shape"] == (1, 8000)
                assert captured["lang"] == expected_base_lang
                assert captured["decoding"] == "ctc"

            # Feed transcript into Genie /api/chat and verify MCP tool execution
            chat_resp = client.post(
                "/api/chat",
                headers=_headers(tok),
                json={"message": stt_data["transcript"], "language": req_lang},
            )
            assert chat_resp.status_code == 200
            chat_data = chat_resp.json()
            assert chat_data["response_language"] == req_lang
            assert any(tc["tool"] == "search_restaurants" for tc in chat_data["tool_calls"])
            # Must NEVER auto-place an order from a search transcript
            assert not any(tc["tool"] == "place_order" for tc in chat_data["tool_calls"])
    finally:
        stt_service.settings.indic_conformer_mode = orig_mode
        stt_service._local_model = None
        stt_service._run_english_asr = orig_en_fn
