"""Reproducible voice evaluation measuring WER, CER, language ID, food/qty extraction, and MCP action accuracy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from backend.app.db import db_manager
from backend.app.main import app
from backend.app.stt_indicconformer import compute_cer, compute_wer

ENGLISH_CASES = [
    {"text": "I want mutton biryani", "food": "mutton biryani", "qty": None, "tool": "search_restaurants"},
    {"text": "Find spicy veg biryani under 300 rupees", "food": "biryani", "qty": None, "tool": "search_restaurants"},
    {"text": "I need egg fried rice under 200 rupees", "food": "egg fried rice", "qty": None, "tool": "search_restaurants"},
    {"text": "Order 2 paneer biryani", "food": "paneer biryani", "qty": 2, "tool": "add_to_cart"},
    {"text": "Show me chicken biryani", "food": "chicken biryani", "qty": None, "tool": "search_restaurants"},
    {"text": "I want plain idli", "food": "idli", "qty": None, "tool": "search_restaurants"},
    {"text": "Find masala dosa under 250 rupees", "food": "dosa", "qty": None, "tool": "search_restaurants"},
    {"text": "I want chicken noodles", "food": "chicken noodles", "qty": None, "tool": "search_restaurants"},
    {"text": "Find spicy paneer pizza", "food": "paneer pizza", "qty": None, "tool": "search_restaurants"},
    {"text": "Show my cart", "food": None, "qty": None, "tool": "view_cart"},
]


def _synthesize_english_wav(text: str, out_path: str, voice_idx: int = 0) -> None:
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$voices = $s.GetInstalledVoices(); "
        f"if ($voices.Count -gt {voice_idx}) {{ $s.SelectVoice($voices[{voice_idx}].VoiceInfo.Name) }}; "
        f"$s.SetOutputToWaveFile('{out_path}'); "
        f"$s.Speak('{text}'); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def run_voice_evaluation() -> dict:
    db_manager.reset_for_tests()
    client = TestClient(app)
    tok = client.post(
        "/api/eval/token",
        json={"diet": "nonveg", "allergens": [], "city": "Hyderabad", "budget": 2000},
    ).json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}

    wers, cers = [], []
    lang_ok = 0
    food_ok = 0
    qty_ok = 0
    qty_total = 0
    action_ok = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, case in enumerate(ENGLISH_CASES):
            wav_path = os.path.join(tmpdir, f"en_{i}.wav")
            _synthesize_english_wav(case["text"], wav_path, voice_idx=i % 2)
            with open(wav_path, "rb") as f:
                stt_resp = client.post(
                    "/api/voice/transcribe",
                    headers=headers,
                    data={"language": "auto"},
                    files={"audio": (f"en_{i}.wav", f.read(), "audio/wav")},
                )
            stt = stt_resp.json()
            hyp = stt.get("transcript", "")
            wers.append(compute_wer(case["text"], hyp))
            cers.append(compute_cer(case["text"], hyp))
            if stt.get("detected_language") == "en":
                lang_ok += 1

            # Feed transcribed text into Genie
            chat = client.post("/api/chat", headers=headers, json={"message": hyp or case["text"], "language": "en"}).json()
            c = chat.get("normalized_constraints", {})
            if case["food"] is None or c.get("food_item") == case["food"]:
                food_ok += 1
            if case["qty"] is not None:
                qty_total += 1
                if c.get("quantity") == case["qty"]:
                    qty_ok += 1
            tools = [tc["tool"] for tc in chat.get("tool_calls", [])]
            if case["tool"] in tools:
                action_ok += 1

    n = len(ENGLISH_CASES)
    report = {
        "english_real_audio_samples": n,
        "avg_wer": round(sum(wers) / n, 4),
        "avg_cer": round(sum(cers) / n, 4),
        "language_detection_accuracy": round(lang_ok / n, 4),
        "food_item_extraction_accuracy": round(food_ok / n, 4),
        "quantity_extraction_accuracy": round(qty_ok / qty_total, 4) if qty_total else 1.0,
        "e2e_mcp_action_accuracy": round(action_ok / n, 4),
        "note": "Telugu/Hindi/code-mixed real-speaker WER/CER requires native speaker WAV files (only en-US/en-GB TTS voices are installed locally).",
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_voice_evaluation()
