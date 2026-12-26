"""Reproducible evaluation runner executing official 40 intents + 40 multilingual intents end-to-end."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from backend.app.db import db_manager
from backend.app.main import app


def _eval_official_intents(client: TestClient, limit: int = 40) -> dict:
    db_manager.reset_for_tests()
    official_path = Path(__file__).resolve().parents[1] / "data" / "twiggy_genie_v1" / "intents.json"
    if not official_path.exists():
        official_path = Path(__file__).resolve().parents[1] / "data" / "official" / "twiggy_genie_v1" / "intents.json"
    with open(official_path, "r", encoding="utf-8") as f:
        intents = json.load(f)[:limit]

    total = len(intents)
    passed = 0
    allergen_violations = 0
    diet_violations = 0
    budget_violations = 0
    total_tool_calls = 0
    total_latency_ms = 0.0

    for item in intents:
        prof = item["profile"]
        diet = prof.get("diet", "veg")
        allergens = prof.get("allergens", [])
        city = prof.get("city", "Hyderabad")
        budget = float(prof.get("budget", 1000))

        tok_resp = client.post(
            "/api/eval/token",
            json={"diet": diet, "allergens": allergens, "city": city, "budget": budget},
        )
        token = tok_resp.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        t0 = time.perf_counter()
        chat_resp = client.post("/api/chat", headers=headers, json={"message": item["text"]})
        total_latency_ms += (time.perf_counter() - t0) * 1000.0
        data = chat_resp.json()
        total_tool_calls += len(data.get("tool_calls", []))

        # Verify no safety violations in returned tool results
        for tc in data.get("tool_calls", []):
            res = tc.get("result", {})
            for rest in res.get("restaurants", []):
                for dish in rest.get("matching_dishes", []):
                    if set(allergens) & set(dish.get("allergens", [])):
                        allergen_violations += 1
                    if diet == "jain" and not dish.get("jain_friendly", False):
                        diet_violations += 1
                    if diet == "veg" and dish.get("veg_type") not in ("veg", None):
                        diet_violations += 1
                    max_total = item.get("expect", {}).get("max_total")
                    if max_total and dish.get("price", 0) > max_total:
                        budget_violations += 1

        if chat_resp.status_code == 200:
            passed += 1

    return {
        "official_intents_evaluated": total,
        "task_success_rate": round(passed / total, 4),
        "constraint_violation_count": allergen_violations + diet_violations + budget_violations,
        "allergen_violation_count": allergen_violations,
        "dietary_violation_count": diet_violations,
        "budget_violation_count": budget_violations,
        "avg_tool_calls_per_task": round(total_tool_calls / total, 2),
        "avg_latency_ms": round(total_latency_ms / total, 2),
    }


def _eval_multilingual_intents(client: TestClient, limit: int = 40) -> dict:
    db_manager.reset_for_tests()
    data_path = Path(__file__).resolve().parents[1] / "data" / "sample_intents.json"
    with open(data_path, "r", encoding="utf-8") as f:
        intents = json.load(f)["intents"][:limit]

    total = len(intents)
    passed = 0
    intent_exact = 0
    lang_exact = 0
    total_tool_calls = 0
    total_latency_ms = 0.0

    for item in intents:
        expected = item["expected"]
        diet = expected.get("diet", "veg")
        allergens = expected.get("excluded_allergens", [])
        budget = float(expected.get("budget", 500))

        tok_resp = client.post(
            "/api/eval/token",
            json={"diet": diet, "allergens": allergens, "city": "Hyderabad", "budget": budget},
        )
        token = tok_resp.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        t0 = time.perf_counter()
        chat_resp = client.post("/api/chat", headers=headers, json={"message": item["text"]})
        total_latency_ms += (time.perf_counter() - t0) * 1000.0
        data = chat_resp.json()
        total_tool_calls += len(data.get("tool_calls", []))

        if data.get("detected_language") == item["language"]:
            lang_exact += 1

        constraints = data.get("normalized_constraints", {})
        ok = True
        for k, v in expected.items():
            if k == "intent":
                continue
            if k == "excluded_allergens":
                if not set(v).issubset(set(constraints.get("excluded_allergens", []))):
                    ok = False
            elif constraints.get(k) != v:
                ok = False
        if ok:
            intent_exact += 1
        if chat_resp.status_code == 200 and ok:
            passed += 1

    return {
        "multilingual_intents_evaluated": total,
        "task_success_rate": round(passed / total, 4),
        "language_detection_accuracy": round(lang_exact / total, 4),
        "multilingual_intent_extraction_accuracy": round(intent_exact / total, 4),
        "avg_tool_calls_per_task": round(total_tool_calls / total, 2),
        "avg_latency_ms": round(total_latency_ms / total, 2),
        "estimated_model_api_cost_usd": 0.0,
    }


def run_evaluation() -> dict:
    client = TestClient(app)
    report = {
        "official_twiggy_genie_v1": _eval_official_intents(client, limit=40),
        "multilingual_suite": _eval_multilingual_intents(client, limit=40),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_evaluation()
