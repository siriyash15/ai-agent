# Architecture — Twiggy Genie Multilingual AI Ordering

## Pipeline

```
Voice Audio (Mic) ─▶ POST /api/voice/transcribe (IndicConformer Backend) ─▶ Editable Transcript Preview
                                                                                   │
Text Input ────────────────────────────────────────────────────────────────────────┘
       │
       ▼
MultilingualProcessor (backend/app/multilingual_nlp.py)
  ├─ Language Detection (12 Unicode scripts + 4 code-mixed Latin markers)
  ├─ Text Normalization (Indian script digits → ASCII)
  └─ Intent & Constraint Extraction (diet, budget, spice_level, allergens, qty, ETA)
       │
       ▼
GenieAgent (backend/app/agent.py)
  ├─ Session Context (preferred_language, last_dish, last_restaurant_id, confirmation_id)
  └─ ResponseLocalizer (language- & style-preserving replies)
       │
       ▼
Streamable HTTP MCP Server (/mcp — backend/app/mcp_server.py)
  └─ 8 tools: search_restaurants, get_menu, add_to_cart, view_cart,
              preview_order, place_order, track_order, cancel_order
       │
       ▼
CommerceService + SafetyGuardian (backend/app/commerce.py, backend/app/safety.py)
  ├─ Multilingual Allergen Dictionary & Uncertainty Check
  ├─ Diet / Jain / Budget / Open-Hours / >₹2,000 Confirmation Enforcement
  └─ MongoDB (with thread-safe InMemoryCollection fallback)
```

## Security & Isolation
- `POST /api/eval/token` creates a fresh `user_id` and bearer token per request; all carts, confirmations, sessions, and orders are scoped by `user_id`.
- Restaurant and menu descriptions are sanitized via `SafetyGuardian.sanitize_untrusted_text()` and never executed as instructions.
- `place_order` requires a valid, unexpired, unused, cart-hash-bound `confirmation_id`, explicit `user_approved=true`, and `high_value_confirmed=true` when `total > 2000`.
