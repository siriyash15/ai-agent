# Twiggy Genie — Multilingual AI Food Ordering (IndicConformer + MCP)

Multilingual AI food-ordering assistant built inside `d:\vexcode\ai-agent`, supporting 12 Indian languages and 4 code-mixed styles over text and voice while preserving all commerce, safety, authentication, and Streamable HTTP MCP contracts.

## Supported Languages

- **Native Scripts**: English (`en`), Telugu (`te`), Hindi (`hi`), Tamil (`ta`), Kannada (`kn`), Malayalam (`ml`), Bengali (`bn`), Marathi (`mr`), Gujarati (`gu`), Punjabi (`pa`), Odia (`or`), Assamese (`as`)
- **Code-Mixed**: Telugu-English (`te-en`), Hinglish (`hi-en`), Tamil-English (`ta-en`), Kannada-English (`kn-en`)
- **Known Limitations**: IndicConformer (`ai4bharat/indic-conformer-600m-multilingual`) is an ASR model (not a translation model) with monolingual decoders per language; code-mixed speech triggers a UI review warning so users can edit the transcript before sending.

## Quickstart

### 1. Environment & Database Setup
```bash
cp .env.example .env
# Optional: set MONGODB_URI=mongodb://localhost:27017 (auto-falls back to in-memory store if MongoDB is unavailable)
```

### 2. Dataset
Seeded automatically on startup from `data/official/twiggy_genie_v1/` (`120` restaurants `R001`–`R120`, `3,000` dishes `D0001`–`D3000`, `40` official intents).

### 3. Backend (FastAPI + Remote Streamable HTTP `/mcp`)
```bash
pip install -r requirements.txt
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

### 4. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```
Open: `http://localhost:5173`

## IndicConformer Setup
Configure in `.env`:
- `INDIC_CONFORMER_MODE=local_transformers` (requires `torch`, `torchaudio`, `transformers` and HuggingFace access to `ai4bharat/indic-conformer-600m-multilingual`)
- OR `INDIC_CONFORMER_MODE=remote_hf` with `INDIC_CONFORMER_ENDPOINT` and `INDIC_CONFORMER_API_TOKEN` (credentials stay strictly on the backend).
- Default `fallback_hybrid` allows testing transcription preview & correction without GPU weights.

## Test Token & MCP Inspector
Generate an isolated user token:
```bash
curl -X POST http://localhost:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanuts"],"city":"Hyderabad","budget":500}'
```
Connect **MCP Inspector** (Streamable HTTP) to `http://localhost:8000/mcp` with header:
`Authorization: Bearer <token>`

## Verification & Evaluation Results

### Automated Tests (`pytest -p no:langsmith -v tests/test_genie_e2e.py`)
- **12 / 12 passed** in 2.00s covering English/Telugu/Hindi/Hinglish ordering, mid-conversation language switching, multi-turn context, allergen & Jain enforcement, >₹2,000 dual confirmation, invalid/stale confirmation rejection, closed restaurant rejection, user isolation, prompt injection sanitization, MCP `tools/list`, order lifecycle simulator (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`), and voice transcription WER.

### Evaluation (`python eval/run_evaluation.py`)
- **Official `twiggy_genie_v1` (40 intents)**:
  - Task success rate: **1.00** (40/40)
  - Constraint / Allergen / Dietary / Budget violations: **0 / 0 / 0 / 0**
  - Avg tool calls per task: **1.25**
  - Avg latency: **9.19 ms**
- **Multilingual Suite (40 intents across 12 languages + 4 code-mixed)**:
  - Task success rate: **0.95** (38/40)
  - Language detection accuracy: **1.00** (40/40)
  - Multilingual intent extraction accuracy: **0.95**
  - Avg tool calls per task: **1.00**
  - Avg latency: **6.20 ms**
  - Estimated model/API cost: **$0.00**
