# SkinSight

Multi-agent skin lesion screening for UN SDG 3 (Good Health and Well-Being).

**Not a diagnosis.** SkinSight sorts a skin spot into how soon it should be
checked (Urgent, Monitor or Routine). Always defer to a qualified clinician.

## How it works

```
photo + size + symptoms
        │
        ▼
 1. Vision specialist ── OpenCV quality checks and ABCD features, LLM description
        │
        ▼
 2. Clinical risk evaluator ◄──┐  features + classifier estimate + symptoms → proposed tier
        │                      │
        ▼                      │ rejected (up to 2 retries)
 3. Safety auditor ────────────┘  LLM checks the proposal against the mandatory rules
        │ approved
        ▼
 4. Safety gate ── plain Python, no model calls, can only RAISE the tier
        │
        ▼
   final tier + advice
```

The three agents are a LangGraph graph (`backend/app/agents.py`). They reason
with Gemini when `GOOGLE_API_KEY` is set. Without a key, or if a Gemini call
fails, each agent falls back to a transparent rule-based reasoner, so the demo
always works.

### The deterministic safety gate

The hackathon asks for at least one deterministic, non-LLM, non-overridable
safety rule. `backend/app/safety_gate.py` is that rule engine. It runs after
the LLM auditor and applies five fixed rules, each setting a minimum tier:

| Rule | Condition | Minimum |
| --- | --- | --- |
| R1 | Any red-flag symptom (bleeding or not healing, rapid change, persistent itch or pain) | Urgent |
| R2 | Wider than 6 mm with an irregular border | Monitor |
| R3 | Melanoma estimate of 40% or more | Monitor |
| R4 | Melanoma estimate of 60% or more | Urgent |
| R5 | Three or more dermoscopic colours with asymmetry of 0.20 or more | Monitor |

The gate never lowers a tier, and an unknown proposal fails safe to Monitor.
`backend/tests/test_safety_gate.py` proves both, and that it is deterministic.

### What the vision agent measures (`backend/app/vision.py`)

- **Quality:** sharpness (Laplacian variance), brightness, and whether a lesion can be found.
- **A, asymmetry:** the lesion outline folded along its two principal axes (0 = symmetric).
- **B, border:** perimeter² ÷ (4π × area); 1.0 is a circle, over 1.10 counts as irregular.
- **C, colour:** each lesion pixel matched to six dermoscopy colours (white, red, light brown, dark brown, blue-grey, black).
- **D, diameter:** entered by the user, since a phone photo has no scale.

### The classifier (`backend/app/classifier.py`)

By default this is a feature-based estimator over the 7 HAM10000 classes: a
softmax over hand-set scores of the ABCD features. It is **not a trained CNN**
and its percentages are illustrative. To use a real network, train
`SkinSightCNN` with `backend/training/train_ham10000.py`, install
`backend/training/requirements.txt`, and set `SKINSIGHT_CHECKPOINT` to the
saved weights.

## Project layout

```
backend/            FastAPI API (Render)
  app/main.py       routes: /api/analyze (streams each agent), /api/screenings, /api/stats, /api/samples, /api/rules
  app/agents.py     LangGraph pipeline
  app/safety_gate.py
  app/vision.py     OpenCV features
  app/classifier.py
  app/samples.py    generated sample lesion photos (not real patients)
  app/store.py      in-memory history, seeded with demo cases on start
  training/         ResNet-18 model, HAM10000 loader, training script
  tests/            pytest
frontend/           React + Vite website (Vercel)
render.yaml         Render Blueprint for the API
```

## Run it locally

Backend (Python 3.11 or newer):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export GOOGLE_API_KEY=...        # optional
uvicorn app.main:app --reload --port 8000
pytest                            # 27 tests
```

Frontend (Node 20 or newer), in a second terminal:

```bash
cd frontend
npm install
npm run dev                       # http://localhost:5173, proxies /api to port 8000
npm test
```

## Deploy

The API goes on Render (free plan) with the Blueprint in `render.yaml`, and the
website goes on Vercel.

1. **Render:** New → Blueprint → pick this repo. It creates `skinsight-api`.
   Optionally set `GOOGLE_API_KEY` (free key at https://aistudio.google.com/apikey).
   Leave `CORS_ORIGINS` empty for now.
2. **Vercel:** Add New → Project → this repo, root directory `frontend`, and set
   `VITE_API_BASE` to `https://<your-render-service>.onrender.com/api`.
3. Back on Render, set `CORS_ORIGINS` to your Vercel URL (for example
   `https://skinsight.vercel.app`). Preview URLs matching `skinsight*.vercel.app`
   are already allowed.

The free Render service sleeps when idle. The website shows a "waking the demo
server" screen while it starts, and the API seeds fresh demo screenings each
time it wakes. Nothing is stored permanently. Photos visitors upload are kept
in memory, shown only to the browser that sent them, and gone on restart.
Gemini use is limited per visitor (`LLM_PER_IP_PER_HOUR`) so a public demo
can't drain the key's quota.
