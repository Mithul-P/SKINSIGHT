# SkinSight: AI Dermatology Multi-Agent System

Multi-Agent Dermatology Screening Application for Hackathons (UN SDG 3: Good Health & Well-Being).

**Not a diagnosis.** Screening-triage aid only — always defer Urgent
and Monitor results to a qualified clinician.

## True Multi-Agent Pipeline Architecture

1. **Agent 1: Vision Specialist Agent (LLM + OpenCV Tools)** — extracts
   geometric metrics (k-means color clustering, border compactness,
   blur variance) and interprets spatial features via Gemini.
2. **Agent 2: Clinical Risk Evaluator Agent (LLM + PyTorch Model Tool)**
   — combines computer vision metrics, CNN classification
   probabilities, and clinical symptoms into a differential risk
   analysis and a proposed triage tier.
3. **Agent 3: Medical Safety Auditor Agent (LLM + Re-evaluation Loop)**
   — audits Agent 2's proposed tier against mandatory clinical safety
   rules. If it disagrees, it rejects the output and sends it back to
   Agent 2 with feedback (up to 2 retries) before finalizing.

This differs from the deterministic `safety_gate.py` version of this
project: here, the safety check is itself an LLM call reasoning about
the mandatory rules in its prompt, rather than a plain-Python
if/else. **Read the "Important caveat" section below before treating
this as satisfying the hackathon's non-LLM safety requirement.**

## Setup

### 1. Get a Gemini API key
Create one at https://aistudio.google.com/apikey (free tier available).

### 2. Set it as an environment variable
```bash
export GOOGLE_API_KEY="YOUR_ACTUAL_GEMINI_API_KEY"      # Mac/Linux
$env:GOOGLE_API_KEY="YOUR_ACTUAL_GEMINI_API_KEY"          # PowerShell
```

### 3. Install dependencies
```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

torch/torchvision are large downloads (1–2.5GB) — only strictly
needed once you wire a trained checkpoint into `model.py`; the
pipeline runs without it using `tools.py`'s placeholder CNN output.

### 4. Run the server
```bash
uvicorn app:app --reload --port 8000
```
Open http://localhost:8000 in your browser.

## Important caveat: the mandatory safety rule

The hackathon requires **"at least one deterministic, non-LLM safety
rule ... non-overridable."** `agent_3_safety_auditor` in this version
states the rules in its *prompt* and asks Gemini to apply them — that
is still an LLM decision, which an LLM can misapply or an adversarial
input could potentially confuse, even with the retry loop.

If a judge asks specifically about this requirement, the honest
answer is: this 3-agent LangGraph version is closer to how a
production system's *reasoning* agents would work, but the actual
tier-deciding logic here is not deterministic in the way the
requirement asks for. The companion `skinsight-backend` project (see
`app/safety_gate.py` there) has a pure-Python rule engine with zero
model calls and passing unit tests proving determinism — pairing that
gate in as a hard backstop *after* Agent 3 (e.g., a 4th node that
runs `safety_gate.evaluate()` and can only escalate, never downgrade,
Agent 3's tier) would satisfy the requirement rigorously while keeping
this richer LLM reasoning for the CNN/vision interpretation layer.

## Known fix applied

The original vision tool referenced `cv2.KMEANS_RAND_CENTERS`, which
isn't a valid OpenCV constant — corrected to
`cv2.KMEANS_RANDOM_CENTERS` in `tools.py`.

## Wiring in a real trained model

`tools.py`'s `run_cnn_classifier_tool` currently returns fixed
placeholder probabilities. To use a real model:
1. Train `SkinSightCNN` (in `model.py`) on HAM10000 using `dataset.py`.
2. Save the trained weights (`torch.save(model.state_dict(), ...)`).
3. Replace the placeholder in `tools.py` with actual `model.eval()` +
   forward-pass inference on the uploaded image.
