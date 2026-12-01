"""SkinSight API.

Run locally:  uvicorn app.main:app --reload --port 8000   (from backend/)
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

from . import agents, classifier, safety_gate, samples, store, vision

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
STEP_DELAY = float(os.getenv("DEMO_STEP_DELAY", "0.7"))  # pacing for the rule-based agents so the UI can follow
LLM_PER_IP_PER_HOUR = int(os.getenv("LLM_PER_IP_PER_HOUR", "20"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.seed(int(os.getenv("DEMO_SEED_CASES", "18")))
    yield


app = FastAPI(title="SkinSight API", version="1.0.0", lifespan=lifespan)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=os.getenv("CORS_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_llm_hits: dict[str, deque] = defaultdict(deque)
_llm_lock = threading.Lock()


def _use_llm(ip: str) -> bool:
    """Gemini when a key is set, limited per visitor so a public demo can't drain the quota."""
    if not agents.llm_available():
        return False
    now = time.time()
    with _llm_lock:
        q = _llm_hits[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= LLM_PER_IP_PER_HOUR:
            return False
        q.append(now)
        return True


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _client_id(value: str | None) -> str | None:
    v = (value or "").strip()
    return v[:64] if v and all(c.isalnum() or c == "-" for c in v) else None


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "llm": agents.llm_available(), "llm_model": agents.GEMINI_MODEL if agents.llm_available() else None,
            "classifier": classifier.method()}


@app.get("/api/samples")
def list_samples():
    return [{"id": k, "title": s["title"], "description": s["description"], "diameter_mm": s["diameter_mm"],
             "image_url": f"/api/samples/{k}.png"} for k, s in samples.SAMPLES.items()]


@app.get("/api/samples/{sample_id}.png")
def sample_image(sample_id: str):
    if sample_id not in samples.SAMPLES:
        raise HTTPException(404, "Unknown sample")
    return Response(samples.sample_png(sample_id), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/rules")
def rules():
    return {"rules": safety_gate.RULES, "tiers": safety_gate.TIERS, "advice": agents.ADVICE,
            "irregular_border_index": vision.IRREGULAR_BORDER}


@app.post("/api/analyze")
async def analyze(
    request: Request,
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
    diameter_mm: float = Form(..., gt=0, le=60),
    bleeding: bool = Form(False),
    rapid_change: bool = Form(False),
    pain: bool = Form(False),
    body_site: str = Form("", max_length=40),
    stream: bool = Query(False),
    x_client_id: str | None = Header(None),
):
    if file is not None and file.filename:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "That photo is over 8 MB. Please use a smaller one.")
        source, owner = "upload", _client_id(x_client_id) or uuid.uuid4().hex
    elif sample_id in samples.SAMPLES:
        data, source, owner = samples.sample_png(sample_id), "sample", _client_id(x_client_id) or uuid.uuid4().hex
    else:
        raise HTTPException(422, "Send a photo or pick a sample.")

    img = vision.decode_image(data)
    if img is None:
        raise HTTPException(415, "That file isn't an image we can read. Use a JPG or PNG.")

    symptoms = {"bleeding_wont_heal": bleeding, "rapid_change": rapid_change, "persistent_itching_pain": pain}
    use_llm = _use_llm(_client_ip(request))
    meta = dict(diameter_mm=diameter_mm, symptoms=symptoms, body_site=body_site.strip(), source=source,
                sample_id=sample_id if source == "sample" else None, owner=owner)

    if not stream:
        state = agents.run(img, diameter_mm, symptoms, use_llm)
        return store.get(store.add(store.make_record(state, img, **meta))["id"], owner)

    def events():
        for event in agents.iter_run(img, diameter_mm, symptoms, use_llm):
            if "step" in event:
                if event["step"]["engine"] in ("rules", "code", "opencv"):
                    time.sleep(STEP_DELAY)
                yield json.dumps({"type": "step", "step": event["step"]}) + "\n"
            else:
                record = store.add(store.make_record(event["final"], img, **meta))
                yield json.dumps({"type": "result", "screening": store.get(record["id"], owner)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/screenings")
def screenings(limit: int = Query(50, ge=1, le=200), x_client_id: str | None = Header(None)):
    return store.list_records(_client_id(x_client_id), limit)


@app.get("/api/screenings/{record_id}")
def screening(record_id: str, x_client_id: str | None = Header(None)):
    r = store.get(record_id, _client_id(x_client_id))
    if r is None:
        raise HTTPException(404, "Screening not found. Demo data resets when the server restarts.")
    return r


@app.get("/api/stats")
def stats(x_client_id: str | None = Header(None)):
    return store.stats(_client_id(x_client_id))
