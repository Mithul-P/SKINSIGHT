"""In-memory screening store with seeded demo history.

The public demo runs on a free host that sleeps when idle, so nothing is
persisted: each time the server wakes it seeds a fresh set of demo cases.
Uploaded photos are visible only to the browser that sent them.
"""
from __future__ import annotations

import base64
import threading
import uuid
from collections import Counter, deque
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from . import agents, samples

MAX_RECORDS = 300
IST = timezone(timedelta(hours=5, minutes=30))
BODY_SITES = ["Left forearm", "Right forearm", "Upper back", "Lower back", "Chest", "Neck", "Left shoulder",
              "Right shoulder", "Left calf", "Right calf", "Scalp", "Abdomen", "Left thigh", "Face"]

_lock = threading.Lock()
_records: deque[dict] = deque(maxlen=MAX_RECORDS)


def thumbnail(img: np.ndarray, side: int = 224) -> str:
    h, w = img.shape[:2]
    s = side / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def make_record(state: dict, img: np.ndarray, *, diameter_mm: float, symptoms: dict, body_site: str,
                source: str, sample_id: str | None, owner: str | None, created_at: datetime | None = None) -> dict:
    trace = state.get("trace", [])
    first_risk = next((t for t in trace if t["agent"] == "risk"), None)
    engines = {t["engine"] for t in trace if t["agent"] in ("vision", "risk", "auditor")}
    return {
        "id": uuid.uuid4().hex[:12],
        "created_at": (created_at or datetime.now(timezone.utc)).isoformat(),
        "source": source,
        "sample_id": sample_id,
        "body_site": body_site or "Not given",
        "diameter_mm": round(float(diameter_mm), 1),
        "symptoms": symptoms,
        "quality_passed": bool(state.get("quality_passed")),
        "quality_reason": state.get("quality_reason", ""),
        "final_tier": state.get("final_tier"),
        "first_proposal": first_risk.get("tier") if first_risk else None,
        "proposed_tier": state.get("proposed_tier"),
        "retries": state.get("retry_count", 0),
        "engine": "gemini" if "gemini" in engines else "rules",
        "vision": state.get("vision", {}),
        "classifier": state.get("classifier", {}),
        "gate": state.get("gate", {}),
        "trace": trace,
        "advice": state.get("advice", ""),
        "image": thumbnail(img),
        "owner": owner,
    }


def add(record: dict) -> dict:
    with _lock:
        _records.appendleft(record)
    return record


def _visible(r: dict, client: str | None) -> bool:
    return r["owner"] is None or (client is not None and r["owner"] == client)


def summary(r: dict) -> dict:
    keys = ("id", "created_at", "source", "sample_id", "body_site", "diameter_mm", "symptoms", "quality_passed",
            "final_tier", "first_proposal", "retries", "engine", "image")
    out = {k: r[k] for k in keys}
    out["mine"] = r["owner"] is not None
    out["escalated_by_gate"] = bool(r["gate"].get("escalated"))
    top = (r["classifier"].get("top") or [{}])[0]
    out["top_class"] = top.get("label")
    return out


def list_records(client: str | None, limit: int = 50) -> list[dict]:
    with _lock:
        rows = [r for r in _records if _visible(r, client)]
    return [summary(r) for r in rows[:limit]]


def get(record_id: str, client: str | None) -> dict | None:
    with _lock:
        for r in _records:
            if r["id"] == record_id and _visible(r, client):
                return {k: v for k, v in r.items() if k != "owner"} | {"mine": r["owner"] is not None}
    return None


def stats(client: str | None) -> dict:
    with _lock:
        rows = [r for r in _records if _visible(r, client) and r["quality_passed"]]
    tiers = Counter(r["final_tier"] for r in rows)
    return {
        "total": len(rows),
        "by_tier": {t: tiers.get(t, 0) for t in ("URGENT", "MONITOR", "ROUTINE")},
        "auditor_rejections": sum(1 for r in rows if r["retries"] > 0),
        "gate_escalations": sum(1 for r in rows if r["gate"].get("escalated")),
        "with_symptoms": sum(1 for r in rows if any(r["symptoms"].values())),
        "avg_diameter_mm": round(sum(r["diameter_mm"] for r in rows) / len(rows), 1) if rows else 0,
    }


def seed(n: int = 18, seed_value: int | None = None) -> None:
    """Fill the store with demo screenings spread over the last three days (daytime, India time)."""
    rng = np.random.default_rng(seed_value)
    now = datetime.now(IST)
    records = []
    for i in range(n):
        spec, diameter = samples.random_spec(rng)
        img = samples.render(spec)
        symptoms = {k: bool(rng.uniform() < 0.08) for k in agents.SYMPTOM_LABELS}
        state = agents.run(img, diameter, symptoms, use_llm=False)
        day = now - timedelta(days=int(i * 3 / n))
        when = day.replace(hour=int(rng.integers(9, 20)), minute=int(rng.integers(0, 60)), second=0, microsecond=0)
        if when > now:
            when -= timedelta(days=1)
        records.append(make_record(state, img, diameter_mm=diameter, symptoms=symptoms,
                                   body_site=str(rng.choice(BODY_SITES)), source="demo", sample_id=None,
                                   owner=None, created_at=when.astimezone(timezone.utc)))
    records.sort(key=lambda r: r["created_at"], reverse=True)
    with _lock:
        _records.clear()
        _records.extend(records)
