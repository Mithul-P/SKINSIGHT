"""Deterministic safety gate: plain Python, no model calls.

It runs after the LLM agents and can only raise the triage tier, never
lower it. This is the hackathon's "deterministic, non-overridable" rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ["ROUTINE", "MONITOR", "URGENT"]
RANK = {t: i for i, t in enumerate(TIERS)}

RULES = [
    {"id": "R1", "minimum": "URGENT", "text": "Any red-flag symptom (bleeding or not healing, rapid change, persistent itch or pain) means Urgent."},
    {"id": "R2", "minimum": "MONITOR", "text": "Wider than 6 mm with an irregular border can never be Routine."},
    {"id": "R3", "minimum": "MONITOR", "text": "A melanoma estimate of 40% or more needs at least Monitor."},
    {"id": "R4", "minimum": "URGENT", "text": "A melanoma estimate of 60% or more is Urgent."},
    {"id": "R5", "minimum": "MONITOR", "text": "Three or more dermoscopic colours with clear asymmetry (0.20 or more) needs at least Monitor."},
]
_TEXT = {r["id"]: r for r in RULES}


@dataclass
class GateInput:
    proposed_tier: str
    diameter_mm: float
    border_irregular: bool
    asymmetry: float
    colour_count: int
    melanoma_p: float
    symptoms: dict[str, bool] = field(default_factory=dict)


@dataclass
class GateResult:
    proposed_tier: str
    final_tier: str
    fired: list[dict]

    @property
    def escalated(self) -> bool:
        return RANK[self.final_tier] > RANK[self.proposed_tier]

    def to_dict(self) -> dict:
        return {"proposed_tier": self.proposed_tier, "final_tier": self.final_tier, "escalated": self.escalated, "fired": self.fired}


def normalise_tier(tier: str | None) -> str:
    t = (tier or "").strip().upper()
    # Unknown or missing proposals fail safe to the middle tier.
    return t if t in RANK else "MONITOR"


def evaluate(x: GateInput) -> GateResult:
    proposed = normalise_tier(x.proposed_tier)
    checks = {
        "R1": any(bool(v) for v in x.symptoms.values()),
        "R2": x.diameter_mm > 6.0 and x.border_irregular,
        "R3": x.melanoma_p >= 0.40,
        "R4": x.melanoma_p >= 0.60,
        "R5": x.colour_count >= 3 and x.asymmetry >= 0.20,
    }
    final = proposed
    fired = []
    for rid, hit in checks.items():
        if not hit:
            continue
        minimum = _TEXT[rid]["minimum"]
        fired.append({"id": rid, "text": _TEXT[rid]["text"], "minimum": minimum, "changed_tier": RANK[minimum] > RANK[final]})
        if RANK[minimum] > RANK[final]:
            final = minimum
    return GateResult(proposed, final, fired)
