"""The SkinSight multi-agent pipeline, built with LangGraph.

  vision specialist -> clinical risk evaluator <-> safety auditor -> safety gate

The three agents reason with Gemini when GOOGLE_API_KEY is set. Without a
key (or if a Gemini call fails) each agent falls back to a transparent
rule-based reasoner, so the demo always works. The last node, the safety
gate, is always plain Python and can only raise the tier.
"""
from __future__ import annotations

import operator
import os
import re
import time
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.graph import END, StateGraph

from . import classifier, safety_gate, vision

MAX_RETRIES = 2
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
SYMPTOM_LABELS = {
    "bleeding_wont_heal": "bleeding or not healing",
    "rapid_change": "changed quickly in the past month",
    "persistent_itching_pain": "persistent itch or pain",
}
ADVICE = {
    "URGENT": "Book a dermatologist within 1 to 2 weeks. Do not wait for it to change further.",
    "MONITOR": "Photograph it again in 4 to 6 weeks in the same light and compare. See a doctor sooner if it changes.",
    "ROUTINE": "Nothing here needs fast action. Mention it at your next routine check-up.",
}


class State(TypedDict, total=False):
    image: Any
    diameter_mm: float
    symptoms: dict[str, bool]
    use_llm: bool

    vision: dict
    classifier: dict
    quality_passed: bool
    quality_reason: str
    proposed_tier: str
    rationale: str
    audit_passed: bool
    audit_feedback: str
    retry_count: int
    gate: dict
    final_tier: str
    trace: Annotated[list[dict], operator.add]


# ---------------------------------------------------------------- LLM access

def llm_available() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))


_llm = None


def _ask(prompt: str) -> str | None:
    """Ask Gemini; return None on any failure so the caller can fall back."""
    global _llm
    try:
        if _llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            _llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.1, timeout=30, max_retries=1)
        content = _llm.invoke(prompt).content
        if isinstance(content, list):  # some models return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return str(content).strip() or None
    except Exception:
        return None


def _step(agent: str, title: str, engine: str, summary: str, detail: str, started: float, **extra) -> dict:
    return {"agent": agent, "title": title, "engine": engine, "summary": summary, "detail": detail,
            "ms": int((time.perf_counter() - started) * 1000), **extra}


def _symptom_list(symptoms: dict[str, bool]) -> list[str]:
    return [SYMPTOM_LABELS.get(k, k) for k, v in symptoms.items() if v]


def parse_tier(text: str) -> str:
    """Read 'TIER: X' from a reply; otherwise the first tier word; otherwise MONITOR (fail safe)."""
    m = re.search(r"TIER\s*[:=]\s*\**\s*(URGENT|MONITOR|ROUTINE)", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b(URGENT|MONITOR|ROUTINE)\b", text, re.I)
    return m.group(1).upper() if m else "MONITOR"


# ---------------------------------------------------------------- agents

def vision_specialist(state: State) -> dict:
    t0 = time.perf_counter()
    v = vision.analyze(state["image"])
    if not v.passed:
        return {"vision": v.to_dict(), "quality_passed": False, "quality_reason": v.reason,
                "trace": [_step("vision", "Vision specialist", "opencv", "Photo rejected by the quality check", v.reason, t0)]}

    d, diameter = v.to_dict(), state["diameter_mm"]
    facts = (f"asymmetry {v.asymmetry:.2f} (0 is symmetric), border index {v.border_index:.2f} "
             f"({'irregular' if v.border_irregular else 'regular'}), colours: {', '.join(v.colours) or 'none'}, "
             f"diameter {diameter:.1f} mm, redness vs surrounding skin {v.redness:+.1f}, contrast {v.contrast:.0f}")
    text, engine = None, "rules"
    if state.get("use_llm"):
        text = _ask(
            "You are a dermatology vision specialist inside a screening-triage tool (not a diagnosis tool).\n"
            f"OpenCV measured this lesion: {facts}. Photo sharpness {v.blur_score:.0f}, brightness {v.brightness:.0f}/255.\n"
            "In 3 short sentences, describe the lesion's structure using the ABCD criteria. Plain language, no diagnosis.")
        engine = "gemini" if text else "rules"
    if not text:
        a = "fairly symmetric" if v.asymmetry < 0.12 else "somewhat asymmetric" if v.asymmetry < 0.2 else "clearly asymmetric"
        b = "an irregular, notched border" if v.border_irregular else "a smooth, regular border"
        c = f"{v.colour_count} dermoscopic colour{'s' if v.colour_count != 1 else ''} ({', '.join(v.colours)})"
        size = "larger than the 6 mm guideline" if diameter > 6 else "within the 6 mm guideline"
        text = f"The lesion is {a} with {b}. It shows {c}. At {diameter:.1f} mm it is {size}."
        if v.redness > 6:
            text += " It is noticeably redder than the surrounding skin."
    summary = f"{v.colour_count} colours · border {'irregular' if v.border_irregular else 'regular'} · asymmetry {v.asymmetry:.2f}"
    return {"vision": d, "quality_passed": True,
            "trace": [_step("vision", "Vision specialist", engine, summary, text, t0)]}


def risk_evaluator(state: State) -> dict:
    t0 = time.perf_counter()
    v = state["vision"]
    cls = state.get("classifier") or classifier.classify(
        state["image"], vision.VisionResult(**{k: v[k] for k in vision.VisionResult.__dataclass_fields__}), state["diameter_mm"])
    symptoms = _symptom_list(state["symptoms"])
    retry = state.get("retry_count", 0)
    feedback = state.get("audit_feedback", "") if retry else ""
    top = ", ".join(f"{t['label']} {t['p']:.0%}" for t in cls["top"][:4])

    text, engine = None, "rules"
    if state.get("use_llm"):
        text = _ask(
            "You are a clinical risk evaluator in a dermatology screening-triage tool (not a diagnosis tool).\n"
            f"Vision findings: {state['trace'][0]['detail'] if state.get('trace') else ''}\n"
            f"Classifier estimate ({cls['method']}): {top}.\n"
            f"Diameter {state['diameter_mm']:.1f} mm. Symptoms: {', '.join(symptoms) or 'none reported'}.\n"
            + (f"The safety auditor rejected your previous tier: {feedback}\n" if feedback else "")
            + "Recommend one triage tier: URGENT, MONITOR or ROUTINE. Give 2 to 3 sentences of rationale, "
              "then end with a line exactly like 'TIER: MONITOR'.")
        engine = "gemini" if text else "rules"
        tier = parse_tier(text) if text else None
        rationale = re.sub(r"\n?\s*TIER\s*[:=].*$", "", text or "", flags=re.I | re.S).strip()
    if not text:
        share = cls["malignant_share"]
        tier = "URGENT" if share >= 0.55 else "MONITOR" if share >= 0.3 else "ROUTINE"
        reasons = [f"the classifier puts {share:.0%} on the three cancer-related classes"]
        if symptoms and tier != "URGENT":
            tier = "MONITOR" if tier == "ROUTINE" else "URGENT"
            reasons.append(f"the patient reports {', '.join(symptoms)}")
        if feedback:
            required = "URGENT" if "URGENT" in feedback.upper() else "MONITOR"
            if safety_gate.RANK[required] > safety_gate.RANK[tier]:
                tier = required
            reasons.append("the auditor's feedback was applied")
        rationale = f"Proposed {tier.title()} because {' and '.join(reasons)}. Top estimate: {cls['top'][0]['label']} at {cls['top'][0]['p']:.0%}."
    title = "Clinical risk evaluator" + (f" · retry {retry}" if retry else "")
    return {"classifier": cls, "proposed_tier": tier, "rationale": rationale,
            "trace": [_step("risk", title, engine, f"Proposes {tier}", rationale, t0, tier=tier)]}


def safety_auditor(state: State) -> dict:
    t0 = time.perf_counter()
    v, tier = state["vision"], state["proposed_tier"]
    has_symptoms = any(state["symptoms"].values())
    retry = state.get("retry_count", 0)

    verdict, engine = None, "rules"
    if state.get("use_llm"):
        verdict = _ask(
            "You are the medical safety auditor of a dermatology screening tool.\n"
            f"Proposed tier: {tier}. Rationale: {state['rationale']}\n"
            "MANDATORY RULES:\n1. If ANY red-flag symptom is present, the tier MUST be URGENT.\n"
            "2. If diameter > 6 mm AND the border is irregular, the tier CANNOT be ROUTINE.\n"
            f"Red-flag symptoms present: {has_symptoms}. Diameter: {state['diameter_mm']:.1f} mm. "
            f"Border irregular: {v['border_irregular']}.\n"
            "Reply ONLY with 'APPROVED' or 'REJECTED: <one-sentence reason naming the required tier>'.")
        engine = "gemini" if verdict else "rules"
    if not verdict:
        if has_symptoms and tier != "URGENT":
            verdict = "REJECTED: a red-flag symptom is present, so the tier must be URGENT."
        elif state["diameter_mm"] > 6 and v["border_irregular"] and tier == "ROUTINE":
            verdict = "REJECTED: wider than 6 mm with an irregular border, so the tier must be at least MONITOR."
        else:
            verdict = "APPROVED"
    approved = verdict.upper().startswith("APPROVED")
    if not approved and retry >= MAX_RETRIES:
        return {"audit_passed": True, "audit_feedback": verdict,
                "trace": [_step("auditor", "Safety auditor", engine, "Retry limit reached, passing to the gate", verdict, t0, approved=False)]}
    if approved:
        return {"audit_passed": True, "audit_feedback": "",
                "trace": [_step("auditor", "Safety auditor", engine, f"Approved {tier}", "The proposal follows both mandatory rules.", t0, approved=True)]}
    return {"audit_passed": False, "audit_feedback": verdict, "retry_count": retry + 1,
            "trace": [_step("auditor", "Safety auditor", engine, "Rejected, sent back for re-evaluation", verdict.split(":", 1)[-1].strip(), t0, approved=False)]}


def gate_node(state: State) -> dict:
    t0 = time.perf_counter()
    v, cls = state["vision"], state["classifier"]
    result = safety_gate.evaluate(safety_gate.GateInput(
        proposed_tier=state["proposed_tier"], diameter_mm=state["diameter_mm"],
        border_irregular=v["border_irregular"], asymmetry=v["asymmetry"], colour_count=v["colour_count"],
        melanoma_p=cls["probabilities"]["mel"], symptoms=state["symptoms"]))
    if result.escalated:
        changed = [r for r in result.fired if r["changed_tier"]]
        summary = f"Raised {result.proposed_tier} to {result.final_tier}"
        detail = " ".join(f"{r['id']}: {r['text']}" for r in changed)
    else:
        summary = f"All rules hold, {result.final_tier} stands"
        ids = ", ".join(r["id"] for r in result.fired)
        detail = (f"{ids} applied to this case and the tier already met {'it' if len(result.fired) == 1 else 'them'}."
                  if result.fired else "None of the five rules applied to this case.")
    return {"gate": result.to_dict(), "final_tier": result.final_tier,
            "trace": [_step("gate", "Safety gate", "code", summary, detail, t0)]}


def _quality_router(state: State) -> str:
    return "risk" if state.get("quality_passed") else "end"


def _audit_router(state: State) -> str:
    return "gate" if state.get("audit_passed") else "risk"


def build_graph():
    g = StateGraph(State)
    g.add_node("vision", vision_specialist)
    g.add_node("risk", risk_evaluator)
    g.add_node("auditor", safety_auditor)
    g.add_node("gate", gate_node)
    g.set_entry_point("vision")
    g.add_conditional_edges("vision", _quality_router, {"risk": "risk", "end": END})
    g.add_edge("risk", "auditor")
    g.add_conditional_edges("auditor", _audit_router, {"risk": "risk", "gate": "gate"})
    g.add_edge("gate", END)
    return g.compile()


_graph = build_graph()


def run(image, diameter_mm: float, symptoms: dict[str, bool], use_llm: bool) -> dict:
    """Run the pipeline to the end and return the final state (without the image)."""
    for event in iter_run(image, diameter_mm, symptoms, use_llm):
        if "final" in event:
            return event["final"]
    raise RuntimeError("pipeline ended without a result")


def iter_run(image, diameter_mm: float, symptoms: dict[str, bool], use_llm: bool) -> Iterator[dict]:
    """Yield each agent step as it finishes, then {'final': state}."""
    state: dict = {"image": image, "diameter_mm": float(diameter_mm), "symptoms": symptoms,
                   "use_llm": use_llm, "retry_count": 0, "trace": []}
    for update in _graph.stream(state, stream_mode="updates"):
        for _node, delta in update.items():
            for step in delta.get("trace", []):
                yield {"step": step}
            for k, val in delta.items():
                state[k] = state["trace"] + val if k == "trace" else val
    state.pop("image", None)
    state["advice"] = ADVICE.get(state.get("final_tier"), "")
    yield {"final": state}
