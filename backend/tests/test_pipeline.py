import cv2
import numpy as np

from app import agents, samples, vision
from app.agents import parse_tier

NONE = {"bleeding_wont_heal": False, "rapid_change": False, "persistent_itching_pain": False}


def run(sample_id, symptoms=NONE):
    s = samples.SAMPLES[sample_id]
    return agents.run(samples.render(s["spec"]), s["diameter_mm"], symptoms, use_llm=False)


def test_even_mole_is_routine():
    st = run("even-mole")
    assert st["final_tier"] == "ROUTINE"
    assert [t["agent"] for t in st["trace"]] == ["vision", "risk", "auditor", "gate"]


def test_uneven_edge_gets_sent_back_by_auditor():
    st = run("uneven-edge")
    agents_seen = [t["agent"] for t in st["trace"]]
    assert agents_seen.count("risk") == 2 and st["final_tier"] == "MONITOR"


def test_several_colours_is_urgent():
    st = run("several-colours")
    assert st["final_tier"] == "URGENT"
    assert st["vision"]["border_irregular"] and st["vision"]["colour_count"] >= 3


def test_symptom_forces_urgent():
    assert run("even-mole", {**NONE, "rapid_change": True})["final_tier"] == "URGENT"


def test_blurry_photo_is_rejected():
    img = cv2.GaussianBlur(samples.render(samples.SAMPLES["even-mole"]["spec"]), (0, 0), 6)
    st = agents.run(img, 4.0, NONE, use_llm=False)
    assert st["quality_passed"] is False and "blurry" in st["quality_reason"]
    assert st.get("final_tier") is None


def test_blank_photo_has_no_lesion():
    img = np.full((300, 300, 3), 180, np.uint8) + np.random.default_rng(1).integers(0, 40, (300, 300, 3), dtype=np.uint8)
    assert vision.analyze(img).passed is False


def test_parse_tier():
    assert parse_tier("Not urgent at all.\nTIER: ROUTINE") == "ROUTINE"
    assert parse_tier("**TIER: urgent**") == "URGENT"
    assert parse_tier("no idea") == "MONITOR"


def test_llm_path_and_gate_backstop(monkeypatch):
    """With Gemini answering, the gate still overrides an over-relaxed proposal the auditor wrongly approved."""
    def fake_ask(prompt):
        if "vision specialist" in prompt:
            return "Large, asymmetric lesion with several colours."
        if "risk evaluator" in prompt:
            return "Looks benign overall.\nTIER: ROUTINE"
        return "APPROVED"
    monkeypatch.setattr(agents, "_ask", fake_ask)
    s = samples.SAMPLES["several-colours"]
    st = agents.run(samples.render(s["spec"]), s["diameter_mm"], NONE, use_llm=True)
    assert {t["engine"] for t in st["trace"][:3]} == {"gemini"}
    assert st["gate"]["proposed_tier"] == "ROUTINE" and st["final_tier"] != "ROUTINE" and st["gate"]["escalated"]


def test_llm_failure_falls_back_to_rules(monkeypatch):
    monkeypatch.setattr(agents, "_ask", lambda prompt: None)
    st = agents.run(samples.render(samples.SAMPLES["even-mole"]["spec"]), 4.2, NONE, use_llm=True)
    assert st["final_tier"] == "ROUTINE" and {t["engine"] for t in st["trace"]} <= {"rules", "code"}
