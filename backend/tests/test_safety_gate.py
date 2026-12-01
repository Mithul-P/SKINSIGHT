import pytest

from app.safety_gate import GateInput, RANK, evaluate

NO_SYMPTOMS = {"bleeding_wont_heal": False, "rapid_change": False, "persistent_itching_pain": False}


def gate(tier="ROUTINE", d=4.0, irregular=False, asym=0.05, colours=2, mel=0.05, symptoms=None):
    return evaluate(GateInput(tier, d, irregular, asym, colours, mel, symptoms or NO_SYMPTOMS))


def test_clean_case_keeps_routine():
    r = gate()
    assert r.final_tier == "ROUTINE" and not r.escalated and r.fired == []


@pytest.mark.parametrize("symptom", list(NO_SYMPTOMS))
def test_any_red_flag_symptom_is_urgent(symptom):
    r = gate(symptoms={**NO_SYMPTOMS, symptom: True})
    assert r.final_tier == "URGENT" and r.escalated


def test_large_irregular_cannot_be_routine():
    assert gate(d=6.5, irregular=True).final_tier == "MONITOR"
    assert gate(d=6.0, irregular=True).final_tier == "ROUTINE"  # rule is strictly wider than 6 mm


def test_melanoma_thresholds():
    assert gate(mel=0.39).final_tier == "ROUTINE"
    assert gate(mel=0.40).final_tier == "MONITOR"
    assert gate(mel=0.60).final_tier == "URGENT"


def test_colours_with_asymmetry():
    assert gate(colours=3, asym=0.2).final_tier == "MONITOR"
    assert gate(colours=3, asym=0.1).final_tier == "ROUTINE"


@pytest.mark.parametrize("tier", ["ROUTINE", "MONITOR", "URGENT"])
def test_gate_never_lowers_a_tier(tier):
    for kwargs in [{}, {"d": 7, "irregular": True}, {"mel": 0.45}, {"mel": 0.7}]:
        assert RANK[gate(tier=tier, **kwargs).final_tier] >= RANK[tier]


def test_unknown_proposal_fails_safe_to_monitor():
    assert gate(tier="maybe").final_tier == "MONITOR"


def test_is_deterministic():
    args = dict(d=7.1, irregular=True, asym=0.3, colours=4, mel=0.52)
    assert all(gate(**args).to_dict() == gate(**args).to_dict() for _ in range(50))
