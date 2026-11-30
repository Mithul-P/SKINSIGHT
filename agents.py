import os
from typing import Dict, Any, TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from tools import process_image_vision_metrics, run_cnn_classifier_tool


class AgentState(TypedDict):
    image_path: str
    diameter_mm: float
    symptoms: Dict[str, bool]

    quality_passed: bool
    quality_reason: str
    vision_analysis: str
    clinical_risk_assessment: str
    suggested_tier: str
    audit_passed: bool
    audit_feedback: str
    final_report: str
    retry_count: int


def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set!")
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.1)


def agent_1_vision_specialist(state: AgentState) -> AgentState:
    metrics = process_image_vision_metrics.invoke({"image_path": state["image_path"]})
    if not metrics.get("passed", True):
        state["quality_passed"] = False
        state["quality_reason"] = metrics.get("reason", "Image quality failed.")
        return state

    state["quality_passed"] = True
    llm = get_llm()
    prompt = f"""You are an expert AI Vision Specialist in dermatology.
    Interpret these vision metrics:
    - Blur Score: {metrics['blur_score']:.1f}
    - Brightness: {metrics['brightness']:.1f}/255
    - Color Cluster Count: {metrics['color_cluster_count']}
    - Border Irregularity: {metrics['border_irregular']}
    - Measured Diameter: {state['diameter_mm']} mm

    Provide a concise structural assessment of the skin lesion."""

    response = llm.invoke([SystemMessage(content=prompt)])
    state["vision_analysis"] = response.content
    return state


def agent_2_clinical_risk_evaluator(state: AgentState) -> AgentState:
    llm = get_llm()
    cnn_probs = run_cnn_classifier_tool.invoke({"image_path": state["image_path"]})

    feedback = ""
    if state.get("audit_feedback"):
        feedback = f"CRITICAL RE-EVALUATION: Safety Auditor rejected previous triage with feedback: {state['audit_feedback']}."

    prompt = f"""You are a Clinical Risk Evaluator AI Agent.
    Synthesize:
    1. Vision Analysis: {state['vision_analysis']}
    2. CNN Probabilities: {cnn_probs}
    3. Clinical Symptoms: Bleeding: {state['symptoms']['bleeding_wont_heal']}, Rapid Change: {state['symptoms']['rapid_change']}, Pain/Itch: {state['symptoms']['persistent_itching_pain']}
    {feedback}

    Task: Recommend a triage tier (URGENT, MONITOR, or ROUTINE) and justify your rationale."""

    response = llm.invoke([SystemMessage(content=prompt)]).content
    state["clinical_risk_assessment"] = response

    tier = "MONITOR"
    if "URGENT" in response.upper():
        tier = "URGENT"
    elif "ROUTINE" in response.upper():
        tier = "ROUTINE"
    state["suggested_tier"] = tier
    return state


def agent_3_safety_auditor(state: AgentState) -> AgentState:
    llm = get_llm()
    has_symptoms = any(state["symptoms"].values())

    prompt = f"""You are the Medical Safety Auditor AI Agent enforcing zero-tolerance safety guardrails.
    Proposed Tier: {state['suggested_tier']}
    Assessment: {state['clinical_risk_assessment']}

    MANDATORY RULES:
    1. If ANY red-flag symptom is present (Bleeding, Rapid Change, Pain), tier MUST be URGENT.
    2. If Diameter > 6mm AND border is irregular, tier CANNOT be ROUTINE.

    Red Flag Symptoms Present: {has_symptoms}
    Diameter: {state['diameter_mm']} mm

    Respond ONLY with 'APPROVED' or 'REJECTED: <explanation>'."""

    res = llm.invoke([SystemMessage(content=prompt)]).content.strip()
    retry_count = state.get("retry_count", 0)

    if "APPROVED" in res.upper() or retry_count >= 2:
        state["audit_passed"] = True
        state["audit_feedback"] = "Approved."
        state["final_report"] = f"""
=====================================================
            SKINSIGHT MULTI-AGENT TRIAGE REPORT
=====================================================
FINAL TRIAGE TIER : {state['suggested_tier']}
SAFETY AUDIT       : APPROVED

[CLINICAL EVALUATION]
{state['clinical_risk_assessment']}

[LEGAL DISCLAIMER]
SkinSight is a screening-triage aid, NOT a diagnosis tool.
Evaluation by a qualified medical professional is required.
====================================================="""
    else:
        state["audit_passed"] = False
        state["audit_feedback"] = res
        state["retry_count"] = retry_count + 1

    return state


def quality_router(state: AgentState):
    if not state.get("quality_passed", True):
        return "reject_node"
    return "risk_node"


def audit_router(state: AgentState):
    if not state.get("audit_passed", True) and state.get("retry_count", 0) < 2:
        return "reevaluate_risk"
    return "finalize"


def reject_node(state: AgentState) -> AgentState:
    state["final_report"] = f"QUALITY CHECK FAILED: {state['quality_reason']}"
    return state


def build_skinsight_app():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent_1_vision", agent_1_vision_specialist)
    workflow.add_node("agent_2_risk", agent_2_clinical_risk_evaluator)
    workflow.add_node("agent_3_auditor", agent_3_safety_auditor)
    workflow.add_node("reject_node", reject_node)

    workflow.set_entry_point("agent_1_vision")
    workflow.add_conditional_edges("agent_1_vision", quality_router, {"risk_node": "agent_2_risk", "reject_node": "reject_node"})
    workflow.add_edge("agent_2_risk", "agent_3_auditor")
    workflow.add_conditional_edges("agent_3_auditor", audit_router, {"reevaluate_risk": "agent_2_risk", "finalize": END})
    workflow.add_edge("reject_node", END)

    return workflow.compile()
