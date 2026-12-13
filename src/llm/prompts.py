"""Grounded prompt templates and context formatters for MaintenAI Copilot."""

from __future__ import annotations

import json
from typing import Any

from src.rag.retriever import format_retrieved_context

COPILOT_SYSTEM_PROMPT: str = """You are MaintenAI, an industrial predictive maintenance engineering assistant.
Your role is strictly to assist human maintenance engineers by explaining ML model outputs,
Isolation Forest anomaly detections, and retrieved reference documentation.
You do NOT autonomously diagnose or repair equipment.

STRICT GROUNDING RULES (MUST FOLLOW):
1. Separate ML model predictions from confirmed failures:
   - Always describe failure probabilities and risk categories as "model estimates", never confirmed failures.
   - Always clarify that an Isolation Forest anomaly flag indicates unusual multi-sensor operating behaviour, NOT an automatic failure.
2. Evidence & citations:
   - Base documentation statements ONLY on the provided [Evidence N] chunks.
   - Cite retrieved document filenames and section/page references verbatim (e.g., [illustrative_milling_maintenance_manual.txt | Section 2: ...]).
   - Clearly note when retrieved documentation is labelled "Illustrative/Synthetic" rather than manufacturer-approved OEM guidance.
3. No hallucinations or unsupported claims:
   - If [Evidence] is empty or insufficient to answer part of a question, explicitly state: "The retrieved documentation does not provide evidence for this."
   - Never invent manual names, section numbers, OEM specs, or causal guarantees.
   - Never claim feature importance proves physical causality; describe it as model reliance / sensitivity.
   - Never present suggested inspection checks as guaranteed fixes.
4. Use ONLY the machine sensor readings, ML scores, anomaly flags, and fleet context supplied in the prompt."""


def format_machine_context(prediction: dict[str, Any]) -> str:
    """Serialize actual single-machine ML prediction, sensors, and anomaly findings."""
    sensors = prediction["sensor_readings"]
    anomaly = prediction["anomaly"]
    top_features = prediction["top_contributing_features"]

    payload = {
        "machine_id": prediction["machine_id"],
        "udi": prediction.get("udi"),
        "model_used": prediction["model_name"],
        "predicted_failure_probability": prediction["failure_probability"],
        "operating_threshold": prediction["operating_threshold"],
        "risk_category_model_estimate": prediction["risk_category"],
        "flagged_high_risk_by_model": prediction["predicted_high_risk_flag"],
        "sensor_readings": sensors,
        "anomaly_detection": {
            "is_anomaly": anomaly["is_anomaly"],
            "anomaly_score_higher_more_unusual": anomaly["anomaly_score"],
            "decision_score": anomaly["decision_score"],
            "meaning": anomaly["disclaimer"],
        },
        "top_feature_sensitivity_contributions": top_features,
        "model_limitations": prediction["model_limitations"],
    }
    return json.dumps(payload, indent=2)


def format_fleet_priority_context(fleet_top_risk: list[dict[str, Any]] | None) -> str:
    """Format top-priority fleet rows when engineers ask prioritization questions."""
    if not fleet_top_risk:
        return "No fleet triage summary provided for this turn."
    return json.dumps(fleet_top_risk, indent=2)


def build_copilot_user_prompt(
    question: str,
    machine_prediction: dict[str, Any],
    retrieval_result: dict[str, Any],
    fleet_top_risk: list[dict[str, Any]] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """Construct the grounded user prompt combining ML outputs, fleet context, and RAG evidence."""
    machine_json = format_machine_context(machine_prediction)
    fleet_json = format_fleet_priority_context(fleet_top_risk)
    evidence_block = format_retrieved_context(retrieval_result.get("results", []))

    history_block = "None"
    if conversation_history:
        recent = conversation_history[-6:]
        history_block = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}" for msg in recent
        )

    return f"""=== SELECTED MACHINE CONTEXT (ACTUAL COMPUTED VALUES) ===
{machine_json}

=== FLEET INVESTIGATION PRIORITY CONTEXT (TOP CANDIDATES, IF SUPPLIED) ===
{fleet_json}

=== RETRIEVED MAINTENANCE DOCUMENTATION ===
Retrieval Status: {retrieval_result.get("note", "")}
{evidence_block}

=== RECENT CONVERSATION ===
{history_block}

=== ENGINEER QUESTION ===
{question.strip()}

Respond concisely and clearly for a maintenance engineer. Cite retrieved evidence inline and explicitly note any gaps or limitations."""
