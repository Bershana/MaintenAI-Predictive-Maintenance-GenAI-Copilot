"""Structured maintenance investigation report generator (Markdown & JSON)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from src.llm.client import BaseLLMClient, create_llm_client
from src.llm.prompts import COPILOT_SYSTEM_PROMPT, build_copilot_user_prompt
from src.rag.retriever import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    format_citation_label,
    retrieve_evidence,
)
from src.rag.vector_store import FaissVectorStore


def _build_report_retrieval_query(prediction: dict[str, Any]) -> str:
    top_feats = [
        f["feature"] for f in prediction.get("top_contributing_features", [])[:3]
    ]
    anomaly_term = "anomaly triage" if prediction["anomaly"]["is_anomaly"] else "triage"
    return (
        f"maintenance inspection checks for {' '.join(top_feats)} "
        f"{prediction['risk_category']} risk {anomaly_term}"
    ).strip()


def _extract_checks_from_chunks(chunks: list[dict[str, Any]]) -> list[str]:
    """Extract bulleted inspection lines verbatim from retrieved documentation chunks."""
    if not chunks:
        return [
            "No supporting maintenance documentation chunks met the similarity threshold; "
            "consult OEM equipment manuals and site engineering procedures before inspection."
        ]

    checks: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        citation = format_citation_label(chunk)
        for line in chunk["text"].splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                item = re.sub(r"\s+", " ", stripped[2:].strip())
                entry = f"{item} [{citation}]"
                if entry not in seen:
                    seen.add(entry)
                    checks.append(entry)

    if not checks:
        for chunk in chunks:
            citation = format_citation_label(chunk)
            checks.append(f"Review retrieved guidance in [{citation}].")
    return checks[:8]


def generate_structured_report(
    machine_prediction: dict[str, Any],
    vector_store: FaissVectorStore,
    use_llm: bool = True,
    llm_client: BaseLLMClient | None = None,
    preferred_provider: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, Any]:
    """Generate a structured, evidence-grounded maintenance investigation report."""
    query = _build_report_retrieval_query(machine_prediction)
    retrieval = retrieve_evidence(
        query=query,
        store=vector_store,
        top_k=top_k,
        min_score=min_score,
    )

    retrieved_docs = [
        {
            "citation": format_citation_label(hit),
            "source": hit["source"],
            "section": hit["section"],
            "page": hit["page"],
            "score": hit["score"],
            "is_illustrative": hit["is_illustrative"],
            "excerpt": hit["text"],
        }
        for hit in retrieval["results"]
    ]

    llm_narrative: str | None = None
    llm_meta: dict[str, str] | None = None
    if use_llm:
        client = llm_client or create_llm_client(preferred_provider)
        prompt = build_copilot_user_prompt(
            question=(
                "Draft concise, evidence-grounded suggested investigation checks and a brief "
                "engineering summary for this machine. Explicitly distinguish the ML risk estimate "
                "and anomaly flag from a confirmed failure, cite retrieved sections verbatim, and "
                "note evidence limitations."
            ),
            machine_prediction=machine_prediction,
            retrieval_result=retrieval,
        )
        llm_narrative = client.generate(
            system_prompt=COPILOT_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.2,
        )
        llm_meta = {"provider": client.provider_name, "model": client.model_name}

    limitations = list(machine_prediction.get("model_limitations", []))
    if any(d["is_illustrative"] for d in retrieved_docs):
        limitations.append(
            "Retrieved maintenance checks come from illustrative/synthetic reference documents, "
            "not manufacturer-approved OEM manuals."
        )
    if not retrieval["has_relevant_evidence"]:
        limitations.append(retrieval["note"])

    return {
        "report_title": "MaintenAI — Predictive Maintenance Investigation Report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "machine_identifier": {
            "product_id": machine_prediction["machine_id"],
            "udi": machine_prediction.get("udi"),
            "machine_type": machine_prediction["sensor_readings"].get("Type"),
        },
        "risk_assessment_model_estimate": {
            "model_name": machine_prediction["model_name"],
            "predicted_failure_probability": machine_prediction["failure_probability"],
            "operating_threshold": machine_prediction["operating_threshold"],
            "risk_category": machine_prediction["risk_category"],
            "flagged_high_risk": machine_prediction["predicted_high_risk_flag"],
            "note": "Model risk estimate only; not a confirmed failure.",
        },
        "sensor_readings": machine_prediction["sensor_readings"],
        "contributing_sensor_features": machine_prediction["top_contributing_features"],
        "anomaly_findings": machine_prediction["anomaly"],
        "retrieved_supporting_documentation": retrieved_docs,
        "suggested_investigation_checks": _extract_checks_from_chunks(retrieval["results"]),
        "llm_investigation_summary": llm_narrative,
        "llm_metadata": llm_meta,
        "evidence_limitations": limitations,
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    """Format a structured maintenance report dictionary as clean Markdown."""
    ident = report["machine_identifier"]
    risk = report["risk_assessment_model_estimate"]
    anomaly = report["anomaly_findings"]

    lines: list[str] = [
        f"# {report['report_title']}",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Machine Identifier**: `{ident['product_id']}` (UDI: `{ident['udi']}`, Type: `{ident['machine_type']}`)",
        f"- **Predicted Failure Probability (Model Estimate)**: **{risk['predicted_failure_probability']:.2%}** (Operating Threshold: `{risk['operating_threshold']:.2f}`)",
        f"- **Risk Category (Model Estimate)**: **{risk['risk_category']}**",
        f"- **ML Model**: `{risk['model_name']}`",
        "",
        "> **Engineering Notice**: All ML failure probabilities and anomaly flags are decision-support estimates for qualified engineers, not confirmed failure diagnoses.",
        "",
        "## 1. Observed Sensor Readings",
        "",
        "| Sensor / Attribute | Value |",
        "| :--- | :--- |",
    ]
    for key, val in report["sensor_readings"].items():
        lines.append(f"| {key} | {val} |")

    lines.extend(
        [
            "",
            "## 2. Important Contributing Sensor Features (Model Sensitivity)",
            "",
            "| Feature | Observed | Training Baseline | Z-Score | Probability Impact |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for feat in report["contributing_sensor_features"]:
        z_str = f"{feat['z_score']:+.2f}" if feat["z_score"] is not None else "N/A"
        lines.append(
            f"| {feat['feature']} | {feat['observed_value']} | {feat['baseline_value']} | "
            f"{z_str} | {feat['probability_impact']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Anomaly Detection Findings (Isolation Forest)",
            "",
            f"- **Anomaly Flagged**: `{anomaly['is_anomaly']}`",
            f"- **Anomaly Score** (higher = more unusual): `{anomaly['anomaly_score']:.4f}`",
            f"- **Decision Score**: `{anomaly['decision_score']:.4f}`",
            f"- **Interpretation**: {anomaly['disclaimer']}",
            "",
            "## 4. Retrieved Supporting Documentation",
            "",
        ]
    )

    docs = report["retrieved_supporting_documentation"]
    if not docs:
        lines.append("_No supporting documentation chunks met the relevance threshold._")
    else:
        for idx, doc in enumerate(docs, start=1):
            lines.append(f"### {idx}. {doc['citation']} (similarity: `{doc['score']:.4f}`)")
            lines.append("")
            lines.append(doc["excerpt"])
            lines.append("")

    lines.extend(["## 5. Suggested Investigation Checks", ""])
    for check in report["suggested_investigation_checks"]:
        lines.append(f"- {check}")

    if report.get("llm_investigation_summary"):
        meta = report.get("llm_metadata") or {}
        lines.extend(
            [
                "",
                f"## 6. AI Copilot Investigation Summary ({meta.get('provider', 'llm')} / `{meta.get('model', '')}`)",
                "",
                report["llm_investigation_summary"],
            ]
        )

    lines.extend(["", "## 7. Evidence & Model Limitations", ""])
    for lim in report["evidence_limitations"]:
        lines.append(f"- {lim}")

    lines.append("")
    return "\n".join(lines)


def render_report_json(report: dict[str, Any]) -> str:
    """Serialize the structured maintenance report as formatted JSON."""
    return json.dumps(report, indent=2)
