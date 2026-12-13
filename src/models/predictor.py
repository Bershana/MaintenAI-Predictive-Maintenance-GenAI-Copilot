"""Inference helpers combining the saved ML pipeline, anomaly detector, and explainability."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.anomaly.detector import ANOMALY_DISCLAIMER, score_anomalies
from src.evaluation.explainability import (
    MODEL_LIMITATIONS,
    compute_local_feature_contributions,
)
from src.evaluation.metrics import categorize_risk
from src.preprocessing.pipeline import MODEL_INPUT_COLUMNS


def predict_single_machine(
    record_df: pd.DataFrame,
    failure_pipeline: Pipeline,
    anomaly_pipeline: Pipeline,
    evaluation_artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Run risk prediction, anomaly detection, and local explanation for one machine."""
    if len(record_df) != 1:
        raise ValueError("predict_single_machine expects a single-row DataFrame.")

    X_row = record_df[list(MODEL_INPUT_COLUMNS)].copy()
    prob = float(failure_pipeline.predict_proba(X_row)[:, 1][0])

    threshold = float(evaluation_artifacts["selected_model"]["operating_threshold"])
    risk_category = categorize_risk(prob, high_threshold=threshold)
    predicted_flag = prob >= threshold

    anomaly_res = score_anomalies(anomaly_pipeline, X_row).iloc[0]

    baselines = evaluation_artifacts["training_baselines"]
    contributions = compute_local_feature_contributions(
        failure_pipeline,
        X_row,
        baseline_medians=baselines["medians"],
        baseline_stats=baselines["stats"],
    )

    machine_id = (
        str(record_df.iloc[0]["Product ID"])
        if "Product ID" in record_df.columns
        else "Unknown"
    )
    udi = int(record_df.iloc[0]["UDI"]) if "UDI" in record_df.columns else None

    return {
        "udi": udi,
        "machine_id": machine_id,
        "sensor_readings": X_row.iloc[0].to_dict(),
        "failure_probability": round(prob, 4),
        "operating_threshold": threshold,
        "predicted_high_risk_flag": bool(predicted_flag),
        "risk_category": risk_category,
        "prediction_label": (
            f"Model Risk Estimate: {risk_category} ({prob:.1%} failure probability)"
        ),
        "anomaly": {
            "is_anomaly": bool(anomaly_res["is_anomaly"]),
            "anomaly_score": float(anomaly_res["anomaly_score"]),
            "decision_score": float(anomaly_res["decision_score"]),
            "disclaimer": ANOMALY_DISCLAIMER,
        },
        "top_contributing_features": contributions[:6],
        "all_feature_contributions": contributions,
        "model_name": evaluation_artifacts["selected_model"]["name"],
        "model_limitations": MODEL_LIMITATIONS,
    }


def score_dataset_batch(
    df: pd.DataFrame,
    failure_pipeline: Pipeline,
    anomaly_pipeline: Pipeline,
    threshold: float,
) -> pd.DataFrame:
    """Compute batch failure probabilities, risk categories, and anomaly flags."""
    X = df[list(MODEL_INPUT_COLUMNS)].copy()
    probs = failure_pipeline.predict_proba(X)[:, 1]
    anomaly_df = score_anomalies(anomaly_pipeline, X)

    result = df.copy()
    result["predicted_failure_prob"] = probs.round(4)
    result["predicted_high_risk"] = probs >= threshold
    result["risk_category"] = [
        categorize_risk(float(p), high_threshold=threshold) for p in probs
    ]
    result["anomaly_score"] = anomaly_df["anomaly_score"].values
    result["is_anomaly"] = anomaly_df["is_anomaly"].values
    return result
