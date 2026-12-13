"""Unit tests for Phase 3: model evaluation, explainability, anomaly detection, and persistence."""

from __future__ import annotations

import pandas as pd
import pytest

from src.anomaly.detector import (
    fit_anomaly_detector,
    score_anomalies,
    summarize_anomalies_vs_failures,
)
from src.config import MODELS_DIR, RAW_DATASET_PATH
from src.data.loader import load_ai4i_dataset
from src.evaluation.metrics import categorize_risk, evaluate_predictions
from src.models.predictor import predict_single_machine, score_dataset_batch
from src.models.registry import load_model_artifacts
from src.preprocessing.pipeline import MODEL_INPUT_COLUMNS


def test_evaluate_predictions_metrics_and_confusion_matrix() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_prob = [0.1, 0.6, 0.8, 0.4]
    res = evaluate_predictions(y_true, y_prob, threshold=0.5)
    assert res["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["f1"] == pytest.approx(0.5)
    assert 0.0 <= res["roc_auc"] <= 1.0
    assert 0.0 <= res["pr_auc"] <= 1.0


def test_categorize_risk_tiers() -> None:
    assert categorize_risk(0.8, high_threshold=0.35) == "High"
    assert categorize_risk(0.25, high_threshold=0.35) == "Medium"
    assert categorize_risk(0.05, high_threshold=0.35) == "Low"


def test_anomaly_detector_scores_and_distinguishes_outliers() -> None:
    import numpy as np

    rng = np.random.default_rng(42)
    normal = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], size=80),
            "Air temperature [K]": rng.normal(300.0, 1.0, size=80),
            "Process temperature [K]": rng.normal(310.0, 0.8, size=80),
            "Rotational speed [rpm]": rng.normal(1500.0, 40.0, size=80),
            "Torque [Nm]": rng.normal(40.0, 3.0, size=80),
            "Tool wear [min]": rng.uniform(20.0, 160.0, size=80),
        }
    )
    detector = fit_anomaly_detector(normal, contamination=0.05)

    test_df = pd.concat(
        [
            normal.iloc[[0]],
            pd.DataFrame(
                {
                    "Type": ["L"],
                    "Air temperature [K]": [320.0],
                    "Process temperature [K]": [311.0],
                    "Rotational speed [rpm]": [2900],
                    "Torque [Nm]": [90.0],
                    "Tool wear [min]": [300],
                }
            ),
        ],
        ignore_index=True,
    )
    scored = score_anomalies(detector, test_df)
    assert len(scored) == 2
    assert scored.loc[1, "anomaly_score"] > scored.loc[0, "anomaly_score"]
    assert bool(scored.loc[1, "is_anomaly"]) is True

    summary = summarize_anomalies_vs_failures(scored, pd.Series([0, 0]))
    assert summary["anomalies_flagged"] == 1
    assert summary["anomalies_without_failure"] == 1
    assert "NOT a confirmed failure" in summary["note"]


def test_persisted_artifacts_and_inference_consistency() -> None:
    failure_path = MODELS_DIR / "failure_model.joblib"
    if not failure_path.exists() or not RAW_DATASET_PATH.exists():
        pytest.skip("Saved model artifacts or dataset not present.")

    failure_pipe, anomaly_pipe, artifacts = load_model_artifacts(MODELS_DIR)
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)

    # Single-machine prediction matches batch prediction
    sample_row = df.iloc[[50]]
    single_res = predict_single_machine(sample_row, failure_pipe, anomaly_pipe, artifacts)
    batch_res = score_dataset_batch(
        sample_row,
        failure_pipe,
        anomaly_pipe,
        threshold=artifacts["selected_model"]["operating_threshold"],
    )

    assert single_res["failure_probability"] == pytest.approx(
        float(batch_res.iloc[0]["predicted_failure_prob"]), abs=1e-4
    )
    assert single_res["anomaly"]["is_anomaly"] == bool(batch_res.iloc[0]["is_anomaly"])
    assert len(single_res["top_contributing_features"]) == len(MODEL_INPUT_COLUMNS)
    assert len(artifacts["permutation_importance"]) == 12
