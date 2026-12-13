"""End-to-end training, evaluation, anomaly fitting, and artifact export script."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.anomaly.detector import (
    ANOMALY_DISCLAIMER,
    fit_anomaly_detector,
    score_anomalies,
    summarize_anomalies_vs_failures,
)
from src.config import (
    CATEGORICAL_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    RANDOM_STATE,
    RAW_DATASET_PATH,
)
from src.data.eda import compute_eda_summary
from src.data.loader import load_ai4i_dataset
from src.evaluation.explainability import (
    MODEL_LIMITATIONS,
    compute_global_permutation_importance,
)
from src.evaluation.metrics import (
    FALSE_POSITIVE_NEGATIVE_CONTEXT,
    evaluate_models_on_test,
    select_operating_threshold_via_cv,
)
from src.logging_config import get_logger
from src.models.registry import save_model_artifacts
from src.models.trainer import cross_validate_models, train_all_models
from src.preprocessing.pipeline import extract_features_and_target, split_dataset

logger = get_logger(__name__)


def _compute_training_baselines(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute training-set medians, modes, means, and stds for local explanations."""
    medians: dict[str, Any] = {}
    stats: dict[str, dict[str, float]] = {}

    for col in NUMERIC_SENSOR_COLUMNS:
        series = pd.to_numeric(X_train[col], errors="coerce")
        medians[col] = float(series.median())
        stats[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
        }

    for col in CATEGORICAL_COLUMNS:
        medians[col] = str(X_train[col].mode().iloc[0])

    return {"medians": medians, "stats": stats}


def select_best_model_name(
    test_summary_default: pd.DataFrame,
    test_summary_tuned: pd.DataFrame,
) -> tuple[str, str]:
    """Select final model based on experimental PR-AUC, recall, and F1 evidence."""
    # Evaluate primarily by PR-AUC (threshold-free imbalanced metric) and recall/F1 at tuned threshold
    merged = test_summary_default[["model", "pr_auc", "roc_auc"]].merge(
        test_summary_tuned[["model", "threshold", "precision", "recall", "f1"]],
        on="model",
    )
    # Score balancing PR-AUC and recall at operating threshold
    merged = merged.sort_values(by=["pr_auc", "recall", "f1"], ascending=False).reset_index(
        drop=True
    )
    winner = str(merged.iloc[0]["model"])
    row = merged.iloc[0]
    rationale = (
        f"Selected '{winner}' based on held-out test evidence: highest PR-AUC "
        f"({row['pr_auc']:.4f}), ROC-AUC ({row['roc_auc']:.4f}), with tuned-threshold "
        f"({row['threshold']:.2f}) Recall={row['recall']:.4f}, Precision={row['precision']:.4f}, "
        f"and F1={row['f1']:.4f}."
    )
    return winner, rationale


def run_training_pipeline() -> dict[str, Any]:
    """Execute full ML & anomaly training, evaluation, explainability, and persistence."""
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=True)
    eda_summary = compute_eda_summary(df)
    X, y = extract_features_and_target(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=RANDOM_STATE)

    # 1. Stratified CV on training set
    cv_summary_df = cross_validate_models(X_train, y_train, n_splits=5, random_state=RANDOM_STATE)

    # 2. Fit candidate pipelines on X_train
    fitted_models = train_all_models(X_train, y_train, random_state=RANDOM_STATE)

    # 3. Select recall-prioritized threshold for each model via out-of-fold CV on X_train
    threshold_analysis: dict[str, Any] = {}
    tuned_rows: list[dict[str, Any]] = []
    for name, pipe in fitted_models.items():
        thr_info = select_operating_threshold_via_cv(
            pipe, X_train, y_train, min_precision=0.70, random_state=RANDOM_STATE
        )
        threshold_analysis[name] = thr_info
        # Evaluate on X_test at this CV-selected threshold
        single_summary, single_detail = evaluate_models_on_test(
            {name: pipe}, X_test, y_test, threshold=thr_info["selected_threshold"]
        )
        tuned_rows.append(single_summary.iloc[0].to_dict())
        threshold_analysis[name]["test_metrics_at_selected"] = single_detail[name]

    test_summary_default, detailed_test_default = evaluate_models_on_test(
        fitted_models, X_test, y_test, threshold=0.50
    )
    test_summary_tuned = pd.DataFrame(tuned_rows).sort_values(
        by=["pr_auc", "recall", "f1"], ascending=False
    ).reset_index(drop=True)

    # 4. Select final model based on held-out test experimental evidence
    best_model_name, selection_rationale = select_best_model_name(
        test_summary_default, test_summary_tuned
    )
    selected_pipeline = fitted_models[best_model_name]
    selected_threshold = float(threshold_analysis[best_model_name]["selected_threshold"])

    # 5. Global permutation feature importance for selected model on X_test
    perm_importance_df = compute_global_permutation_importance(
        selected_pipeline, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE
    )

    # 6. Isolation Forest anomaly detection
    anomaly_pipeline = fit_anomaly_detector(X_train, contamination=0.05, random_state=RANDOM_STATE)
    test_anomaly_scores = score_anomalies(anomaly_pipeline, X_test)
    anomaly_test_summary = summarize_anomalies_vs_failures(test_anomaly_scores, y_test)
    full_anomaly_scores = score_anomalies(anomaly_pipeline, X)
    anomaly_full_summary = summarize_anomalies_vs_failures(full_anomaly_scores, y)

    # 7. Training baselines for local explanations
    baselines = _compute_training_baselines(X_train)

    artifacts: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "AI4I 2020 Predictive Maintenance Dataset (Synthetic)",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positives": int(y_train.sum()),
            "test_positives": int(y_test.sum()),
            "eda_summary": eda_summary,
        },
        "cv_comparison": cv_summary_df.round(4).to_dict(orient="records"),
        "test_comparison_default_0_50": test_summary_default.to_dict(orient="records"),
        "test_comparison_tuned_threshold": test_summary_tuned.to_dict(orient="records"),
        "detailed_test_default": detailed_test_default,
        "threshold_analysis": threshold_analysis,
        "selected_model": {
            "name": best_model_name,
            "operating_threshold": selected_threshold,
            "rationale": selection_rationale,
            "fp_fn_context": FALSE_POSITIVE_NEGATIVE_CONTEXT,
        },
        "permutation_importance": perm_importance_df.round(6).to_dict(orient="records"),
        "model_limitations": MODEL_LIMITATIONS,
        "anomaly_summary": {
            "contamination": 0.05,
            "test_set": anomaly_test_summary,
            "full_dataset": anomaly_full_summary,
            "disclaimer": ANOMALY_DISCLAIMER,
        },
        "training_baselines": baselines,
    }

    save_model_artifacts(selected_pipeline, anomaly_pipeline, artifacts)
    return artifacts


if __name__ == "__main__":
    results = run_training_pipeline()
    logger.info("Training pipeline complete. %s", results["selected_model"]["rationale"])
