"""Model evaluation, threshold analysis, and maintenance cost framing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE

FALSE_POSITIVE_NEGATIVE_CONTEXT: str = (
    "In manufacturing predictive maintenance, False Negatives (missed failures) carry "
    "high operational cost: an unpredicted breakdown can cause unplanned line downtime, "
    "secondary mechanical damage, scrap, and safety risks. False Positives (false alarms) "
    "incur planned inspection labor and brief scheduled checks, which are typically far less "
    "costly than unexpected breakdowns—though excessive false alarms cause alert fatigue. "
    "Consequently, evaluation prioritizes Recall and PR-AUC alongside Precision."
)


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalanced classification metrics at a given probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    report_dict = classification_report(
        y_true_arr, y_pred, labels=[0, 1], output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true_arr, y_pred, labels=[0, 1], zero_division=0
    )

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def evaluate_models_on_test(
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate all fitted pipelines on the held-out test set."""
    summary_rows: list[dict[str, Any]] = []
    detailed_reports: dict[str, dict[str, Any]] = {}

    for name, pipeline in fitted_models.items():
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob, threshold=threshold)
        detailed_reports[name] = metrics
        cm = metrics["confusion_matrix"]
        summary_rows.append(
            {
                "model": name,
                "threshold": metrics["threshold"],
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "roc_auc": round(metrics["roc_auc"], 4),
                "pr_auc": round(metrics["pr_auc"], 4),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by=["pr_auc", "recall", "f1"], ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, detailed_reports


def select_operating_threshold_via_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    min_precision: float = 0.70,
    candidate_thresholds: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60),
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Choose a recall-oriented decision threshold using out-of-fold CV on X_train only.

    Keeping threshold selection strictly inside the training folds avoids leakage into
    the held-out test evaluation.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    sweep: list[dict[str, Any]] = []
    for thr in candidate_thresholds:
        m = evaluate_predictions(y_train, oof_probs, threshold=thr)
        sweep.append(
            {
                "threshold": float(thr),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
            }
        )

    # Prefer highest recall among thresholds satisfying min_precision; fallback to best F1.
    feasible = [row for row in sweep if row["precision"] >= min_precision]
    if feasible:
        best = max(feasible, key=lambda r: (r["recall"], r["f1"]))
    else:
        best = max(sweep, key=lambda r: (r["f1"], r["recall"]))

    return {
        "selected_threshold": float(best["threshold"]),
        "min_precision_constraint": float(min_precision),
        "cv_metrics_at_selected": best,
        "threshold_sweep_cv": sweep,
    }


def categorize_risk(probability: float, high_threshold: float) -> str:
    """Map predicted failure probability to an interpretable engineering risk tier."""
    medium_threshold = max(0.10, round(high_threshold * 0.5, 2))
    if probability >= high_threshold:
        return "High"
    if probability >= medium_threshold:
        return "Medium"
    return "Low"
