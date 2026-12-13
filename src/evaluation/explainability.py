"""Model explainability: global permutation importance and local sensitivity analysis.

Important: Feature importance and single-record perturbations show which sensor
inputs the trained ML model relies upon most strongly. They do NOT establish
physical causality.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.preprocessing.pipeline import get_transformed_feature_names

MODEL_LIMITATIONS: list[str] = [
    "AI4I 2020 is a synthetic benchmark dataset; sensor thresholds may differ from real factory equipment.",
    "Permutation importance and local sensitivity quantify model reliance, not physical root-cause causality.",
    "Engineered features (e.g., power_w and torque_speed_ratio) are correlated with raw sensors (Torque, RPM), so importance can split across correlated features.",
    "Predicted failure probabilities are statistical estimates from historical patterns, not deterministic failure guarantees.",
    "Post-failure diagnostic flags (TWF, HDF, PWF, OSF, RNF) are excluded during training and inference, so the model does not classify specific failure subtypes.",
]


def compute_global_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 15,
    scoring: str = "average_precision",
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute permutation importance on transformed features (raw + engineered).

    Evaluates the fitted classifier on preprocessed held-out test features so both
    raw sensor readings and engineered physical features are directly ranked.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_test_transformed = preprocessor.transform(X_test)
    feature_names = get_transformed_feature_names(preprocessor)

    result = permutation_importance(
        classifier,
        X_test_transformed,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    importance_df = importance_df.sort_values(
        by="importance_mean", ascending=False
    ).reset_index(drop=True)
    return importance_df


def compute_local_feature_contributions(
    pipeline: Pipeline,
    record_df: pd.DataFrame,
    baseline_medians: dict[str, Any],
    baseline_stats: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Estimate single-machine feature influence via baseline-substitution sensitivity.

    For each raw input feature, measures how the predicted failure probability changes
    when that single feature is replaced by its training-set baseline (median/mode),
    holding other inputs constant. Positive `probability_impact` means the machine's
    observed value increases predicted risk relative to the typical machine baseline.
    """
    if len(record_df) != 1:
        raise ValueError("Local explanation requires a single-row DataFrame.")

    base_prob = float(pipeline.predict_proba(record_df)[:, 1][0])
    contributions: list[dict[str, Any]] = []

    for col in record_df.columns:
        observed_val = record_df.iloc[0][col]
        baseline_val = baseline_medians.get(col)
        if baseline_val is None:
            continue

        perturbed = record_df.copy()
        perturbed.iloc[0, perturbed.columns.get_loc(col)] = baseline_val
        perturbed_prob = float(pipeline.predict_proba(perturbed)[:, 1][0])
        prob_impact = base_prob - perturbed_prob

        z_score: float | None = None
        if col in baseline_stats and baseline_stats[col].get("std", 0.0) > 0:
            z_score = (float(observed_val) - baseline_stats[col]["mean"]) / baseline_stats[col]["std"]

        contributions.append(
            {
                "feature": col,
                "observed_value": observed_val if isinstance(observed_val, str) else round(float(observed_val), 4),
                "baseline_value": baseline_val if isinstance(baseline_val, str) else round(float(baseline_val), 4),
                "z_score": round(z_score, 2) if z_score is not None else None,
                "probability_impact": round(prob_impact, 4),
                "abs_impact": round(abs(prob_impact), 4),
            }
        )

    contributions.sort(key=lambda item: item["abs_impact"], reverse=True)
    return contributions
