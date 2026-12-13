"""Unsupervised anomaly detection using Isolation Forest.

Important distinction:
An anomaly indicates unusual sensor operating behaviour relative to historical
training baselines. It does NOT automatically confirm or guarantee machine failure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.logging_config import get_logger
from src.preprocessing.pipeline import build_preprocessor

logger = get_logger(__name__)

ANOMALY_DISCLAIMER: str = (
    "An anomaly flag indicates statistically unusual multi-sensor operating behaviour "
    "compared with historical training data. It is NOT a confirmed failure and does not "
    "automatically mean the machine will fail; conversely, failures can occur without "
    "triggering an anomaly flag."
)


def build_anomaly_pipeline(
    contamination: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create a reusable preprocessing + IsolationForest pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=250,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_anomaly_detector(
    X_train: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit the unsupervised Isolation Forest pipeline on training sensor inputs."""
    pipeline = build_anomaly_pipeline(
        contamination=contamination, random_state=random_state
    )
    logger.info(
        "Fitting IsolationForest (contamination=%.3f) on %d training records...",
        contamination,
        len(X_train),
    )
    pipeline.fit(X_train)
    return pipeline


def score_anomalies(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Score records for sensor anomalies without assuming failure.

    Returns a DataFrame with:
    - `decision_score`: raw IsolationForest decision_function (<= 0 indicates anomaly)
    - `anomaly_score`: negated decision_function (higher = more unusual behaviour)
    - `is_anomaly`: boolean flag (True when IsolationForest predicts -1)
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    iso_forest: IsolationForest = pipeline.named_steps["isolation_forest"]

    X_transformed = preprocessor.transform(X)
    raw_pred = iso_forest.predict(X_transformed)
    decision_scores = iso_forest.decision_function(X_transformed)

    return pd.DataFrame(
        {
            "decision_score": np.round(decision_scores, 6),
            "anomaly_score": np.round(-decision_scores, 6),
            "is_anomaly": raw_pred == -1,
        },
        index=X.index,
    )


def summarize_anomalies_vs_failures(
    anomaly_df: pd.DataFrame,
    y_true: pd.Series,
) -> dict[str, Any]:
    """Compare Isolation Forest anomaly flags against ground-truth failure labels."""
    y_arr = np.asarray(y_true, dtype=int)
    flagged = anomaly_df["is_anomaly"].to_numpy(dtype=bool)

    total = len(y_arr)
    n_anomalies = int(flagged.sum())
    n_failures = int(y_arr.sum())
    anomaly_and_failure = int((flagged & (y_arr == 1)).sum())
    anomaly_no_failure = int((flagged & (y_arr == 0)).sum())
    normal_and_failure = int((~flagged & (y_arr == 1)).sum())

    return {
        "total_records": total,
        "anomalies_flagged": n_anomalies,
        "anomaly_rate": round(n_anomalies / total, 4) if total else 0.0,
        "actual_failures": n_failures,
        "anomalies_with_confirmed_failure": anomaly_and_failure,
        "anomalies_without_failure": anomaly_no_failure,
        "failures_not_flagged_as_anomaly": normal_and_failure,
        "precision_of_anomaly_flag_for_failure": (
            round(anomaly_and_failure / n_anomalies, 4) if n_anomalies else 0.0
        ),
        "note": ANOMALY_DISCLAIMER,
    }
