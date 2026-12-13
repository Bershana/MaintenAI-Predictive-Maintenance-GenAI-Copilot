"""Exploratory Data Analysis (EDA) utilities for the AI4I 2020 dataset.

Note: AI4I 2020 is a synthetic dataset. Failure-mode columns (TWF, HDF, PWF, OSF, RNF)
are inspected here strictly to understand failure modes in historical data; they are
excluded from all predictive modeling pipelines to prevent data leakage.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    TARGET_COLUMN,
)


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured EDA statistics on the AI4I 2020 dataset."""
    total = len(df)
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    failures = int(target_counts.get(1, 0))
    non_failures = int(target_counts.get(0, 0))

    # Sensor summary overall and split by target class
    sensor_stats_overall = (
        df[list(NUMERIC_SENSOR_COLUMNS)]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .round(4)
        .to_dict()
    )

    sensor_means_by_failure = (
        df.groupby(TARGET_COLUMN)[list(NUMERIC_SENSOR_COLUMNS)]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )

    # Machine type distribution and failure rate per type
    type_summary = (
        df.groupby(list(CATEGORICAL_COLUMNS), observed=False)
        .agg(
            count=(TARGET_COLUMN, "count"),
            failures=(TARGET_COLUMN, "sum"),
            failure_rate=(TARGET_COLUMN, "mean"),
        )
        .round(4)
        .to_dict(orient="index")
    )

    # Failure-mode breakdown (EDA ONLY — never used as predictive features)
    failure_mode_counts = {col: int(df[col].sum()) for col in LEAKAGE_COLUMNS}
    leakage_sum = df[list(LEAKAGE_COLUMNS)].sum(axis=1)
    failures_without_mode_flag = int(((df[TARGET_COLUMN] == 1) & (leakage_sum == 0)).sum())
    non_failures_with_mode_flag = int(((df[TARGET_COLUMN] == 0) & (leakage_sum > 0)).sum())

    # Correlations with target (numeric sensors only, excluding leakage columns)
    target_correlations = (
        df[list(NUMERIC_SENSOR_COLUMNS) + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .round(4)
        .to_dict()
    )

    return {
        "n_rows": total,
        "n_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": {"no_failure": non_failures, "failure": failures},
        "failure_rate": round(failures / total, 6) if total else 0.0,
        "imbalance_ratio": round(non_failures / failures, 2) if failures else float("inf"),
        "type_summary": type_summary,
        "sensor_stats_overall": sensor_stats_overall,
        "sensor_means_by_failure": sensor_means_by_failure,
        "target_correlations": target_correlations,
        "failure_mode_counts_eda_only": failure_mode_counts,
        "failures_without_mode_flag": failures_without_mode_flag,
        "non_failures_with_mode_flag": non_failures_with_mode_flag,
    }
