"""Domain-driven, leakage-free feature engineering for predictive maintenance.

All engineered features are computed exclusively from pre-failure sensor inputs
available at prediction time. Failure-mode columns (TWF, HDF, PWF, OSF, RNF) and
machine identifiers are never used.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    CATEGORICAL_COLUMNS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    TARGET_COLUMN,
)

ENGINEERED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "temp_diff_k",
    "power_w",
    "torque_speed_ratio",
    "tool_wear_torque_product",
)

ALL_ENGINEERED_INPUT_COLUMNS: tuple[str, ...] = (
    *CATEGORICAL_COLUMNS,
    *NUMERIC_SENSOR_COLUMNS,
    *ENGINEERED_NUMERIC_COLUMNS,
)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that computes physical maintenance features.

    Engineered features:
    - temp_diff_k: Process temperature [K] - Air temperature [K] (thermal gradient)
    - power_w: Mechanical shaft power = Torque [Nm] * Rotational speed [rpm] * (2 * pi / 60)
    - torque_speed_ratio: Torque [Nm] / max(Rotational speed [rpm], 1e-6) (load-to-speed stress)
    - tool_wear_torque_product: Tool wear [min] * Torque [Nm] (wear-load interaction)
    """

    def fit(self, X: pd.DataFrame, y: Iterable[int] | None = None) -> "FeatureEngineer":
        """Validate required sensor columns during fit (stateless transformer)."""
        self._validate_inputs(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute domain features and return a clean, leakage-free DataFrame."""
        self._validate_inputs(X)
        df = X.copy()

        # Drop identifiers, target, or leakage columns if accidentally passed
        forbidden = [
            col
            for col in (*ID_COLUMNS, TARGET_COLUMN, *LEAKAGE_COLUMNS)
            if col in df.columns
        ]
        if forbidden:
            df = df.drop(columns=forbidden)

        air_temp = pd.to_numeric(df["Air temperature [K]"], errors="coerce")
        proc_temp = pd.to_numeric(df["Process temperature [K]"], errors="coerce")
        rpm = pd.to_numeric(df["Rotational speed [rpm]"], errors="coerce")
        torque = pd.to_numeric(df["Torque [Nm]"], errors="coerce")
        tool_wear = pd.to_numeric(df["Tool wear [min]"], errors="coerce")

        # Thermal gradient (K)
        df["temp_diff_k"] = proc_temp - air_temp
        # Mechanical shaft power in Watts: P = tau * omega
        df["power_w"] = torque * rpm * (2.0 * math.pi / 60.0)
        # Load-to-speed ratio (avoid division by zero)
        safe_rpm = np.where(np.abs(rpm) < 1e-6, 1e-6, rpm)
        df["torque_speed_ratio"] = torque / safe_rpm
        # Mechanical overstrain interaction proxy
        df["tool_wear_torque_product"] = tool_wear * torque

        return df[list(ALL_ENGINEERED_INPUT_COLUMNS)]

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        """Return output feature names for scikit-learn pipeline introspection."""
        return np.asarray(ALL_ENGINEERED_INPUT_COLUMNS, dtype=object)

    @staticmethod
    def _validate_inputs(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame as input.")
        required = (*CATEGORICAL_COLUMNS, *NUMERIC_SENSOR_COLUMNS)
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required sensor columns: {missing}")
