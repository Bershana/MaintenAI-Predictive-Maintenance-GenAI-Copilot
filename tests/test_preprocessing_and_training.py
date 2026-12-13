"""Unit tests for Phase 2: feature engineering, preprocessing, and ML model training."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import ID_COLUMNS, LEAKAGE_COLUMNS, RAW_DATASET_PATH, TARGET_COLUMN
from src.data.loader import load_ai4i_dataset
from src.features.engineering import ENGINEERED_NUMERIC_COLUMNS, FeatureEngineer
from src.models.trainer import compute_scale_pos_weight, train_all_models
from src.preprocessing.pipeline import (
    build_preprocessor,
    extract_features_and_target,
    get_transformed_feature_names,
    split_dataset,
)


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3, 4, 5, 6],
            "Product ID": ["L1", "M2", "H3", "L4", "M5", "H6"],
            "Type": ["L", "M", "H", "L", "M", "H"],
            "Air temperature [K]": [298.1, 300.0, 302.5, 299.0, 301.2, 297.8],
            "Process temperature [K]": [308.6, 310.5, 311.0, 309.5, 310.0, 308.0],
            "Rotational speed [rpm]": [1551, 1400, 1200, 1500, 1300, 1600],
            "Torque [Nm]": [42.8, 55.0, 68.0, 40.0, 62.0, 35.0],
            "Tool wear [min]": [10, 120, 210, 40, 195, 15],
            "Machine failure": [0, 0, 1, 0, 1, 0],
            "TWF": [0, 0, 1, 0, 0, 0],
            "HDF": [0, 0, 0, 0, 1, 0],
            "PWF": [0, 0, 0, 0, 0, 0],
            "OSF": [0, 0, 0, 0, 0, 0],
            "RNF": [0, 0, 0, 0, 0, 0],
        }
    )


def test_feature_engineer_computations_and_leakage_drop() -> None:
    df = _sample_dataframe()
    engineer = FeatureEngineer()
    transformed = engineer.fit_transform(df)

    for col in (*ID_COLUMNS, TARGET_COLUMN, *LEAKAGE_COLUMNS):
        assert col not in transformed.columns

    for col in ENGINEERED_NUMERIC_COLUMNS:
        assert col in transformed.columns

    assert transformed.loc[0, "temp_diff_k"] == pytest.approx(308.6 - 298.1)
    assert transformed.loc[0, "power_w"] == pytest.approx(42.8 * 1551 * (2 * math.pi / 60.0))
    assert transformed.loc[0, "torque_speed_ratio"] == pytest.approx(42.8 / 1551)
    assert transformed.loc[0, "tool_wear_torque_product"] == pytest.approx(10 * 42.8)


def test_extract_features_excludes_leakage_and_ids() -> None:
    df = _sample_dataframe()
    X, y = extract_features_and_target(df)
    forbidden = set(ID_COLUMNS) | set(LEAKAGE_COLUMNS) | {TARGET_COLUMN}
    assert forbidden.isdisjoint(X.columns)
    assert len(X) == len(y) == 6


def test_preprocessor_handles_missing_values_and_feature_names() -> None:
    df = _sample_dataframe()
    X, _ = extract_features_and_target(df)
    preprocessor = build_preprocessor()
    X_proc = preprocessor.fit_transform(X)

    feature_names = get_transformed_feature_names(preprocessor)
    assert X_proc.shape == (6, 12)
    assert len(feature_names) == 12
    assert set(["Type_L", "Type_M", "Type_H"]).issubset(feature_names)

    # Inference with a missing sensor value should impute without crashing or NaNs
    X_infer = X.iloc[[0]].copy()
    X_infer.loc[X_infer.index[0], "Torque [Nm]"] = np.nan
    X_infer_proc = preprocessor.transform(X_infer)
    assert not np.isnan(X_infer_proc).any()


def test_stratified_split_and_models_on_real_dataset() -> None:
    if not RAW_DATASET_PATH.exists():
        pytest.skip("Raw AI4I 2020 CSV not present locally.")

    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)
    X, y = extract_features_and_target(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(X_train) == 8000
    assert len(X_test) == 2000
    assert y_train.mean() == pytest.approx(y.mean(), abs=1e-3)
    assert y_test.mean() == pytest.approx(y.mean(), abs=1e-3)

    pos_weight = compute_scale_pos_weight(y_train)
    assert pos_weight == pytest.approx((8000 - int(y_train.sum())) / int(y_train.sum()))

    fitted = train_all_models(X_train, y_train)
    assert set(fitted.keys()) == {"logistic_regression", "random_forest", "xgboost"}
    for name, pipeline in fitted.items():
        probs = pipeline.predict_proba(X_train.iloc[:10])[:, 1]
        assert probs.shape == (10,)
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{name} probabilities out of range"
