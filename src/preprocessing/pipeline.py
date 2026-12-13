"""Reusable preprocessing pipeline and stratified splitting for AI4I 2020."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_COLUMNS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.features.engineering import ENGINEERED_NUMERIC_COLUMNS, FeatureEngineer
from src.logging_config import get_logger

logger = get_logger(__name__)

MODEL_INPUT_COLUMNS: tuple[str, ...] = (*CATEGORICAL_COLUMNS, *NUMERIC_SENSOR_COLUMNS)
ALL_NUMERIC_MODEL_COLUMNS: list[str] = [
    *NUMERIC_SENSOR_COLUMNS,
    *ENGINEERED_NUMERIC_COLUMNS,
]


def extract_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate safe input features from target while enforcing leakage prevention.

    Strictly selects only `Type` and the 5 pre-failure numeric sensors, ensuring
    `UDI`, `Product ID`, `Machine failure`, and `TWF/HDF/PWF/OSF/RNF` are excluded.
    """
    missing = [col for col in (*MODEL_INPUT_COLUMNS, TARGET_COLUMN) if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    X = df[list(MODEL_INPUT_COLUMNS)].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    forbidden = set(ID_COLUMNS) | set(LEAKAGE_COLUMNS) | {TARGET_COLUMN}
    overlap = forbidden.intersection(X.columns)
    if overlap:
        raise RuntimeError(f"Data leakage detected in feature matrix: {sorted(overlap)}")

    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible, stratified train/test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info(
        "Stratified split complete: train=%d (pos=%d), test=%d (pos=%d)",
        len(X_train),
        int(y_train.sum()),
        len(X_test),
        int(y_test.sum()),
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> Pipeline:
    """Build a reusable scikit-learn preprocessing pipeline for training & inference.

    Steps:
    1. FeatureEngineer: creates domain-specific physical features from raw sensors.
    2. ColumnTransformer:
       - Numeric sensors & engineered features: median imputation + StandardScaler
         (required for Logistic Regression; tree models are invariant to scaling).
       - Machine Type ('L', 'M', 'H'): most-frequent imputation + OneHotEncoder.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[["L", "M", "H"]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_MODEL_COLUMNS),
            ("cat", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract ordered output feature names from a fitted preprocessing pipeline."""
    ct = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]
