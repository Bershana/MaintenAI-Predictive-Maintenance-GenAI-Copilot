"""Model training and stratified cross-validation for failure prediction."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.logging_config import get_logger
from src.preprocessing.pipeline import build_preprocessor

logger = get_logger(__name__)

CV_SCORING: dict[str, str] = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Compute negative-to-positive class ratio for imbalanced binary classification."""
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    if positives == 0:
        raise ValueError("Training target contains zero positive failure cases.")
    return negatives / positives


def build_candidate_pipelines(
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Instantiate unfitted end-to-end (preprocessor + classifier) pipelines."""
    scale_pos_weight = compute_scale_pos_weight(y_train)

    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in candidates.items()
    }


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run stratified k-fold cross-validation on the training split only."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipelines = build_candidate_pipelines(y_train=y_train, random_state=random_state)

    rows: list[dict[str, Any]] = []
    for name, pipeline in pipelines.items():
        logger.info("Running %d-fold stratified CV for %s...", n_splits, name)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=CV_SCORING,
            n_jobs=-1,
            return_train_score=False,
        )
        rows.append(
            {
                "model": name,
                "cv_precision_mean": float(scores["test_precision"].mean()),
                "cv_precision_std": float(scores["test_precision"].std()),
                "cv_recall_mean": float(scores["test_recall"].mean()),
                "cv_recall_std": float(scores["test_recall"].std()),
                "cv_f1_mean": float(scores["test_f1"].mean()),
                "cv_f1_std": float(scores["test_f1"].std()),
                "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
                "cv_roc_auc_std": float(scores["test_roc_auc"].std()),
                "cv_pr_auc_mean": float(scores["test_pr_auc"].mean()),
                "cv_pr_auc_std": float(scores["test_pr_auc"].std()),
            }
        )

    return pd.DataFrame(rows).sort_values(by="cv_pr_auc_mean", ascending=False).reset_index(drop=True)


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Fit all candidate pipelines on the full training split."""
    pipelines = build_candidate_pipelines(y_train=y_train, random_state=random_state)
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in pipelines.items():
        logger.info("Fitting %s on %d training samples...", name, len(X_train))
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
    return fitted
