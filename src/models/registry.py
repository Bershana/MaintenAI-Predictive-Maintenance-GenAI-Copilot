"""Persistence utilities for saving and loading trained ML & anomaly artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR
from src.logging_config import get_logger

logger = get_logger(__name__)

FAILURE_MODEL_PATH: Path = MODELS_DIR / "failure_model.joblib"
ANOMALY_MODEL_PATH: Path = MODELS_DIR / "anomaly_detector.joblib"
EVALUATION_ARTIFACTS_PATH: Path = MODELS_DIR / "evaluation_artifacts.json"


def save_model_artifacts(
    failure_pipeline: Pipeline,
    anomaly_pipeline: Pipeline,
    evaluation_artifacts: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> dict[str, Path]:
    """Save the selected failure pipeline, anomaly detector, and evaluation JSON."""
    models_dir.mkdir(parents=True, exist_ok=True)
    failure_path = models_dir / FAILURE_MODEL_PATH.name
    anomaly_path = models_dir / ANOMALY_MODEL_PATH.name
    eval_path = models_dir / EVALUATION_ARTIFACTS_PATH.name

    joblib.dump(failure_pipeline, failure_path)
    joblib.dump(anomaly_pipeline, anomaly_path)
    eval_path.write_text(json.dumps(evaluation_artifacts, indent=2), encoding="utf-8")

    logger.info("Saved failure model to %s", failure_path)
    logger.info("Saved anomaly detector to %s", anomaly_path)
    logger.info("Saved evaluation metadata to %s", eval_path)
    return {
        "failure_model": failure_path,
        "anomaly_detector": anomaly_path,
        "evaluation_artifacts": eval_path,
    }


def load_model_artifacts(
    models_dir: Path = MODELS_DIR,
) -> tuple[Pipeline, Pipeline, dict[str, Any]]:
    """Load persisted failure model, anomaly detector, and evaluation metadata."""
    failure_path = models_dir / FAILURE_MODEL_PATH.name
    anomaly_path = models_dir / ANOMALY_MODEL_PATH.name
    eval_path = models_dir / EVALUATION_ARTIFACTS_PATH.name

    missing = [str(p) for p in (failure_path, anomaly_path, eval_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained model artifacts: {missing}. "
            "Run `python -m src.models.train_pipeline` first."
        )

    failure_pipeline: Pipeline = joblib.load(failure_path)
    anomaly_pipeline: Pipeline = joblib.load(anomaly_path)
    evaluation_artifacts: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
    return failure_pipeline, anomaly_pipeline, evaluation_artifacts
