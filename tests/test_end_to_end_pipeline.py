"""End-to-end integration tests for report edge cases, UI helpers, and model selection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import MODELS_DIR, RAW_DATASET_PATH
from src.data.loader import load_ai4i_dataset
from src.llm.client import LLMConfigurationError
from src.models.predictor import predict_single_machine
from src.models.registry import load_model_artifacts
from src.models.train_pipeline import select_best_model_name
from src.rag.ingestion import DocumentChunk
from src.rag.vector_store import FaissVectorStore
from src.reporting.report_generator import generate_structured_report, render_report_markdown
from src.ui.state import get_top_priority_fleet_summary, sync_streamlit_secrets_to_env


def test_select_best_model_name_picks_highest_pr_auc() -> None:
    default_df = pd.DataFrame(
        [
            {"model": "xgboost", "pr_auc": 0.89, "roc_auc": 0.98},
            {"model": "random_forest", "pr_auc": 0.87, "roc_auc": 0.97},
        ]
    )
    tuned_df = pd.DataFrame(
        [
            {"model": "xgboost", "threshold": 0.25, "precision": 0.66, "recall": 0.85, "f1": 0.74},
            {"model": "random_forest", "threshold": 0.30, "precision": 0.73, "recall": 0.87, "f1": 0.79},
        ]
    )
    winner, rationale = select_best_model_name(default_df, tuned_df)
    assert winner == "xgboost"
    assert "0.8900" in rationale


def test_report_handles_no_relevant_docs_and_missing_llm_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (MODELS_DIR / "failure_model.joblib").exists() or not RAW_DATASET_PATH.exists():
        pytest.skip("Trained model artifacts or dataset not present.")

    failure_pipe, anomaly_pipe, artifacts = load_model_artifacts(MODELS_DIR)
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)
    prediction = predict_single_machine(df.iloc[[50]], failure_pipe, anomaly_pipe, artifacts)

    unrelated_store = FaissVectorStore.from_chunks(
        [
            DocumentChunk(
                chunk_id="unrelated::1",
                source="unrelated.txt",
                file_type="txt",
                section="General",
                page=None,
                is_illustrative=True,
                text="This document only discusses office cafeteria coffee machine cleaning schedules.",
            )
        ]
    )

    report = generate_structured_report(
        prediction, vector_store=unrelated_store, use_llm=False, min_score=0.50
    )
    assert report["retrieved_supporting_documentation"] == []
    md = render_report_markdown(report)
    assert "No supporting documentation chunks met the relevance threshold" in md

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMConfigurationError):
        generate_structured_report(prediction, vector_store=unrelated_store, use_llm=True)


def test_ui_priority_queue_ordering() -> None:
    if not (MODELS_DIR / "failure_model.joblib").exists() or not RAW_DATASET_PATH.exists():
        pytest.skip("Trained model artifacts or dataset not present.")

    top_rows = get_top_priority_fleet_summary(limit=5)
    assert len(top_rows) == 5
    probs = [row["predicted_failure_prob"] for row in top_rows]
    assert probs == sorted(probs, reverse=True)


def test_sync_streamlit_secrets_is_safe_without_secrets_file() -> None:
    sync_streamlit_secrets_to_env()
