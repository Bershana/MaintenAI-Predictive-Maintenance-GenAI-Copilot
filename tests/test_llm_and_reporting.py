"""Unit tests for Phase 5: LLM configuration, grounded prompting, secret redaction, and reports."""

from __future__ import annotations

import json

import pytest

from src.config import DOCS_DIR, MODELS_DIR, RAW_DATASET_PATH, resolve_llm_provider
from src.data.loader import load_ai4i_dataset
from src.llm.client import LLMConfigurationError, create_llm_client
from src.llm.copilot import MaintenanceCopilot, build_retrieval_query
from src.llm.prompts import COPILOT_SYSTEM_PROMPT, build_copilot_user_prompt
from src.logging_config import get_logger
from src.models.predictor import predict_single_machine
from src.models.registry import load_model_artifacts
from src.rag.retriever import build_or_load_knowledge_base
from src.reporting.report_generator import (
    generate_structured_report,
    render_report_json,
    render_report_markdown,
)


def test_missing_api_keys_raise_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    with pytest.raises(LLMConfigurationError, match="No LLM API key configured"):
        create_llm_client()


def test_provider_resolution_supports_gemini_and_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_value_1234567890")
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    provider, model, _ = resolve_llm_provider()
    assert provider == "groq"
    assert "llama" in model

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestDummyKey123456789012345")
    provider_g, _, _ = resolve_llm_provider("gemini")
    assert provider_g == "gemini"


def test_logger_redacts_gemini_and_groq_secrets(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("test.secret.redactor")
    logger.info("Using key AIzaSyDummySecretKey1234567890 and gsk_AbCdEfGhIjKlMnOpQrStUvWxYz")
    captured = capsys.readouterr()
    combined = f"{captured.out}\n{captured.err}"

    assert "AIzaSyDummy" not in combined
    assert "gsk_AbCdEf" not in combined
    assert "[REDACTED]" in combined


def test_grounded_prompt_and_structured_report_without_mocking_llm(tmp_path) -> None:
    if not (MODELS_DIR / "failure_model.joblib").exists() or not RAW_DATASET_PATH.exists():
        pytest.skip("Trained model artifacts or dataset not present.")

    failure_pipe, anomaly_pipe, artifacts = load_model_artifacts(MODELS_DIR)
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)
    # Pick an actual high-torque/high-wear machine row from AI4I 2020
    prediction = predict_single_machine(df.iloc[[50]], failure_pipe, anomaly_pipe, artifacts)

    kb = build_or_load_knowledge_base(
        docs_dir=DOCS_DIR, index_dir=tmp_path / "faiss_idx", force_rebuild=True
    )

    # Check deterministic structured report generation (use_llm=False)
    report = generate_structured_report(prediction, vector_store=kb, use_llm=False)
    required_keys = {
        "generated_at_utc",
        "machine_identifier",
        "risk_assessment_model_estimate",
        "contributing_sensor_features",
        "anomaly_findings",
        "retrieved_supporting_documentation",
        "suggested_investigation_checks",
        "evidence_limitations",
    }
    assert required_keys.issubset(report.keys())
    assert report["llm_investigation_summary"] is None

    md = render_report_markdown(report)
    assert prediction["machine_id"] in md
    assert "Model Estimate" in md
    assert "Suggested Investigation Checks" in md
    assert "Evidence & Model Limitations" in md

    parsed_json = json.loads(render_report_json(report))
    assert parsed_json["machine_identifier"]["product_id"] == prediction["machine_id"]

    # Check grounded prompt construction for both in-scope and out-of-scope questions
    assert "Separate ML model predictions from confirmed failures" in COPILOT_SYSTEM_PROMPT
    oos_prompt = build_copilot_user_prompt(
        question="What is the hydraulic spec for Boeing 737?",
        machine_prediction=prediction,
        retrieval_result={"results": [], "note": "Insufficient supporting evidence."},
    )
    assert "NO RELEVANT DOCUMENTATION CHUNKS RETRIEVED" in oos_prompt
    assert build_retrieval_query("How do I bake bread?", prediction) == "How do I bake bread?"


def test_copilot_raises_config_error_when_no_key_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    if not (MODELS_DIR / "failure_model.joblib").exists() or not RAW_DATASET_PATH.exists():
        pytest.skip("Trained model artifacts or dataset not present.")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    failure_pipe, anomaly_pipe, artifacts = load_model_artifacts(MODELS_DIR)
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)
    prediction = predict_single_machine(df.iloc[[50]], failure_pipe, anomaly_pipe, artifacts)
    kb = build_or_load_knowledge_base(
        docs_dir=DOCS_DIR, index_dir=tmp_path / "faiss_idx", force_rebuild=True
    )

    copilot = MaintenanceCopilot(vector_store=kb)
    with pytest.raises(LLMConfigurationError):
        copilot.answer_question("Why was this machine flagged?", machine_prediction=prediction)
