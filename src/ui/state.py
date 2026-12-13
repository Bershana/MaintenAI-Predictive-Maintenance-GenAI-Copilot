"""Shared cached resource loaders, styling, and machine selection helpers for Streamlit."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Pre-load faiss before xgboost/sklearn to prevent Windows OpenMP DLL init conflicts
import faiss  # noqa: E402, F401
import pandas as pd
import streamlit as st

from src.config import DOCS_DIR, FAISS_INDEX_DIR, MODELS_DIR, RAW_DATASET_PATH
from src.data.loader import load_ai4i_dataset
from src.models.predictor import predict_single_machine, score_dataset_batch
from src.models.registry import (
    ANOMALY_MODEL_PATH,
    EVALUATION_ARTIFACTS_PATH,
    FAILURE_MODEL_PATH,
    load_model_artifacts,
)
from src.models.train_pipeline import run_training_pipeline
from src.rag.retriever import build_or_load_knowledge_base
from src.rag.vector_store import FaissVectorStore

_SECRET_KEYS: tuple[str, ...] = (
    "LLM_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GROQ_API_KEY",
    "GROQ_MODEL",
)


def sync_streamlit_secrets_to_env() -> None:
    """Bridge Streamlit Cloud `st.secrets` into `os.environ` without logging secrets."""
    try:
        secrets = st.secrets
        for key in _SECRET_KEYS:
            if key in secrets and not os.getenv(key):
                os.environ[key] = str(secrets[key])
    except Exception:
        # No secrets.toml present locally; rely on .env / environment variables.
        pass


@st.cache_resource(show_spinner="Loading or training ML and anomaly models (first boot may take ~20s)...")
def get_cached_models():
    """Load persisted model artifacts, auto-bootstrapping them if missing (e.g. cloud deploy)."""
    required = (
        MODELS_DIR / FAILURE_MODEL_PATH.name,
        MODELS_DIR / ANOMALY_MODEL_PATH.name,
        MODELS_DIR / EVALUATION_ARTIFACTS_PATH.name,
    )
    if not all(path.exists() for path in required):
        run_training_pipeline()
    return load_model_artifacts(MODELS_DIR)


@st.cache_resource(show_spinner="Loading FAISS documentation knowledge base...")
def get_cached_knowledge_base() -> FaissVectorStore:
    """Load or build the FAISS vector store for maintenance documentation."""
    return build_or_load_knowledge_base(docs_dir=DOCS_DIR, index_dir=FAISS_INDEX_DIR)


@st.cache_data(show_spinner="Scoring AI4I 2020 fleet sensor dataset...")
def get_scored_fleet_df() -> pd.DataFrame:
    """Load raw dataset and attach computed ML failure probabilities and anomaly scores."""
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=True)
    failure_pipe, anomaly_pipe, artifacts = get_cached_models()
    threshold = float(artifacts["selected_model"]["operating_threshold"])
    return score_dataset_batch(df, failure_pipe, anomaly_pipe, threshold=threshold)


def get_machine_prediction(udi: int) -> dict:
    """Run full single-machine prediction, anomaly check, and local sensitivity analysis."""
    df = get_scored_fleet_df()
    row = df.loc[df["UDI"] == udi]
    if row.empty:
        row = df.iloc[[0]]
    failure_pipe, anomaly_pipe, artifacts = get_cached_models()
    return predict_single_machine(row.iloc[[0]], failure_pipe, anomaly_pipe, artifacts)


def get_top_priority_fleet_summary(limit: int = 10) -> list[dict]:
    """Return top-risk / anomalous machines formatted for Copilot triage context."""
    scored = get_scored_fleet_df()
    ranked = scored.sort_values(
        by=["predicted_failure_prob", "is_anomaly", "anomaly_score"],
        ascending=[False, False, False],
    ).head(limit)
    cols = [
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "predicted_failure_prob",
        "risk_category",
        "is_anomaly",
        "anomaly_score",
    ]
    return ranked[cols].to_dict(orient="records")


def apply_industrial_theme() -> None:
    """Sync Streamlit Cloud secrets (if present) and inject clean industrial styling."""
    sync_streamlit_secrets_to_env()
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: var(--secondary-background-color, rgba(148, 163, 184, 0.12));
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .risk-badge-high {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background-color: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .risk-badge-medium {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background-color: #fef3c7;
            color: #92400e;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .risk-badge-low {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background-color: #dcfce7;
            color: #166534;
            font-weight: 700;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_machine_selector() -> int:
    """Render shared sidebar machine selector and return the active UDI."""
    scored = get_scored_fleet_df()

    if "selected_udi" not in st.session_state:
        # Default to the highest predicted-risk machine for immediate demonstration
        default_udi = int(
            scored.sort_values("predicted_failure_prob", ascending=False).iloc[0]["UDI"]
        )
        st.session_state["selected_udi"] = default_udi

    with st.sidebar:
        st.markdown("### Active Machine Selection")
        filter_mode = st.radio(
            "Filter machine list",
            ["All Machines", "High Risk Only", "Anomalies Only"],
            index=0,
            key="sidebar_filter_mode",
        )

        subset = scored
        if filter_mode == "High Risk Only":
            subset = scored[scored["risk_category"] == "High"]
        elif filter_mode == "Anomalies Only":
            subset = scored[scored["is_anomaly"]]

        if subset.empty:
            subset = scored

        subset_sorted = subset.sort_values("predicted_failure_prob", ascending=False)
        udi_options = subset_sorted["UDI"].astype(int).tolist()
        labels = {
            int(row["UDI"]): (
                f"{row['Product ID']} (UDI {int(row['UDI'])}) — "
                f"{row['risk_category']} {row['predicted_failure_prob']:.1%}"
                + (" [Anomaly]" if row["is_anomaly"] else "")
            )
            for _, row in subset_sorted.iterrows()
        }

        current_udi = int(st.session_state["selected_udi"])
        if current_udi not in udi_options:
            current_udi = udi_options[0]

        selected_udi = st.selectbox(
            "Select Machine",
            options=udi_options,
            index=udi_options.index(current_udi),
            format_func=lambda u: labels.get(u, str(u)),
        )
        st.session_state["selected_udi"] = int(selected_udi)

        st.divider()
        st.caption(
            "Dataset: AI4I 2020 (Synthetic benchmark, 10,000 rows). "
            "All predictions are ML decision-support estimates."
        )

    return int(st.session_state["selected_udi"])
