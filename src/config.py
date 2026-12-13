"""Centralized configuration and constants for MaintenAI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root: .../maintenai
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present (never log secrets)
load_dotenv(PROJECT_ROOT / ".env")

# Directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
FAISS_INDEX_DIR: Path = MODELS_DIR / "faiss_index"

# Dataset configuration (AI4I 2020 Predictive Maintenance Dataset — Synthetic)
AI4I_DATASET_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)
RAW_DATASET_PATH: Path = RAW_DATA_DIR / "ai4i2020.csv"

# Reproducibility
RANDOM_STATE: int = 42

# AI4I 2020 Schema Constants
ID_COLUMNS: tuple[str, ...] = ("UDI", "Product ID")
TARGET_COLUMN: str = "Machine failure"
# CRITICAL DATA-LEAKAGE GUARD:
# These columns record specific failure modes observed at/after failure time.
# They MUST NEVER be used as predictive features for `Machine failure`.
LEAKAGE_COLUMNS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")

CATEGORICAL_COLUMNS: tuple[str, ...] = ("Type",)
NUMERIC_SENSOR_COLUMNS: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

# LLM & Embeddings configuration (supports Gemini default + Groq option)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key from the environment, or None."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def get_groq_api_key() -> str | None:
    """Return the configured Groq API key from the environment, or None."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        return None
    return key


def resolve_llm_provider(preferred_provider: str | None = None) -> tuple[str, str, str]:
    """Resolve active LLM provider, model name, and API key.

    Returns:
        Tuple of (provider_name, model_name, api_key).

    Raises:
        ValueError: If no valid API key is configured for the requested provider.
    """
    provider = (preferred_provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    gemini_key = get_gemini_api_key()
    groq_key = get_groq_api_key()
    gemini_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    groq_model = os.getenv("GROQ_MODEL", GROQ_MODEL)

    if provider == "gemini":
        if not gemini_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file."
            )
        return "gemini", gemini_model, gemini_key

    if provider == "groq":
        if not groq_key:
            raise ValueError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file."
            )
        return "groq", groq_model, groq_key

    if provider == "auto":
        if gemini_key:
            return "gemini", gemini_model, gemini_key
        if groq_key:
            return "groq", groq_model, groq_key
        raise ValueError(
            "No LLM API key configured. Set GEMINI_API_KEY or GROQ_API_KEY in your .env file."
        )

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Expected 'auto', 'gemini', or 'groq'.")
