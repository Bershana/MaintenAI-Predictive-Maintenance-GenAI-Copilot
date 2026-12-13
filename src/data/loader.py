"""Dataset download, loading, and schema validation for AI4I 2020.

Note: The AI4I 2020 Predictive Maintenance Dataset (UCI ID 601) is a synthetic
dataset modeled after real industrial milling operations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    AI4I_DATASET_URL,
    CATEGORICAL_COLUMNS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
)
from src.logging_config import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS: tuple[str, ...] = (
    *ID_COLUMNS,
    *CATEGORICAL_COLUMNS,
    *NUMERIC_SENSOR_COLUMNS,
    TARGET_COLUMN,
    *LEAKAGE_COLUMNS,
)


def download_ai4i_dataset(
    destination: Path = RAW_DATASET_PATH,
    url: str = AI4I_DATASET_URL,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download the AI4I 2020 CSV dataset from the UCI ML Repository.

    Args:
        destination: Local file path where the CSV will be saved.
        url: Source URL for the dataset.
        force: Re-download even if the file already exists locally.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the saved CSV file.

    Raises:
        RuntimeError: If the download fails or returns empty content.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        logger.info("Dataset already exists at %s; skipping download.", destination)
        return destination

    logger.info("Downloading AI4I 2020 dataset from %s...", url)
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to download AI4I 2020 dataset from {url}: {exc}") from exc

    if not response.content.strip():
        raise RuntimeError("Downloaded AI4I 2020 dataset is empty.")

    destination.write_bytes(response.content)
    logger.info("Saved dataset (%d bytes) to %s.", len(response.content), destination)
    return destination


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Verify that the DataFrame contains all expected AI4I 2020 columns.

    Args:
        df: Raw DataFrame loaded from CSV.

    Raises:
        ValueError: If the DataFrame is empty or missing required columns.
    """
    if df.empty:
        raise ValueError("Loaded dataset is empty (0 rows).")

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected AI4I 2020 columns: {missing_cols}"
        )


def load_ai4i_dataset(
    path: Path = RAW_DATASET_PATH,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Load the AI4I 2020 dataset into a pandas DataFrame and validate its schema.

    Args:
        path: Path to the local CSV file.
        download_if_missing: Whether to download from UCI if the file is absent.

    Returns:
        Validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist and download_if_missing is False.
        ValueError: If schema validation fails.
    """
    if not path.exists():
        if download_if_missing:
            download_ai4i_dataset(destination=path)
        else:
            raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    validate_raw_schema(df)
    logger.info("Loaded AI4I 2020 dataset with shape %s.", df.shape)
    return df


def get_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Compute basic inspection metrics for the raw AI4I 2020 dataset."""
    validate_raw_schema(df)
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    total_rows = len(df)
    failures = int(target_counts.get(1, 0))
    return {
        "rows": total_rows,
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_by_column": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_udi": int(df["UDI"].duplicated().sum()),
        "duplicate_product_id": int(df["Product ID"].duplicated().sum()),
        "target_distribution": {int(k): int(v) for k, v in target_counts.items()},
        "failure_rate": failures / total_rows if total_rows else 0.0,
        "type_distribution": df["Type"].value_counts().to_dict(),
    }
