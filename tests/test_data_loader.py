"""Unit tests for Phase 1 dataset loading and schema validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import RAW_DATASET_PATH, TARGET_COLUMN
from src.data.loader import (
    EXPECTED_COLUMNS,
    get_dataset_overview,
    load_ai4i_dataset,
    validate_raw_schema,
)


def test_validate_raw_schema_rejects_empty_df() -> None:
    empty_df = pd.DataFrame(columns=EXPECTED_COLUMNS)
    with pytest.raises(ValueError, match="empty"):
        validate_raw_schema(empty_df)


def test_validate_raw_schema_rejects_missing_columns() -> None:
    incomplete_df = pd.DataFrame({"UDI": [1], "Type": ["M"]})
    with pytest.raises(ValueError, match="missing expected"):
        validate_raw_schema(incomplete_df)


def test_load_ai4i_dataset_and_overview() -> None:
    if not RAW_DATASET_PATH.exists():
        pytest.skip("Raw AI4I 2020 CSV not present locally yet.")
    df = load_ai4i_dataset(RAW_DATASET_PATH, download_if_missing=False)
    assert df.shape == (10000, 14)
    assert list(df.columns) == list(EXPECTED_COLUMNS)
    overview = get_dataset_overview(df)
    assert overview["rows"] == 10000
    assert overview["missing_values_total"] == 0
    assert overview["duplicate_rows"] == 0
    assert sum(overview["target_distribution"].values()) == 10000
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}
