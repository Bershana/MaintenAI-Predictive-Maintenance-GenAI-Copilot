"""Pytest configuration ensuring native FAISS/OpenMP DLLs load in a clean order on Windows."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Pre-load faiss before scikit-learn/xgboost/torch to prevent Windows DLL init conflicts
import faiss  # noqa: E402, F401
