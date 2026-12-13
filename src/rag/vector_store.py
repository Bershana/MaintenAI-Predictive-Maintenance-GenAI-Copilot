"""Sentence-Transformers embedding and FAISS cosine-similarity index store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR
from src.logging_config import get_logger
from src.rag.ingestion import DocumentChunk

logger = get_logger(__name__)

_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model (with offline cache fallback)."""
    if model_name not in _EMBEDDER_CACHE:
        logger.info("Loading embedding model '%s'...", model_name)
        try:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


class FaissVectorStore:
    """FAISS IndexFlatIP vector store using L2-normalized SentenceTransformer embeddings."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[DocumentChunk],
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embedding_model_name = embedding_model_name

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> "FaissVectorStore":
        """Embed document chunks and build a FAISS cosine-similarity index."""
        if not chunks:
            raise ValueError("Cannot build FAISS index from an empty chunk list.")

        model = get_embedding_model(embedding_model_name)
        texts = [c.text for c in chunks]
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d).", index.ntotal, dim)
        return cls(index=index, chunks=chunks, embedding_model_name=embedding_model_name)

    def save(self, index_dir: Path = FAISS_INDEX_DIR) -> Path:
        """Persist FAISS index and chunk metadata to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        index_path = index_dir / "index.faiss"
        meta_path = index_dir / "chunks.json"

        faiss.write_index(self.index, str(index_path))
        payload = {
            "embedding_model_name": self.embedding_model_name,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved FAISS index (%d chunks) to %s", len(self.chunks), index_dir)
        return index_dir

    @classmethod
    def load(cls, index_dir: Path = FAISS_INDEX_DIR) -> "FaissVectorStore":
        """Load a persisted FAISS index and chunk metadata from disk."""
        index_path = index_dir / "index.faiss"
        meta_path = index_dir / "chunks.json"
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index or metadata missing in {index_dir}. Rebuild the index first."
            )

        index = faiss.read_index(str(index_path))
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk(**item) for item in payload["chunks"]]
        return cls(
            index=index,
            chunks=chunks,
            embedding_model_name=payload.get("embedding_model_name", EMBEDDING_MODEL_NAME),
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Return top-k chunks ordered by descending cosine similarity."""
        cleaned = query.strip()
        if not cleaned:
            return []

        model = get_embedding_model(self.embedding_model_name)
        q_vec = model.encode(
            [cleaned],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            sim = float(score)
            if sim < min_score:
                continue
            chunk = self.chunks[int(idx)]
            hits.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "file_type": chunk.file_type,
                    "section": chunk.section,
                    "page": chunk.page,
                    "is_illustrative": chunk.is_illustrative,
                    "score": round(sim, 4),
                    "text": chunk.text,
                }
            )
        return hits
