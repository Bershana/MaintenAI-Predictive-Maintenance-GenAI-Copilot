"""High-level RAG knowledge-base management and evidence retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import DOCS_DIR, EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR
from src.logging_config import get_logger
from src.rag.ingestion import ingest_documents
from src.rag.vector_store import FaissVectorStore

logger = get_logger(__name__)

DEFAULT_TOP_K: int = 4
DEFAULT_MIN_SIMILARITY: float = 0.35


def build_or_load_knowledge_base(
    docs_dir: Path = DOCS_DIR,
    index_dir: Path = FAISS_INDEX_DIR,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    force_rebuild: bool = False,
) -> FaissVectorStore:
    """Load an existing FAISS knowledge base or build and persist it from `docs_dir`."""
    index_file = index_dir / "index.faiss"
    meta_file = index_dir / "chunks.json"

    if not force_rebuild and index_file.exists() and meta_file.exists():
        logger.info("Loading persisted FAISS knowledge base from %s", index_dir)
        return FaissVectorStore.load(index_dir=index_dir)

    chunks = ingest_documents(docs_dir=docs_dir)
    store = FaissVectorStore.from_chunks(chunks, embedding_model_name=embedding_model_name)
    store.save(index_dir=index_dir)
    return store


def retrieve_evidence(
    query: str,
    store: FaissVectorStore,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, Any]:
    """Retrieve relevant documentation chunks for a maintenance query.

    Returns an explicit `has_relevant_evidence` flag so downstream LLM prompting can
    refuse unsupported claims when no chunk meets `min_score`.
    """
    all_candidates = store.search(query=query, top_k=top_k, min_score=0.0)
    top_score = float(all_candidates[0]["score"]) if all_candidates else 0.0
    relevant = [hit for hit in all_candidates if hit["score"] >= min_score]

    if not relevant:
        note = (
            f"No documentation chunks met the minimum similarity threshold ({min_score:.2f}); "
            f"highest similarity observed was {top_score:.4f}. Insufficient supporting evidence."
        )
    else:
        note = f"Retrieved {len(relevant)} supporting chunk(s) (top similarity={top_score:.4f})."

    return {
        "query": query,
        "has_relevant_evidence": len(relevant) > 0,
        "top_score": round(top_score, 4),
        "min_score_threshold": float(min_score),
        "results": relevant,
        "note": note,
    }


def format_citation_label(hit: dict[str, Any]) -> str:
    """Format a concise provenance label for a retrieved chunk."""
    parts = [str(hit["source"]), str(hit["section"])]
    if hit.get("page") is not None:
        parts.append(f"p. {hit['page']}")
    if hit.get("is_illustrative"):
        parts.append("Illustrative/Synthetic")
    return " | ".join(parts)


def format_retrieved_context(results: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a grounded evidence block for LLM prompts."""
    if not results:
        return "NO RELEVANT DOCUMENTATION CHUNKS RETRIEVED."

    blocks: list[str] = []
    for idx, hit in enumerate(results, start=1):
        citation = format_citation_label(hit)
        blocks.append(
            f"[Evidence {idx}] ({citation} | similarity={hit['score']:.4f})\n{hit['text']}"
        )
    return "\n\n".join(blocks)
