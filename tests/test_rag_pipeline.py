"""Unit and integration tests for Phase 4: document ingestion, FAISS retrieval, and RAG eval."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import DOCS_DIR, FAISS_INDEX_DIR
from src.rag.evaluator import evaluate_rag_retrieval
from src.rag.ingestion import chunk_document_text, ingest_documents
from src.rag.retriever import build_or_load_knowledge_base, retrieve_evidence
from src.rag.vector_store import FaissVectorStore


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Create a minimal valid single-page PDF containing `text` without extra deps."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    path.write_bytes(bytes(pdf))


def test_chunking_preserves_sections_and_rejects_bad_overlap() -> None:
    sample = (
        "ILLUSTRATIVE DOCUMENT\n\n"
        "Section 1: Cooling\nCheck cooling fan airflow and coolant nozzle alignment.\n\n"
        "Section 2: Tooling\nInspect cutting insert edge for flank wear and chipping."
    )
    chunks = chunk_document_text(sample, source="manual.txt", file_type="txt", chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    assert chunks[0].is_illustrative is True
    assert any("Cooling" in c.section for c in chunks)
    assert any("Tooling" in c.section for c in chunks)

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document_text("A" * 1000, source="m.txt", file_type="txt", chunk_size=100, chunk_overlap=100)


def test_ingest_documents_supports_txt_and_pdf(tmp_path: Path) -> None:
    (tmp_path / "guide.txt").write_text(
        "Section 1: Thermal\nCheck enclosure air filters and coolant lines.",
        encoding="utf-8",
    )
    _write_minimal_pdf(
        tmp_path / "manual.pdf",
        "Section 2: Spindle Torque Check bearings and coupling alignment.",
    )

    chunks = ingest_documents(docs_dir=tmp_path)
    sources = {c.source for c in chunks}
    assert sources == {"guide.txt", "manual.pdf"}
    pdf_chunks = [c for c in chunks if c.source == "manual.pdf"]
    assert pdf_chunks[0].page == 1
    assert "Spindle Torque" in pdf_chunks[0].text


def test_faiss_save_load_and_retrieval_on_project_docs(tmp_path: Path) -> None:
    if not DOCS_DIR.exists():
        pytest.skip("Project docs/ folder missing.")

    store = build_or_load_knowledge_base(
        docs_dir=DOCS_DIR, index_dir=tmp_path / "faiss_idx", force_rebuild=True
    )
    reloaded = FaissVectorStore.load(tmp_path / "faiss_idx")
    assert len(reloaded.chunks) == len(store.chunks)

    res = retrieve_evidence(
        "Check ventilation fans and coolant flow when air temperature is high",
        store=reloaded,
        top_k=3,
        min_score=0.35,
    )
    assert res["has_relevant_evidence"] is True
    assert "Thermal Stress" in res["results"][0]["section"]

    oos = retrieve_evidence(
        "How do I bake sourdough bread at 230 degrees Celsius?",
        store=reloaded,
        top_k=3,
        min_score=0.35,
    )
    assert oos["has_relevant_evidence"] is False
    assert oos["results"] == []


def test_rag_benchmark_evaluation() -> None:
    if not (FAISS_INDEX_DIR / "index.faiss").exists():
        pytest.skip("Persisted FAISS index not yet built.")

    store = FaissVectorStore.load(FAISS_INDEX_DIR)
    metrics = evaluate_rag_retrieval(store, top_k=3, min_score=0.35)
    assert metrics["hit_rate_at_k"] >= 0.8
    assert metrics["out_of_scope_rejection_rate"] == 1.0
