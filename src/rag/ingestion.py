"""Document loading, text extraction (PDF/TXT), and section-aware chunking."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from src.config import DOCS_DIR
from src.logging_config import get_logger

logger = get_logger(__name__)

_SECTION_HEADER_RE = re.compile(r"^(Section\s+\d+[^\n]*|#{1,3}\s+[^\n]+)", re.MULTILINE)


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable text chunk with provenance metadata for grounded citations."""

    chunk_id: str
    source: str
    file_type: str
    section: str
    page: int | None
    is_illustrative: bool
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_is_illustrative(text: str, filename: str) -> bool:
    lowered = f"{filename}\n{text[:600]}".lower()
    return any(
        marker in lowered
        for marker in ("illustrative", "synthetic", "not manufacturer-approved", "not an oem")
    )


def extract_text_from_txt(path: Path) -> str:
    """Read UTF-8 text from a .txt maintenance document."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def extract_text_from_pdf(path: Path) -> list[tuple[int, str]]:
    """Extract (1-based page_number, text) pairs from a PDF document."""
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append((idx, extracted))
    return pages


def _split_by_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section_title, section_body) segments when headings exist."""
    matches = list(_SECTION_HEADER_RE.finditer(text))
    if not matches:
        return [("General", text.strip())]

    segments: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble and len(preamble) > 40:
        segments.append(("Document Preamble & Disclaimer", preamble))

    for i, match in enumerate(matches):
        header = match.group(1).strip().lstrip("#").strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        content = f"{header}\n{body}".strip() if body else header
        if content:
            segments.append((header, content))
    return segments


def _chunk_segment(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a long section cleanly on whitespace/newlines with overlap."""
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            # Prefer breaking at a newline or space near the end of the window
            break_pos = max(clean.rfind("\n", start, end), clean.rfind(" ", start, end))
            if break_pos > start + chunk_size // 2:
                end = break_pos
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def chunk_document_text(
    text: str,
    source: str,
    file_type: str,
    page: int | None = None,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split extracted document text into section-tagged DocumentChunk objects."""
    is_illustrative = _detect_is_illustrative(text, source)
    segments = _split_by_sections(text)

    chunks: list[DocumentChunk] = []
    counter = 0
    for section_title, segment_text in segments:
        for piece in _chunk_segment(segment_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            counter += 1
            page_tag = f"p{page}_" if page is not None else ""
            chunk_id = f"{source}::{page_tag}c{counter}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source=source,
                    file_type=file_type,
                    section=section_title,
                    page=page,
                    is_illustrative=is_illustrative,
                    text=piece,
                )
            )
    return chunks


def ingest_documents(
    docs_dir: Path = DOCS_DIR,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Load and chunk all .txt and .pdf maintenance documents in `docs_dir`."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    supported_files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".pdf"}
    )
    if not supported_files:
        raise ValueError(f"No .txt or .pdf documents found in {docs_dir}.")

    all_chunks: list[DocumentChunk] = []
    for file_path in supported_files:
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            raw_text = extract_text_from_txt(file_path)
            if not raw_text.strip():
                logger.warning("Skipping empty TXT file: %s", file_path.name)
                continue
            file_chunks = chunk_document_text(
                raw_text,
                source=file_path.name,
                file_type="txt",
                page=None,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(file_chunks)
        elif suffix == ".pdf":
            pages = extract_text_from_pdf(file_path)
            if not pages:
                logger.warning("No extractable text found in PDF: %s", file_path.name)
                continue
            for page_num, page_text in pages:
                page_chunks = chunk_document_text(
                    page_text,
                    source=file_path.name,
                    file_type="pdf",
                    page=page_num,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                all_chunks.extend(page_chunks)

    if not all_chunks:
        raise ValueError(f"Documents in {docs_dir} yielded zero text chunks.")

    logger.info("Ingested %d chunks from %d document(s).", len(all_chunks), len(supported_files))
    return all_chunks
