"""Document loading and heading/paragraph-aware chunking for local RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".markdown", ".py", ".json", ".csv", ".pdf"}
)

_HEADING_SPLIT_RE = re.compile(r"\n(?=#{1,6}\s)")
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk ready for embedding and upsert into ChromaDB."""

    doc_id: str
    source: str
    title: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_file_text(file_path: Path) -> tuple[str, dict[str, Any]]:
    """Read text and basic metadata from a supported file."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{suffix}' for {path.name}. "
            f"Supported: {supported}"
        )

    metadata: dict[str, Any] = {"extension": suffix}

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {idx}]\n{page_text}")
        metadata["page_count"] = len(reader.pages)
        return "\n\n".join(pages), metadata

    content = path.read_text(encoding="utf-8", errors="replace")
    return content, metadata


def _split_oversized_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single oversized paragraph along word boundaries with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    words = text.split()
    pieces: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word)
        if word_len > chunk_size:
            if current_words:
                pieces.append(" ".join(current_words))
                current_words = []
                current_len = 0
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, word_len, step):
                part = word[start : start + chunk_size].strip()
                if part:
                    pieces.append(part)
            continue

        added = word_len + (1 if current_words else 0)
        if current_len + added > chunk_size and current_words:
            piece = " ".join(current_words)
            pieces.append(piece)

            # Build overlap tail from the end of the previous piece.
            overlap_words: list[str] = []
            overlap_len = 0
            if chunk_overlap > 0:
                for prev in reversed(current_words):
                    prev_added = len(prev) + (1 if overlap_words else 0)
                    if overlap_len + prev_added > chunk_overlap and overlap_words:
                        break
                    overlap_words.insert(0, prev)
                    overlap_len += prev_added
            current_words = overlap_words
            current_len = sum(len(w) for w in current_words) + max(
                0, len(current_words) - 1
            )

        current_words.append(word)
        current_len += word_len + (1 if len(current_words) > 1 else 0)

    if current_words:
        pieces.append(" ".join(current_words))

    return pieces


def _tail_overlap(text: str, chunk_overlap: int) -> str:
    """Return a clean word-aligned trailing overlap snippet."""
    if chunk_overlap <= 0 or not text:
        return ""
    if len(text) <= chunk_overlap:
        return text
    snippet = text[-chunk_overlap:]
    # Prefer starting at a word boundary if possible.
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx < len(snippet) - 1:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def chunk_text(
    text: str,
    *,
    doc_id: str,
    source: str,
    title: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    extra_metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks respecting Markdown headings and paragraphs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    base_meta = dict(extra_metadata or {})
    # Prefix a newline so a leading heading matches cleanly.
    raw_sections = _HEADING_SPLIT_RE.split("\n" + normalized)

    # Convert each section into (section_name, paragraph_text) units.
    units: list[tuple[str, str]] = []
    current_section = ""
    for raw_section in raw_sections:
        sec_text = raw_section.strip()
        if not sec_text:
            continue
        lines = sec_text.splitlines()
        heading_match = _HEADING_LINE_RE.match(lines[0].strip())
        if heading_match:
            current_section = heading_match.group(2).strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", sec_text) if p.strip()]
        if not paragraphs:
            continue

        # Keep a standalone heading attached to the first body paragraph so we never
        # emit an orphaned heading-only chunk (e.g. "## Transport & Ports").
        heading_prefix = ""
        if heading_match and "\n" not in paragraphs[0] and len(paragraphs) > 1:
            heading_prefix = paragraphs.pop(0)

        for p_idx, para in enumerate(paragraphs):
            if heading_prefix and p_idx == 0:
                para = f"{heading_prefix}\n\n{para}"
            if len(para) > chunk_size:
                for s_idx, sub in enumerate(
                    _split_oversized_text(para, chunk_size, chunk_overlap)
                ):
                    if heading_prefix and p_idx == 0 and s_idx > 0 and not sub.startswith("#"):
                        sub = f"{heading_prefix}\n\n{sub}"
                    units.append((current_section, sub))
            else:
                units.append((current_section, para))

    raw_chunks: list[tuple[str, str]] = []
    buffer_text = ""
    buffer_section = ""

    for section, para in units:
        if not buffer_text:
            buffer_text = para
            buffer_section = section
            continue

        # Start a new chunk when switching heading sections if buffer is substantial,
        # or when appending the paragraph would exceed chunk_size.
        section_changed = bool(section and buffer_section and section != buffer_section)
        candidate = f"{buffer_text}\n\n{para}"
        if len(candidate) <= chunk_size and not section_changed:
            buffer_text = candidate
        else:
            raw_chunks.append((buffer_section, buffer_text))
            if section_changed:
                buffer_text = para
                buffer_section = section
            else:
                overlap = _tail_overlap(buffer_text, chunk_overlap)
                combined = f"{overlap}\n\n{para}".strip() if overlap else para
                if len(combined) <= chunk_size:
                    buffer_text = combined
                else:
                    buffer_text = para
                buffer_section = section

    if buffer_text.strip():
        raw_chunks.append((buffer_section, buffer_text.strip()))

    total = len(raw_chunks)
    chunks: list[DocumentChunk] = []
    for idx, (section, chunk_body) in enumerate(raw_chunks):
        meta: dict[str, Any] = {
            **base_meta,
            "doc_id": doc_id,
            "source": source,
            "title": title,
            "chunk_index": idx,
            "total_chunks": total,
        }
        if section:
            meta["section"] = section
        chunks.append(
            DocumentChunk(
                doc_id=doc_id,
                source=source,
                title=title,
                chunk_index=idx,
                text=chunk_body,
                metadata=meta,
            )
        )
    return chunks
