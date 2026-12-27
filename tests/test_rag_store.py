"""Unit and integration tests for chunking, LocalRAGStore, and agent model config."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_agent.agent import build_model, normalize_openrouter_model
from rag_mcp_server.chunker import SUPPORTED_EXTENSIONS, chunk_text
from rag_mcp_server.store import LocalRAGStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = PROJECT_ROOT / "sample_docs"
MODEL_CACHE_DIR = PROJECT_ROOT / "data" / "model_cache"


def test_chunk_text_respects_headings_and_overlap() -> None:
    md = (
        "# Overview\n\n"
        + ("First section paragraph with important details. " * 12).strip()
        + "\n\n## Details\n\n"
        + ("Second section paragraph describing architecture. " * 12).strip()
    )
    chunks = chunk_text(
        md,
        doc_id="test-doc",
        source="test.md",
        title="Test Doc",
        chunk_size=300,
        chunk_overlap=60,
    )
    assert len(chunks) >= 3
    sections = {c.metadata.get("section") for c in chunks}
    assert "Overview" in sections
    assert "Details" in sections
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.metadata["total_chunks"] == len(chunks)
        assert chunk.text.strip()


def test_local_rag_store_lifecycle_and_search(tmp_path: Path) -> None:
    store = LocalRAGStore(
        db_path=tmp_path / "chroma_db",
        collection_name="test_kb",
        chunk_size=500,
        chunk_overlap=100,
        cache_dir=MODEL_CACHE_DIR,
    )

    # Empty store search should return [] without raising.
    assert store.search("anything") == []
    assert store.list_documents() == []
    assert store.stats()["chunk_count"] == 0

    # Ingest sample directory.
    expected_files = sum(
        1
        for p in SAMPLE_DOCS.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    assert expected_files >= 2
    summary = store.ingest_directory(SAMPLE_DOCS)
    assert summary["files_indexed"] == expected_files
    assert summary["total_chunks"] > 0
    assert summary["errors"] == []

    initial_stats = store.stats()
    assert initial_stats["document_count"] == expected_files
    assert initial_stats["chunk_count"] == summary["total_chunks"]

    # Idempotent re-ingestion must not duplicate chunks.
    res_again = store.ingest_file(SAMPLE_DOCS / "company_handbook.md")
    assert res_again["chunks_indexed"] > 0
    assert store.stats()["chunk_count"] == initial_stats["chunk_count"]

    # Semantic search relevance check.
    pto_hits = store.search("How many PTO vacation days do employees get?", top_k=3)
    assert pto_hits
    assert "company_handbook" in pto_hits[0]["title"].lower()
    assert "22 days" in pto_hits[0]["text"]
    assert pto_hits[0]["score"] > 0

    port_hits = store.search("What port does HTTP transport bind to?", top_k=3)
    assert port_hits
    assert "architecture_notes" in port_hits[0]["title"].lower()
    assert "8000" in port_hits[0]["text"]

    # source_filter restricts results to the specified source.
    handbook_source = str((SAMPLE_DOCS / "company_handbook.md").resolve())
    filtered = store.search(
        "architecture port chunking",
        top_k=5,
        source_filter=handbook_source,
    )
    assert filtered
    assert all(hit["source"] == handbook_source for hit in filtered)

    # Ingest text, update with shorter text (no stale tail chunks), and delete.
    long_text = "Alpha topic details. " * 60
    added = store.ingest_text(
        title="Release Notes",
        content=long_text,
        source="notes://release-1",
    )
    assert added["chunks_indexed"] >= 2

    replaced = store.ingest_text(
        title="Release Notes",
        content="Short updated summary about release 1.",
        source="notes://release-1",
    )
    assert replaced["doc_id"] == added["doc_id"]
    assert replaced["chunks_indexed"] == 1

    docs = store.list_documents()
    doc_ids = {d["doc_id"] for d in docs}
    assert added["doc_id"] in doc_ids

    fetched = store.get_document(added["doc_id"])
    assert fetched is not None
    assert fetched["doc_id"] == added["doc_id"]
    assert fetched["chunk_count"] == 1
    assert "Short updated summary" in fetched["full_text"]
    assert store.get_document("nonexistent-doc-id") is None

    deleted = store.delete_document(added["doc_id"])
    assert deleted["deleted_chunks"] == 1
    assert store.stats()["document_count"] == expected_files


def test_normalize_openrouter_model() -> None:
    assert normalize_openrouter_model("openrouter/free") == "openrouter/openrouter/free"
    assert (
        normalize_openrouter_model("openrouter/openrouter/free")
        == "openrouter/openrouter/free"
    )
    assert (
        normalize_openrouter_model("meta-llama/llama-3.3-70b-instruct:free")
        == "openrouter/meta-llama/llama-3.3-70b-instruct:free"
    )
    assert (
        normalize_openrouter_model("openrouter/meta-llama/llama-3.3-70b-instruct:free")
        == "openrouter/meta-llama/llama-3.3-70b-instruct:free"
    )
    assert normalize_openrouter_model("   ") == "openrouter/openrouter/free"


def test_build_model_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")
    or_model = build_model("openrouter")
    assert or_model.model == "openrouter/openrouter/free"

    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    ollama_model = build_model("ollama")
    assert ollama_model.model == "ollama_chat/qwen2.5:7b"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    assert build_model("gemini") == "gemini-2.5-flash"

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        build_model("unknown-provider")
