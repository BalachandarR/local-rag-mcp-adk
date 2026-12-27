"""Persistent local ChromaDB vector store with local ONNX embeddings."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from rag_mcp_server.chunker import SUPPORTED_EXTENSIONS, chunk_text, load_file_text

_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules", "chroma_db", "model_cache"}
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def make_doc_id(source: str) -> str:
    """Create a deterministic, readable document ID from a normalized source string."""
    normalized = source.strip().lower()
    base_name = Path(normalized).stem if ("/" in normalized or "\\" in normalized) else normalized
    slug = _SLUG_RE.sub("-", base_name).strip("-")[:48] or "doc"
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}"


def _build_embedding_function(cache_dir: Path | None) -> ONNXMiniLM_L6_V2:
    """Build the local ONNX embedding function, optionally caching inside the project."""
    ef = ONNXMiniLM_L6_V2()
    if cache_dir is not None:
        resolved = Path(cache_dir).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        ef.DOWNLOAD_PATH = resolved
    return ef


class LocalRAGStore:
    """Zero-cost local RAG store backed by ChromaDB and ONNX all-MiniLM-L6-v2."""

    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2 (local ONNX)"

    def __init__(
        self,
        db_path: str | Path,
        collection_name: str = "knowledge_base",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None

        self._embedding_fn = _build_embedding_function(self.cache_dir)
        self._client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_text(
        self,
        title: str,
        content: str,
        source: str = "manual",
        doc_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Chunk and idempotently ingest raw text into the vector store."""
        clean_title = title.strip() or "Untitled"
        clean_source = source.strip() or "manual"
        resolved_doc_id = doc_id or make_doc_id(
            clean_source if clean_source != "manual" else f"manual:{clean_title}"
        )

        chunks = chunk_text(
            content,
            doc_id=resolved_doc_id,
            source=clean_source,
            title=clean_title,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            extra_metadata=extra_metadata,
        )

        # Delete existing chunks for this doc_id so re-ingestion never leaves stale tail chunks.
        existing = self._collection.get(where={"doc_id": resolved_doc_id}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            self._collection.delete(ids=existing_ids)

        if not chunks:
            return {
                "doc_id": resolved_doc_id,
                "title": clean_title,
                "source": clean_source,
                "chunks_indexed": 0,
            }

        ids = [f"{resolved_doc_id}::chunk_{c.chunk_index}" for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                k: v
                for k, v in c.metadata.items()
                if isinstance(v, (str, int, float, bool))
            }
            for c in chunks
        ]

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

        return {
            "doc_id": resolved_doc_id,
            "title": clean_title,
            "source": clean_source,
            "chunks_indexed": len(chunks),
        }

    def ingest_file(self, file_path: str | Path) -> dict[str, Any]:
        """Load a supported file and ingest it idempotently."""
        path = Path(file_path).expanduser().resolve()
        text, file_meta = load_file_text(path)
        source = str(path)
        title = path.stem
        return self.ingest_text(
            title=title,
            content=text,
            source=source,
            extra_metadata=file_meta,
        )

    def ingest_directory(
        self, directory_path: str | Path, glob_pattern: str = "**/*"
    ) -> dict[str, Any]:
        """Ingest all supported files matching glob_pattern within a directory."""
        root = Path(directory_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")
        if not root.is_dir():
            raise ValueError(f"Path is not a directory: {root}")

        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        total_chunks = 0

        for candidate in sorted(root.glob(glob_pattern)):
            if not candidate.is_file():
                continue
            try:
                rel_parts = candidate.relative_to(root).parts
            except ValueError:
                rel_parts = candidate.parts
            if any(part in _IGNORED_DIRS for part in rel_parts[:-1]):
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                res = self.ingest_file(candidate)
                results.append(res)
                total_chunks += int(res["chunks_indexed"])
            except Exception as exc:
                errors.append({"file": str(candidate), "error": str(exc)})

        return {
            "directory": str(root),
            "files_indexed": len(results),
            "total_chunks": total_chunks,
            "results": results,
            "errors": errors,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic cosine similarity search over indexed chunks."""
        clean_query = query.strip()
        if not clean_query or top_k <= 0:
            return []

        total_count = self._collection.count()
        if total_count == 0:
            return []

        where: dict[str, Any] | None = None
        if source_filter:
            where = {"source": source_filter}
            matching = self._collection.get(where=where, include=[])
            available = len(matching.get("ids") or [])
            if available == 0:
                return []
            n_results = min(top_k, available)
        else:
            n_results = min(top_k, total_count)

        response = self._collection.query(
            query_texts=[clean_query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = (response.get("documents") or [[]])[0]
        metas = (response.get("metadatas") or [[]])[0]
        dists = (response.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for text, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            score = round(1.0 - float(dist), 4)
            hits.append(
                {
                    "doc_id": meta.get("doc_id", ""),
                    "title": meta.get("title", ""),
                    "source": meta.get("source", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "section": meta.get("section", ""),
                    "score": score,
                    "text": text,
                }
            )
        return hits

    def list_documents(self) -> list[dict[str, Any]]:
        """Return unique indexed documents with their chunk counts."""
        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        grouped: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            meta = meta or {}
            doc_id = str(meta.get("doc_id", "unknown"))
            entry = grouped.get(doc_id)
            if entry is None:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": meta.get("title", ""),
                    "source": meta.get("source", ""),
                    "chunk_count": 1,
                }
            else:
                entry["chunk_count"] += 1

        return sorted(grouped.values(), key=lambda d: d["doc_id"])

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Return ordered chunks and reconstructed full text for a single doc_id."""
        data = self._collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas"],
        )
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        if not documents:
            return None

        ordered = sorted(
            zip(documents, metadatas),
            key=lambda pair: int((pair[1] or {}).get("chunk_index", 0)),
        )
        first_meta = ordered[0][1] or {}
        chunks = [
            {
                "chunk_index": int((meta or {}).get("chunk_index", 0)),
                "section": (meta or {}).get("section", ""),
                "text": text,
            }
            for text, meta in ordered
        ]
        return {
            "doc_id": doc_id,
            "title": first_meta.get("title", ""),
            "source": first_meta.get("source", ""),
            "chunk_count": len(chunks),
            "chunks": chunks,
            "full_text": "\n\n".join(c["text"] for c in chunks),
        }

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Delete all chunks belonging to the given doc_id."""
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return {"doc_id": doc_id, "deleted_chunks": len(ids)}

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the local RAG collection."""
        docs = self.list_documents()
        return {
            "collection_name": self.collection_name,
            "db_path": str(self.db_path),
            "document_count": len(docs),
            "chunk_count": self._collection.count(),
            "embedding_model": self.EMBEDDING_MODEL_NAME,
        }
