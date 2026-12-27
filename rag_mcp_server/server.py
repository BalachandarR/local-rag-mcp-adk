"""MCP v2 server exposing local ChromaDB RAG tools and stats resource."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from rag_mcp_server.store import LocalRAGStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# IMPORTANT: Never write logs or prints to stdout in stdio transport mode.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("rag_mcp_server")

_store: LocalRAGStore | None = None


def _resolve_project_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_store() -> LocalRAGStore:
    """Lazily initialize and return the singleton LocalRAGStore instance."""
    global _store
    if _store is None:
        db_path = _resolve_project_path(os.getenv("RAG_DB_PATH", "./data/chroma_db"))
        cache_dir_env = os.getenv("RAG_MODEL_CACHE_DIR", "./data/model_cache")
        cache_dir = _resolve_project_path(cache_dir_env) if cache_dir_env else None
        collection_name = os.getenv("RAG_COLLECTION_NAME", "knowledge_base")
        chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "800"))
        chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

        logger.info(
            "Initializing LocalRAGStore (db_path=%s, collection=%s, cache_dir=%s)",
            db_path,
            collection_name,
            cache_dir,
        )
        _store = LocalRAGStore(
            db_path=db_path,
            collection_name=collection_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            cache_dir=cache_dir,
        )
    return _store


mcp = MCPServer(
    "local-rag-mcp",
    instructions=(
        "Local zero-cost RAG knowledge base backed by ChromaDB and ONNX "
        "all-MiniLM-L6-v2 embeddings. Use search_knowledge_base to retrieve "
        "relevant passages before answering factual questions."
    ),
)


@mcp.tool()
def search_knowledge_base(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> str:
    """Search the local RAG knowledge base using semantic similarity.

    Args:
        query: Natural language question or search query.
        top_k: Maximum number of matching chunks to return (default: 5).
        source_filter: Optional exact source path/label to restrict results.
    """
    results = get_store().search(query=query, top_k=top_k, source_filter=source_filter)
    return json.dumps(
        {"query": query, "count": len(results), "results": results},
        indent=2,
    )


@mcp.tool()
def ingest_text(title: str, content: str, source: str = "manual") -> str:
    """Chunk and index raw text content into the local RAG knowledge base.

    Args:
        title: Human-readable title for the document.
        content: Raw text or markdown content to index.
        source: Source identifier (default: "manual"). Re-ingesting the same
            non-manual source replaces its previous chunks.
    """
    result = get_store().ingest_text(title=title, content=content, source=source)
    return json.dumps(result, indent=2)


@mcp.tool()
def ingest_file(file_path: str) -> str:
    """Load and index a single supported file (.md, .txt, .pdf, .py, .json, .csv).

    Args:
        file_path: Path to the file to ingest.
    """
    result = get_store().ingest_file(file_path)
    return json.dumps(result, indent=2)


@mcp.tool()
def ingest_directory(directory_path: str, glob_pattern: str = "**/*") -> str:
    """Recursively load and index all supported files inside a directory.

    Args:
        directory_path: Path to the directory to scan.
        glob_pattern: Glob pattern relative to directory_path (default: "**/*").
    """
    result = get_store().ingest_directory(directory_path, glob_pattern=glob_pattern)
    return json.dumps(result, indent=2)


@mcp.tool()
def list_documents() -> str:
    """List all unique documents currently indexed in the local knowledge base."""
    docs = get_store().list_documents()
    return json.dumps({"count": len(docs), "documents": docs}, indent=2)


@mcp.tool()
def delete_document(doc_id: str) -> str:
    """Delete a document and all of its indexed chunks by doc_id.

    Args:
        doc_id: Exact document ID returned by ingest_* or list_documents.
    """
    result = get_store().delete_document(doc_id)
    return json.dumps(result, indent=2)


@mcp.resource("rag://stats", mime_type="application/json")
def rag_stats() -> str:
    """Return JSON statistics about the local RAG ChromaDB collection."""
    return json.dumps(get_store().stats(), indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the local zero-cost RAG MCP server."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind in streamable-http mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind in streamable-http mode (default: 8000).",
    )
    args = parser.parse_args()

    logger.info("Starting local-rag-mcp server with transport=%s", args.transport)
    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
