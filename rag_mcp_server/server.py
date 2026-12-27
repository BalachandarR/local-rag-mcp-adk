"""MCP v2 server exposing local ChromaDB RAG tools and stats resource."""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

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


def _validate_ingest_path(raw_path: str) -> Path:
    """Resolve a path and enforce RAG_ALLOWED_INGEST_DIR when configured."""
    candidate = Path(raw_path).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    allowed_raw = os.getenv("RAG_ALLOWED_INGEST_DIR", "").strip()
    if allowed_raw:
        allowed_dir = _resolve_project_path(allowed_raw)
        if not resolved.is_relative_to(allowed_dir):
            raise PermissionError(
                f"Path '{resolved}' is outside allowed ingestion directory '{allowed_dir}'."
            )
    return resolved


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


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
    validated_path = _validate_ingest_path(file_path)
    result = get_store().ingest_file(validated_path)
    return json.dumps(result, indent=2)


@mcp.tool()
def ingest_directory(directory_path: str, glob_pattern: str = "**/*") -> str:
    """Recursively load and index all supported files inside a directory.

    Args:
        directory_path: Path to the directory to scan.
        glob_pattern: Glob pattern relative to directory_path (default: "**/*").
    """
    validated_dir = _validate_ingest_path(directory_path)
    result = get_store().ingest_directory(validated_dir, glob_pattern=glob_pattern)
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


@mcp.resource("rag://documents", mime_type="application/json")
def rag_documents() -> str:
    """Return JSON list of all documents currently indexed in the knowledge base."""
    docs = get_store().list_documents()
    return json.dumps({"count": len(docs), "documents": docs}, indent=2)


@mcp.resource("rag://documents/{doc_id}", mime_type="application/json")
def rag_document_by_id(doc_id: str) -> str:
    """Return ordered chunks and full text for a specific indexed document."""
    doc = get_store().get_document(doc_id)
    if doc is None:
        return json.dumps(
            {"error": f"Document '{doc_id}' not found", "doc_id": doc_id},
            indent=2,
        )
    return json.dumps(doc, indent=2)


def build_http_app(
    host: str = "127.0.0.1",
    auth_token: str | None = None,
    allowed_hosts: list[str] | None = None,
) -> ASGIApp:
    """Build a pure ASGI Streamable HTTP app with /health and optional Bearer auth."""
    if allowed_hosts:
        transport_security: TransportSecuritySettings | None = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
        )
    elif not _is_loopback_host(host):
        # Allow LAN IPs and tunnel hostnames when exposed externally; rely on Bearer auth.
        transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        )
    else:
        transport_security = None

    inner_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=transport_security,
        host=host,
    )
    expected_token = (auth_token or "").strip()

    async def _asgi_wrapper(scope: Scope, receive: Receive, send: Send) -> None:
        # Forward lifespan (and any non-HTTP scope) unchanged so MCP session manager runs.
        if scope["type"] != "http":
            await inner_app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "").upper()

        if method == "GET" and path == "/health":
            response = JSONResponse(
                {
                    "status": "ok",
                    "server": "local-rag-mcp",
                    "mcp_endpoint": "/mcp",
                    "auth_enabled": bool(expected_token),
                },
                status_code=200,
            )
            await response(scope, receive, send)
            return

        if expected_token:
            headers = dict(scope.get("headers") or [])
            auth_header = headers.get(b"authorization", b"").decode("latin-1")
            scheme, _, supplied_token = auth_header.partition(" ")
            valid = scheme.lower() == "bearer" and hmac.compare_digest(
                supplied_token.strip(), expected_token
            )
            if not valid:
                response = JSONResponse(
                    {"error": "Unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return

        await inner_app(scope, receive, send)

    return _asgi_wrapper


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
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow binding streamable-http on a non-loopback host without MCP_AUTH_TOKEN.",
    )
    args = parser.parse_args()

    logger.info("Starting local-rag-mcp server with transport=%s", args.transport)
    if args.transport == "streamable-http":
        if not os.getenv("RAG_ALLOWED_INGEST_DIR", "").strip():
            os.environ["RAG_ALLOWED_INGEST_DIR"] = str(PROJECT_ROOT / "sample_docs")

        auth_token = os.getenv("MCP_AUTH_TOKEN", "").strip()
        if (
            not _is_loopback_host(args.host)
            and not auth_token
            and not args.allow_unauthenticated
        ):
            logger.error(
                "Refusing to bind %s without MCP_AUTH_TOKEN. "
                "Set MCP_AUTH_TOKEN in .env or pass --allow-unauthenticated.",
                args.host,
            )
            sys.exit(2)

        allowed_hosts_raw = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
        allowed_hosts = (
            [h.strip() for h in allowed_hosts_raw.split(",") if h.strip()]
            if allowed_hosts_raw
            else None
        )

        logger.info(
            "Serving Streamable HTTP MCP at http://%s:%d/mcp (health: /health, auth=%s, allowed_ingest_dir=%s)",
            args.host,
            args.port,
            "enabled" if auth_token else "disabled",
            os.getenv("RAG_ALLOWED_INGEST_DIR"),
        )
        app = build_http_app(
            host=args.host,
            auth_token=auth_token or None,
            allowed_hosts=allowed_hosts,
        )
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
