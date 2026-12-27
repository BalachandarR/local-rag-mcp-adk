"""CLI helper to ingest files or directories into the local ChromaDB RAG store."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_mcp_server.store import LocalRAGStore


def _resolve_project_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

    parser = argparse.ArgumentParser(
        description="Ingest files or directories into the local ChromaDB knowledge base."
    )
    parser.add_argument(
        "target",
        help="Path to a file or directory to ingest (e.g. sample_docs).",
    )
    parser.add_argument(
        "--glob",
        default="**/*",
        help="Glob pattern when ingesting a directory (default: **/*).",
    )
    args = parser.parse_args()

    target = Path(args.target).expanduser()
    if not target.is_absolute():
        target = (Path.cwd() / target).resolve()

    db_path = _resolve_project_path(os.getenv("RAG_DB_PATH", "./data/chroma_db"))
    cache_dir_env = os.getenv("RAG_MODEL_CACHE_DIR", "./data/model_cache")
    cache_dir = _resolve_project_path(cache_dir_env) if cache_dir_env else None
    collection_name = os.getenv("RAG_COLLECTION_NAME", "knowledge_base")
    chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

    store = LocalRAGStore(
        db_path=db_path,
        collection_name=collection_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        cache_dir=cache_dir,
    )

    if target.is_dir():
        summary = store.ingest_directory(target, glob_pattern=args.glob)
    elif target.is_file():
        summary = store.ingest_file(target)
    else:
        print(f"Error: target does not exist: {target}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    print(json.dumps({"stats": store.stats()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
