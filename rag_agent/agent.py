"""Google ADK agent wired to the local RAG MCP server with OpenRouter free tier."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("rag_agent")


def _resolve_project_path(raw: str) -> str:
    path = Path(raw).expanduser()
    return str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def normalize_openrouter_model(model_id: str) -> str:
    """Ensure an OpenRouter model identifier has LiteLLM's 'openrouter/' prefix.

    Examples:
        "openrouter/free" -> "openrouter/openrouter/free"
        "meta-llama/llama-3.3-70b-instruct:free" -> "openrouter/meta-llama/llama-3.3-70b-instruct:free"
        "openrouter/openrouter/free" -> "openrouter/openrouter/free"
    """
    cleaned = model_id.strip()
    if not cleaned:
        return "openrouter/openrouter/free"
    if cleaned.startswith("openrouter/") and cleaned.count("/") >= 2:
        return cleaned
    return f"openrouter/{cleaned}"


def build_model(provider: str | None = None) -> Any:
    """Build the configured LLM backend (OpenRouter free tier by default)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openrouter")).strip().lower()

    if selected == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY", "").strip():
            logger.warning(
                "OPENROUTER_API_KEY is not set. Add a free key from "
                "https://openrouter.ai/keys to your .env file before sending queries."
            )
        raw_model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
        return LiteLlm(model=normalize_openrouter_model(raw_model))

    if selected == "ollama":
        os.environ.setdefault("OLLAMA_API_BASE", "http://localhost:11434")
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
        # Use 'ollama_chat/' prefix so LiteLLM handles ADK tool calls properly.
        return LiteLlm(model=f"ollama_chat/{ollama_model}")

    if selected == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected}'. "
        "Choose one of: 'openrouter', 'ollama', 'gemini'."
    )


def _build_mcp_server_env() -> dict[str, str]:
    env = dict(os.environ)
    env["RAG_DB_PATH"] = _resolve_project_path(
        os.getenv("RAG_DB_PATH", "./data/chroma_db")
    )
    cache_dir_env = os.getenv("RAG_MODEL_CACHE_DIR", "./data/model_cache")
    if cache_dir_env:
        env["RAG_MODEL_CACHE_DIR"] = _resolve_project_path(cache_dir_env)
    env["RAG_COLLECTION_NAME"] = os.getenv("RAG_COLLECTION_NAME", "knowledge_base")
    env["RAG_CHUNK_SIZE"] = os.getenv("RAG_CHUNK_SIZE", "800")
    env["RAG_CHUNK_OVERLAP"] = os.getenv("RAG_CHUNK_OVERLAP", "150")
    env["ANONYMIZED_TELEMETRY"] = "False"
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


rag_mcp_toolset = McpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=sys.executable,
            args=["-m", "rag_mcp_server.server"],
            env=_build_mcp_server_env(),
            cwd=str(PROJECT_ROOT),
        ),
        timeout=30.0,
    ),
    use_mcp_resources=True,
)

root_agent = LlmAgent(
    name="local_rag_agent",
    model=build_model(),
    description=(
        "A zero-cost RAG assistant powered by Google ADK, OpenRouter free models, "
        "and a local ChromaDB + ONNX MCP server."
    ),
    instruction=(
        "You are a grounded knowledge-base assistant connected to a local RAG "
        "knowledge base via MCP tools.\n"
        "- Always call `search_knowledge_base` before answering factual questions.\n"
        "- Cite the exact `source` (and `doc_id` or `section` when available) for "
        "claims taken from retrieved chunks.\n"
        "- Never fabricate facts that are not supported by the retrieved context; "
        "if the search returns no relevant results, clearly state that the "
        "knowledge base does not contain that information.\n"
        "- When asked to add, inspect, or remove documents, use `ingest_text`, "
        "`ingest_file`, `ingest_directory`, `list_documents`, or `delete_document`.\n"
        "- You can also read MCP resources (`rag://stats`, `rag://documents`, and "
        "`rag://documents/{doc_id}`) when helpful."
    ),
    tools=[rag_mcp_toolset],
)
