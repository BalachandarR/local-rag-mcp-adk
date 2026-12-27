"""Remote Google ADK agent wired to the external Streamable HTTP MCP server."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams

from rag_agent.agent import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp").strip()
MCP_AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN", "").strip()

_headers = {"Authorization": f"Bearer {MCP_AUTH_TOKEN}"} if MCP_AUTH_TOKEN else None

remote_mcp_toolset = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url=MCP_SERVER_URL,
        headers=_headers,
        timeout=30.0,
    ),
    use_mcp_resources=True,
)

root_agent = LlmAgent(
    name="remote_rag_agent",
    model=build_model(),
    description=(
        "A Google ADK assistant that accesses the externally exposed RAG MCP server "
        "over Streamable HTTP with Bearer token authentication."
    ),
    instruction=(
        "You are a grounded knowledge-base assistant connected to a remote RAG "
        "knowledge base via Streamable HTTP MCP tools.\n"
        "- Always call `search_knowledge_base` before answering factual questions.\n"
        "- Cite the exact `source` (and `doc_id` or `section` when available).\n"
        "- Never fabricate facts absent from retrieved context.\n"
        "- When asked to add, inspect, or remove documents, use `ingest_text`, "
        "`ingest_file`, `ingest_directory`, `list_documents`, or `delete_document`.\n"
        "- You can also read MCP resources (`rag://stats`, `rag://documents`, and "
        "`rag://documents/{doc_id}`) when helpful."
    ),
    tools=[remote_mcp_toolset],
)
