"""Tests for external Streamable HTTP MCP auth, path guardrails, and remote ADK agent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from starlette.testclient import TestClient

from rag_mcp_server.server import _validate_ingest_path, build_http_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_validate_ingest_path_enforces_allowed_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = PROJECT_ROOT / "sample_docs"
    monkeypatch.setenv("RAG_ALLOWED_INGEST_DIR", str(allowed))

    # File inside allowed dir succeeds.
    ok_path = _validate_ingest_path("sample_docs/company_handbook.md")
    assert ok_path == (allowed / "company_handbook.md").resolve()

    # Paths outside allowed dir are rejected.
    with pytest.raises(PermissionError, match="outside allowed ingestion directory"):
        _validate_ingest_path(".env")

    with pytest.raises(PermissionError, match="outside allowed ingestion directory"):
        _validate_ingest_path("/etc/hosts")


def test_http_app_health_and_bearer_auth() -> None:
    app = build_http_app(host="0.0.0.0", auth_token="secret-token-123")
    with TestClient(app) as client:
        # /health is unauthenticated and reports auth status.
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["mcp_endpoint"] == "/mcp"
        assert body["auth_enabled"] is True

        # Missing token -> 401.
        no_auth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert no_auth.status_code == 401
        assert no_auth.headers.get("www-authenticate") == "Bearer"

        # Wrong token -> 401.
        bad_auth = client.post(
            "/mcp",
            headers={"Authorization": "Bearer wrong-token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert bad_auth.status_code == 401

        # Valid token passes auth middleware (must not return 401).
        good_auth = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer secret-token-123",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert good_auth.status_code != 401


def test_remote_adk_agent_uses_streamable_http() -> None:
    from external_client.remote_adk_agent.agent import root_agent

    assert root_agent.name == "remote_rag_agent"
    assert len(root_agent.tools) == 1
    toolset = root_agent.tools[0]
    assert isinstance(toolset._connection_params, StreamableHTTPConnectionParams)
    assert toolset._connection_params.url.endswith("/mcp")
    assert toolset._use_mcp_resources is True
    assert "{" not in root_agent.instruction


def test_local_adk_agent_enables_mcp_resources() -> None:
    from rag_agent.agent import root_agent

    assert root_agent.name == "local_rag_agent"
    assert len(root_agent.tools) == 1
    assert root_agent.tools[0]._use_mcp_resources is True
    assert "{" not in root_agent.instruction


def test_mcp_json_config_valid_and_no_hardcoded_secret() -> None:
    cfg = json.loads((PROJECT_ROOT / "mcp.json").read_text(encoding="utf-8"))
    servers = cfg["mcpServers"]
    assert "local-rag-mcp-stdio" in servers
    assert "local-rag-mcp-http" in servers
    assert servers["local-rag-mcp-http"]["headers"]["Authorization"] == "Bearer ${MCP_AUTH_TOKEN}"
