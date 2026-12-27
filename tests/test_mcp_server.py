"""End-to-end stdio JSON-RPC test against the real rag_mcp_server subprocess."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CACHE_DIR = PROJECT_ROOT / "data" / "model_cache"

EXPECTED_TOOLS = {
    "search_knowledge_base",
    "ingest_text",
    "ingest_file",
    "ingest_directory",
    "list_documents",
    "delete_document",
}


def _extract_text(result) -> str:
    """Extract text payload from an MCP tool call result."""
    assert result.content, "Expected non-empty MCP tool response content"
    return result.content[0].text


async def test_mcp_server_stdio_end_to_end(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["RAG_DB_PATH"] = str(tmp_path / "mcp_chroma_db")
    env["RAG_MODEL_CACHE_DIR"] = str(MODEL_CACHE_DIR)
    env["RAG_COLLECTION_NAME"] = "mcp_test_kb"
    env["ANONYMIZED_TELEMETRY"] = "False"
    env["PYTHONUNBUFFERED"] = "1"

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_mcp_server.server"],
        env=env,
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Verify tools registered.
            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert EXPECTED_TOOLS.issubset(tool_names)

            # 2. Verify static MCP resources and resource templates.
            resources_res = await session.list_resources()
            resource_uris = {str(r.uri) for r in resources_res.resources}
            assert "rag://stats" in resource_uris
            assert "rag://documents" in resource_uris

            templates_res = await session.list_resource_templates()
            template_uris = {t.uri_template for t in templates_res.resource_templates}
            assert "rag://documents/{doc_id}" in template_uris

            stats_res = await session.read_resource("rag://stats")
            assert stats_res.contents
            stats_payload = json.loads(stats_res.contents[0].text)
            assert stats_payload["collection_name"] == "mcp_test_kb"
            assert stats_payload["chunk_count"] == 0

            # 3. Ingest text over MCP.
            ingest_res = await session.call_tool(
                "ingest_text",
                {
                    "title": "Deployment Runbook",
                    "content": (
                        "# Production Deployment\n\n"
                        "The billing service listens on port 9443 and requires "
                        "TLS 1.3 certificates rotated every 60 days."
                    ),
                    "source": "runbook://deployment",
                },
            )
            ingest_payload = json.loads(_extract_text(ingest_res))
            assert ingest_payload["chunks_indexed"] >= 1
            doc_id = ingest_payload["doc_id"]

            # 4. List documents (via tool and resource) and read doc resource template.
            list_res = await session.call_tool("list_documents", {})
            list_payload = json.loads(_extract_text(list_res))
            assert list_payload["count"] == 1
            assert list_payload["documents"][0]["doc_id"] == doc_id

            docs_resource = await session.read_resource("rag://documents")
            docs_payload = json.loads(docs_resource.contents[0].text)
            assert docs_payload["count"] == 1
            assert docs_payload["documents"][0]["doc_id"] == doc_id

            single_doc_resource = await session.read_resource(f"rag://documents/{doc_id}")
            single_doc_payload = json.loads(single_doc_resource.contents[0].text)
            assert single_doc_payload["doc_id"] == doc_id
            assert "9443" in single_doc_payload["full_text"]

            # 5. Search knowledge base.
            search_res = await session.call_tool(
                "search_knowledge_base",
                {"query": "Which port does the billing service use?", "top_k": 3},
            )
            search_payload = json.loads(_extract_text(search_res))
            assert search_payload["count"] >= 1
            assert "9443" in search_payload["results"][0]["text"]
            assert search_payload["results"][0]["source"] == "runbook://deployment"

            # 6. Delete document.
            delete_res = await session.call_tool(
                "delete_document",
                {"doc_id": doc_id},
            )
            delete_payload = json.loads(_extract_text(delete_res))
            assert delete_payload["deleted_chunks"] >= 1

            # Confirm empty again.
            list_after = await session.call_tool("list_documents", {})
            assert json.loads(_extract_text(list_after))["count"] == 0
