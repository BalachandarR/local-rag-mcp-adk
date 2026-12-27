"""Standalone CLI client for the external Streamable HTTP RAG MCP server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _health_url_from_mcp_url(mcp_url: str) -> str:
    parsed = urlsplit(mcp_url)
    return urlunsplit((parsed.scheme, parsed.netloc, "/health", "", ""))


def _auth_headers(token: str | None) -> dict[str, str]:
    clean = (token or "").strip()
    return {"Authorization": f"Bearer {clean}"} if clean else {}


def _pretty_print_tool_result(label: str, result: Any) -> None:
    print(f"\n=== {label} ===")
    if not getattr(result, "content", None):
        print("(empty response)")
        return
    raw = result.content[0].text
    try:
        print(json.dumps(json.loads(raw), indent=2))
    except (json.JSONDecodeError, TypeError):
        print(raw)


async def check_health(mcp_url: str) -> dict[str, Any]:
    health_url = _health_url_from_mcp_url(mcp_url)
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(health_url)
        resp.raise_for_status()
        return resp.json()


async def run_action(args: argparse.Namespace) -> None:
    mcp_url = args.url.strip()
    headers = _auth_headers(args.token)

    if args.command == "demo":
        print("=== GET /health ===")
        print(json.dumps(await check_health(mcp_url), indent=2))

    async with create_mcp_http_client(headers=headers) as http_client:
        async with streamable_http_client(mcp_url, http_client=http_client) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                if args.command == "demo":
                    tools_res = await session.list_tools()
                    print("\n=== Available MCP Tools ===")
                    for tool in tools_res.tools:
                        print(f"- {tool.name}")

                    stats_res = await session.read_resource("rag://stats")
                    print("\n=== Resource: rag://stats ===")
                    print(stats_res.contents[0].text)

                    list_res = await session.call_tool("list_documents", {})
                    _pretty_print_tool_result("Tool: list_documents", list_res)

                    search_res = await session.call_tool(
                        "search_knowledge_base",
                        {"query": "What is Quantization?", "top_k": 3},
                    )
                    _pretty_print_tool_result(
                        'Tool: search_knowledge_base("What is Quantization?")',
                        search_res,
                    )

                elif args.command == "tools":
                    tools_res = await session.list_tools()
                    print(
                        json.dumps(
                            [
                                {"name": t.name, "description": t.description}
                                for t in tools_res.tools
                            ],
                            indent=2,
                        )
                    )

                elif args.command == "stats":
                    stats_res = await session.read_resource("rag://stats")
                    print(stats_res.contents[0].text)

                elif args.command == "resources":
                    res_list = await session.list_resources()
                    tmpl_list = await session.list_resource_templates()
                    print(
                        json.dumps(
                            {
                                "resources": [
                                    {
                                        "uri": str(r.uri),
                                        "name": r.name,
                                        "description": r.description,
                                    }
                                    for r in res_list.resources
                                ],
                                "resource_templates": [
                                    {
                                        "uri_template": t.uri_template,
                                        "name": t.name,
                                        "description": t.description,
                                    }
                                    for t in tmpl_list.resource_templates
                                ],
                            },
                            indent=2,
                        )
                    )

                elif args.command == "read-resource":
                    res = await session.read_resource(args.uri)
                    raw = res.contents[0].text
                    try:
                        print(json.dumps(json.loads(raw), indent=2))
                    except (json.JSONDecodeError, TypeError):
                        print(raw)

                elif args.command == "list":
                    res = await session.call_tool("list_documents", {})
                    _pretty_print_tool_result("list_documents", res)

                elif args.command == "search":
                    payload: dict[str, Any] = {
                        "query": args.query,
                        "top_k": args.top_k,
                    }
                    if args.source:
                        payload["source_filter"] = args.source
                    res = await session.call_tool("search_knowledge_base", payload)
                    _pretty_print_tool_result("search_knowledge_base", res)

                elif args.command == "ingest-text":
                    res = await session.call_tool(
                        "ingest_text",
                        {
                            "title": args.title,
                            "content": args.content,
                            "source": args.source,
                        },
                    )
                    _pretty_print_tool_result("ingest_text", res)

                elif args.command == "ingest-file":
                    res = await session.call_tool(
                        "ingest_file",
                        {"file_path": args.file_path},
                    )
                    _pretty_print_tool_result("ingest_file", res)

                elif args.command == "delete":
                    res = await session.call_tool(
                        "delete_document",
                        {"doc_id": args.doc_id},
                    )
                    _pretty_print_tool_result("delete_document", res)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Access the external Streamable HTTP RAG MCP server."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp"),
        help="MCP Streamable HTTP URL (default: MCP_SERVER_URL or http://127.0.0.1:8001/mcp).",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("MCP_AUTH_TOKEN", ""),
        help="Bearer auth token (default: MCP_AUTH_TOKEN from .env).",
    )

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("demo", help="Run health check, tools, stats, list, and search demo.")
    subparsers.add_parser("tools", help="List available MCP tools.")
    subparsers.add_parser("stats", help="Read rag://stats resource.")
    subparsers.add_parser("resources", help="List MCP resources and resource templates.")
    read_res_p = subparsers.add_parser("read-resource", help="Read an MCP resource URI.")
    read_res_p.add_argument("uri", help="Resource URI (e.g. rag://stats, rag://documents).")
    subparsers.add_parser("list", help="List indexed documents.")

    search_p = subparsers.add_parser("search", help="Search the remote RAG knowledge base.")
    search_p.add_argument("query", help="Natural language search query.")
    search_p.add_argument("--top-k", type=int, default=5, help="Number of chunks to return.")
    search_p.add_argument("--source", default=None, help="Optional exact source filter.")

    ingest_text_p = subparsers.add_parser("ingest-text", help="Ingest raw text.")
    ingest_text_p.add_argument("--title", required=True, help="Document title.")
    ingest_text_p.add_argument("--content", required=True, help="Text content to index.")
    ingest_text_p.add_argument("--source", default="manual", help="Source label.")

    ingest_file_p = subparsers.add_parser("ingest-file", help="Ingest a file inside the server's allowed dir.")
    ingest_file_p.add_argument("file_path", help="Path on the server inside RAG_ALLOWED_INGEST_DIR.")

    delete_p = subparsers.add_parser("delete", help="Delete a document by doc_id.")
    delete_p.add_argument("doc_id", help="Exact document ID to delete.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.command:
        args.command = "demo"
    asyncio.run(run_action(args))


if __name__ == "__main__":
    main()
