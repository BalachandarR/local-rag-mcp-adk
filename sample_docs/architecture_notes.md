# Local MCP + RAG Architecture Notes

## Overview

This project implements a zero-cost Retrieval-Augmented Generation (RAG) architecture using open-source components and OpenRouter's free LLM tier:

1. **Google ADK (`google-adk`)**: Orchestrates the conversational agent (`local_rag_agent`), manages sessions, and invokes tools via `McpToolset`.
2. **LLM Provider**: Defaults to **OpenRouter free tier** (`OPENROUTER_MODEL=openrouter/free`, normalized to `openrouter/openrouter/free` for LiteLLM), with optional `.env` switches for local **Ollama** (`ollama_chat/<model>`) or **Gemini Free Tier**.
3. **MCP v2 Server (`rag_mcp_server`)**: Uses `mcp.server.mcpserver.MCPServer` to expose RAG ingestion, search, listing, and deletion tools over the Model Context Protocol (`stdio` by default, or `streamable-http`).
4. **ChromaDB + ONNX Embeddings**: Stores document chunks and 384-dimensional cosine-normalized vectors locally on disk using `all-MiniLM-L6-v2` via `ONNXMiniLM_L6_V2` cached under `data/model_cache/`.

## Transport & Ports

- **Default transport:** `stdio` (JSON-RPC over stdin/stdout). The server must never write logs or debug prints to `stdout` when using `stdio`.
- **Optional HTTP transport:** `streamable-http`, bound to host `127.0.0.1` and port **`8000`** by default.
- **OpenRouter router model:** `openrouter/free` automatically picks an available free model that supports tool calling.
- **Optional local Ollama endpoint:** `http://localhost:11434`, accessed through LiteLLM using the `ollama_chat/<model>` prefix (default model: `qwen2.5:7b`).

## Chunking Strategy

Documents are split on Markdown heading boundaries (`#` through `######`) and blank-line paragraph breaks. Default chunk size is **800 characters** with **150 characters** of word-aligned overlap. Re-ingesting a document deletes its previous chunks before upserting so stale trailing chunks never remain in the index.

## MCP Tools & Resources

- `search_knowledge_base(query, top_k=5, source_filter=None)`
- `ingest_text(title, content, source="manual")`
- `ingest_file(file_path)`
- `ingest_directory(directory_path, glob_pattern="**/*")`
- `list_documents()`
- `delete_document(doc_id)`
- Resource `rag://stats` returning collection statistics and embedding model info.
