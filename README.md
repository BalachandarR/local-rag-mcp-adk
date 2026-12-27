# Zero-Cost MCP + RAG with Google ADK & OpenRouter

A **\$0-cost** Retrieval-Augmented Generation (RAG) system powered by **Google Agent Development Kit (`google-adk`)**, a custom **MCP v2 (`MCPServer`)** server, persistent **ChromaDB**, local **ONNX embeddings** (`all-MiniLM-L6-v2`), and **OpenRouter's free model tier** — plus optional switches for fully local **Ollama** or **Gemini Free Tier**.

## Documentation

- **New to the project?** Start with the plain-English [Code Guide for Beginners](docs/CODE_GUIDE_FOR_BEGINNERS.md) and [Interfaces Explained Simply](docs/INTERFACES_EXPLAINED.md).
- **Deep technical reference:** See [ARCHITECTURE.md](ARCHITECTURE.md) for exact interface contracts, JSON schemas, `.env` wiring, and Mermaid sequence diagrams.

## Architecture

```mermaid
flowchart LR
    User["User (adk web / adk run)"] --> Agent["Google ADK Agent (rag_agent)"]
    Agent -->|"LiteLlm: openrouter/openrouter/free"| OR["OpenRouter Free Tier ($0)"]
    Agent -->|"McpToolset (stdio JSON-RPC)"| MCP["MCPServer RAG Server (rag_mcp_server)"]
    MCP --> Store["LocalRAGStore"]
    Store --> Chroma["ChromaDB (persistent local disk)"]
    Store --> ONNX["ONNXMiniLM_L6_V2 (local embeddings)"]
```

## Features

- **\$0 cost:**
  - **LLM:** OpenRouter free tier (`openrouter/free` auto-routes to an available free tool-calling model).
  - **Embeddings:** Local `all-MiniLM-L6-v2` via ONNX Runtime — zero embedding API calls.
  - **Vector DB:** Local persistent ChromaDB in `data/chroma_db/`.
- **Switchable LLM providers in `.env`:**
  - `LLM_PROVIDER=openrouter` *(default — free OpenRouter models)*
  - `LLM_PROVIDER=ollama` *(100% offline local LLM)*
  - `LLM_PROVIDER=gemini` *(Google AI Studio Free Tier)*
- **MCP v2 Server (`rag_mcp_server`)** built with `mcp.server.mcpserver.MCPServer`, exposing 6 tools and 3 resources over `stdio` (or optional `--transport streamable-http`):
  - `search_knowledge_base(query, top_k=5, source_filter=None)`
  - `ingest_text(title, content, source="manual")`
  - `ingest_file(file_path)`
  - `ingest_directory(directory_path, glob_pattern="**/*")`
  - `list_documents()`
  - `delete_document(doc_id)`
  - Resources: `rag://stats`, `rag://documents`, and `rag://documents/{doc_id}` (wired into both ADK agents via `use_mcp_resources=True`)
- **Plug-and-play `mcp.json`** at the repo root for both `stdio` and Bearer-authenticated HTTP MCP clients (`${MCP_AUTH_TOKEN}`, no hardcoded secrets).

### MCP Resources in Action

**Available MCP Server Resources & Templates (`external_client/client.py resources`):**

![MCP Server Resources List](docs/images/mcp_resources_list.png)

**Google ADK Web UI loading MCP resources:**

![MCP Resources in Google ADK Web UI](docs/images/mcp_resources_adk_ui.png)
- **Supported document types:** `.md`, `.markdown`, `.txt`, `.py`, `.json`, `.csv`, and `.pdf` (via `pypdf`).
- **Heading- and paragraph-aware chunking** with configurable size/overlap and idempotent re-ingestion.

## Quickstart

### 1. Install dependencies

```bash
uv sync
```

### 2. Add your free OpenRouter API key

Create a free API key at [https://openrouter.ai/keys](https://openrouter.ai/keys) and add it to `.env`:

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-v1-your-free-key
OPENROUTER_MODEL=openrouter/free
```

*(You can also pin a specific free tool-capable model slug such as `meta-llama/llama-3.3-70b-instruct:free`.)*

> **Note:** `openrouter/free` automatically selects an available free model that supports tool calling when the request includes tools. Free models are subject to OpenRouter rate limits; if a model is temporarily busy, retry or pin another `:free` model in `.env`.

### 3. Ingest the sample documents

```bash
uv run python scripts/ingest.py sample_docs
```

On the first run, ChromaDB downloads the lightweight `all-MiniLM-L6-v2` ONNX model into `data/model_cache/`. Every subsequent embedding and search runs completely offline at \$0.

### 4. Run the Google ADK agent

Launch the interactive ADK web UI:

```bash
uv run adk web
```

Open the URL printed in your terminal, select `rag_agent`, and ask questions like:
- *"How many PTO days do employees get?"*
- *"What port does the MCP server use in HTTP mode?"*
- *"List all documents in the knowledge base."*

Or run in the terminal:

```bash
uv run adk run rag_agent
```

## Optional Configurations

### Fully offline mode (Ollama)

Edit `.env`:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_API_BASE=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
```

Make sure Ollama is running and you have pulled a tool-capable model (`ollama pull qwen2.5:7b`).

### Google AI Studio Free Tier (Gemini)

Edit `.env`:

```dotenv
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_free_ai_studio_key
GEMINI_MODEL=gemini-2.5-flash
```

### Run the MCP server externally (HTTP mode) & client subfolder

To expose the MCP server over HTTP with Bearer token auth and restricted ingestion paths:

```bash
uv run python -m rag_mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8001
```

See [external_client/README.md](external_client/README.md) for the standalone Python HTTP client (`external_client/client.py`), the separate remote ADK agent (`remote_rag_agent`), and LAN / HTTPS tunnel instructions.

## Running Tests

The test suite runs completely offline (no OpenRouter key, Ollama daemon, or network required once the ONNX model is cached):

```bash
uv run pytest -v
```

## Project Layout

```text
.
├── pyproject.toml
├── mcp.json              # Plug-and-play MCP client config (stdio + HTTP template)
├── .env.example
├── ARCHITECTURE.md       # Detailed technical interface reference & sequence diagrams
├── docs/
│   ├── CODE_GUIDE_FOR_BEGINNERS.md  # Plain-English file-by-file guide & glossary
│   └── INTERFACES_EXPLAINED.md      # Plain-English guide to every interface & flow
├── rag_mcp_server/
│   ├── chunker.py        # File loader (.md, .txt, .pdf, code, etc.) & semantic chunker
│   ├── store.py          # Persistent ChromaDB + local ONNX embeddings wrapper
│   └── server.py         # MCP v2 MCPServer exposing RAG tools and rag://stats resource
├── rag_agent/
│   ├── __init__.py       # Exports agent module for ADK discovery
│   └── agent.py          # Google ADK LlmAgent (OpenRouter default) wired via McpToolset
├── external_client/
│   ├── client.py         # Standalone CLI client for external HTTP MCP server
│   ├── remote_adk_agent/ # Separate ADK agent connecting via Streamable HTTP
│   └── README.md         # External access, LAN, and tunnel guide
├── scripts/
│   └── ingest.py         # CLI helper to ingest files/directories into local ChromaDB
├── sample_docs/          # Example markdown documents for testing & demos
└── tests/
    ├── test_rag_store.py
    ├── test_mcp_server.py
    └── test_http_mcp.py
```
