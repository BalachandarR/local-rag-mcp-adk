# Architecture, Interfaces & Execution Flows

This document describes every interface in this **\$0-cost MCP + RAG + Google ADK** project, how the layers are wired together across process boundaries, and the complete end-to-end execution flows.

---

## 1. System Overview

The system splits responsibilities across **three layers**:

1. **Agent Layer (`rag_agent/`)**: Google ADK (`LlmAgent`) handles user sessions, prompt grounding, LLM calls (via LiteLLM to OpenRouter's free tier by default), and MCP tool orchestration (`McpToolset`).
2. **Protocol Layer (`rag_mcp_server/server.py`)**: An MCP v2 server (`mcp.server.mcpserver.MCPServer`) exposes RAG operations as standard MCP tools and resources over `stdio` JSON-RPC 2.0 (or optional `streamable-http`).
3. **Storage & Retrieval Layer (`rag_mcp_server/store.py`, `chunker.py`, `scripts/ingest.py`)**: Pure-local document parsing, heading/paragraph-aware chunking, ONNX Runtime embeddings (`all-MiniLM-L6-v2`), and persistent ChromaDB cosine vector search.

```mermaid
flowchart TB
    subgraph Entry["Entry Points"]
        User["User (adk web / adk run rag_agent)"]
        CLI["CLI Ingest (scripts/ingest.py)"]
        Ext["External MCP Client (Cursor / Claude / HTTP)"]
    end

    subgraph AgentProc["Process 1: Google ADK Agent (rag_agent)"]
        Init["rag_agent/__init__.py (exports agent)"]
        Agent["root_agent: LlmAgent ('local_rag_agent')"]
        Model["build_model() -> LiteLlm / Gemini"]
        Toolset["rag_mcp_toolset: McpToolset (StdioConnectionParams)"]
    end

    subgraph LLMCloud["LLM Provider Interface"]
        OR["OpenRouter Free Tier ('openrouter/free', default)"]
        Ollama["Local Ollama ('ollama_chat/<model>', optional)"]
        Gemini["Gemini Free Tier ('GEMINI_MODEL', optional)"]
    end

    subgraph MCPProc["Process 2: MCP v2 Server (rag_mcp_server.server)"]
        MCP["MCPServer ('local-rag-mcp')"]
        Tools["6 @mcp.tool() endpoints"]
        Res["@mcp.resource('rag://stats')"]
        Singleton["get_store() lazy singleton"]
    end

    subgraph LocalRAG["Local Zero-Cost RAG Engine"]
        Store["LocalRAGStore (rag_mcp_server/store.py)"]
        Chunker["load_file_text() + chunk_text() (chunker.py)"]
        ONNX["ONNXMiniLM_L6_V2 (data/model_cache/)"]
        Chroma["chromadb.PersistentClient (data/chroma_db/)"]
    end

    User --> Init --> Agent
    Agent --> Model
    Model --> OR
    Model -.-> Ollama
    Model -.-> Gemini
    Agent --> Toolset
    Toolset -->|"stdin / stdout (JSON-RPC 2.0)"| MCP
    Ext -.->|"stdio or streamable-http (/mcp)"| MCP
    MCP --> Tools --> Singleton
    MCP --> Res --> Singleton
    Singleton --> Store
    CLI -->|"direct Python import"| Store
    Store --> Chunker
    Store --> ONNX
    Store --> Chroma
```

---

## 2. Detailed Breakdown of Every Interface

### Interface 1: User ↔ Google ADK (`adk web` / `adk run`)

- **Role:** Hosts the interactive web UI or terminal chat loop, manages conversation sessions, and runs the agent's turn/tool-calling loop.
- **Source Files:**
  - [rag_agent/__init__.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_agent/__init__.py) — exports `agent` (required for ADK package discovery).
  - [rag_agent/agent.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_agent/agent.py) — defines `root_agent`.
- **Contract:**
  - ADK discovers `rag_agent.agent.root_agent`, an `LlmAgent` with `name="local_rag_agent"`.
  - Grounding `instruction` enforces:
    1. Always call `search_knowledge_base` before answering factual questions.
    2. Cite exact `source` (plus `doc_id` / `section` when available).
    3. Never fabricate facts missing from retrieved chunks.
    4. Use `ingest_text`, `ingest_file`, `ingest_directory`, `list_documents`, or `delete_document` when asked to manage documents.
- **Inputs / Outputs:** Natural-language user messages in → grounded text responses (with tool-call traces in `adk web`) out.
- **Commands:**
  - Web UI: `uv run adk web` (select `rag_agent`)
  - CLI: `uv run adk run rag_agent`

---

### Interface 2: Google ADK ↔ LLM Provider (`LiteLlm` / Gemini)

- **Role:** Translates ADK messages and MCP tool JSON schemas into provider-specific chat completion requests and parses tool calls back into ADK events.
- **Source File:** [rag_agent/agent.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_agent/agent.py) (`normalize_openrouter_model()`, `build_model()`).
- **Provider Modes (selected by `LLM_PROVIDER` in `.env`):**

| `LLM_PROVIDER` | Env Variables | Object Returned by `build_model()` | Wire Behavior |
| --- | --- | --- | --- |
| `openrouter` *(default)* | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (`openrouter/free`) | `LiteLlm(model=normalize_openrouter_model(raw))` | Sends `model="openrouter/free"` to OpenRouter; OpenRouter auto-routes to a free model supporting tool calling. |
| `ollama` *(optional, offline)* | `OLLAMA_API_BASE` (`http://localhost:11434`), `OLLAMA_MODEL` (`qwen2.5:7b`) | `LiteLlm(model=f"ollama_chat/{ollama_model}")` | Calls local Ollama chat endpoint (uses `ollama_chat/`, not `ollama/`, for reliable ADK tool calling). |
| `gemini` *(optional, free tier)* | `GOOGLE_API_KEY`, `GEMINI_MODEL` (`gemini-2.5-flash`) | Plain model name string (e.g. `"gemini-2.5-flash"`) | Uses ADK's native `google-genai` integration directly. |

- **OpenRouter Model Normalization (`normalize_openrouter_model`):**
  - LiteLLM strips the leading `openrouter/` provider prefix before calling the OpenRouter API, so:
    - `"openrouter/free"` → `"openrouter/openrouter/free"` (OpenRouter receives `"openrouter/free"`).
    - `"meta-llama/llama-3.3-70b-instruct:free"` → `"openrouter/meta-llama/llama-3.3-70b-instruct:free"`.
    - Already-prefixed values (`startswith("openrouter/")` and `count("/") >= 2`) are kept unchanged.
    - Empty/whitespace falls back to `"openrouter/openrouter/free"`.
  - If `OPENROUTER_API_KEY` is blank at import time, `build_model()` logs a warning instead of raising so offline imports and tests still work.
  - Any unknown `LLM_PROVIDER` raises `ValueError`.

---

### Interface 3: Google ADK ↔ MCP Server Transport (`McpToolset` ↔ `MCPServer`)

- **Role:** Decouples the agent runtime from the RAG implementation using the standard Model Context Protocol (`mcp==2.4.1`).
- **Source Files:**
  - Client side: `rag_mcp_toolset` in [rag_agent/agent.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_agent/agent.py)
  - Server side: `mcp = MCPServer("local-rag-mcp", ...)` and `main()` in [rag_mcp_server/server.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_mcp_server/server.py)
- **Default Transport (`stdio`):**
  - `McpToolset` uses `StdioConnectionParams(timeout=30.0)` wrapping:
    ```python
    StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_mcp_server.server"],
        env=_build_mcp_server_env(),
        cwd=str(PROJECT_ROOT),
    )
    ```
  - **Framing Contract:**
    - `stdout` is strictly reserved for MCP JSON-RPC 2.0 frames.
    - `logging.basicConfig(..., stream=sys.stderr)` sends all server logs to `stderr`.
    - `ANONYMIZED_TELEMETRY=False` and `PYTHONUNBUFFERED=1` prevent stray noise or buffered frames.
- **Alternate Transport (`streamable-http` with Security Wrapper):**
  - Start standalone: `uv run python -m rag_mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8001`
  - Serves MCP over HTTP at `http://<host>:8001/mcp` and an unauthenticated health check at `GET /health` via `build_http_app()` (a pure ASGI wrapper that forwards `lifespan` scopes unchanged so MCP's StreamableHTTP session manager runs properly).
  - **Authentication:** Checks `Authorization: Bearer <MCP_AUTH_TOKEN>` using constant-time `hmac.compare_digest`. Refuses to bind non-loopback hosts without `MCP_AUTH_TOKEN` unless `--allow-unauthenticated` is explicitly passed.
  - **DNS Rebinding / Host Protection:** Uses `TransportSecuritySettings` (custom `MCP_ALLOWED_HOSTS` allowlist when set; disables DNS rebinding check on non-loopback binds where Bearer auth protects `/mcp`; keeps default localhost protection on loopback).
  - **Ingestion Path Guardrail (`_validate_ingest_path()`):** In `streamable-http` mode, defaults `RAG_ALLOWED_INGEST_DIR` to `./sample_docs` and rejects `ingest_file` / `ingest_directory` paths outside that directory with `PermissionError`.
- **External Clients (`external_client/`):**
  - `external_client/client.py` — standalone CLI client built on `mcp.client.streamable_http.streamable_http_client` + `create_mcp_http_client(headers=...)` + `ClientSession`.
  - `external_client/remote_adk_agent/agent.py` — standalone ADK `LlmAgent` (`remote_rag_agent`) connected via `StreamableHTTPConnectionParams(url=..., headers=...)`.

---

### Interface 4: MCP Tools & Resources Contract (`rag_mcp_server/server.py`)

Every tool delegates to the lazy singleton `get_store() -> LocalRAGStore` and returns a formatted JSON string.

| Kind | Name / URI | Signature | JSON Response Schema |
| --- | --- | --- | --- |
| Tool | `search_knowledge_base` | `(query: str, top_k: int = 5, source_filter: str \| None = None) -> str` | `{"query": str, "count": int, "results": [{"doc_id", "title", "source", "chunk_index", "section", "score", "text"}]}` |
| Tool | `ingest_text` | `(title: str, content: str, source: str = "manual") -> str` | `{"doc_id": str, "title": str, "source": str, "chunks_indexed": int}` |
| Tool | `ingest_file` | `(file_path: str) -> str` | `{"doc_id": str, "title": str, "source": str, "chunks_indexed": int}` |
| Tool | `ingest_directory` | `(directory_path: str, glob_pattern: str = "**/*") -> str` | `{"directory": str, "files_indexed": int, "total_chunks": int, "results": [...], "errors": [{"file", "error"}]}` |
| Tool | `list_documents` | `() -> str` | `{"count": int, "documents": [{"doc_id", "title", "source", "chunk_count"}]}` |
| Tool | `delete_document` | `(doc_id: str) -> str` | `{"doc_id": str, "deleted_chunks": int}` |
| Resource | `rag://stats` | `mime_type="application/json"` | `{"collection_name": str, "db_path": str, "document_count": int, "chunk_count": int, "embedding_model": "all-MiniLM-L6-v2 (local ONNX)"}` |
| Resource | `rag://documents` | `mime_type="application/json"` | `{"count": int, "documents": [{"doc_id", "title", "source", "chunk_count"}]}` |
| Resource Template | `rag://documents/{doc_id}` | `mime_type="application/json"` | `{"doc_id", "title", "source", "chunk_count", "chunks": [...], "full_text": str}` *(or `{"error": ..., "doc_id": ...}`)* |

> **Note:** Both `rag_agent` and `remote_adk_agent` set `use_mcp_resources=True` on `McpToolset`, enabling ADK's `load_mcp_resource` tool alongside the 6 MCP tools. A reusable `mcp.json` at the repo root declares both `stdio` and HTTP (`Authorization: Bearer ${MCP_AUTH_TOKEN}`) server entries.

---

### Interface 5: Local RAG Store Python Interface (`LocalRAGStore`)

- **Role:** Encapsulates chunking, idempotent upsert/delete, metadata grouping, and vector similarity search behind a clean Python API shared by both the MCP server (`get_store()`) and the CLI ingestion helper ([scripts/ingest.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/scripts/ingest.py)).
- **Source File:** [rag_mcp_server/store.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_mcp_server/store.py)
- **Constructor:**
  ```python
  LocalRAGStore(
      db_path: str | Path,
      collection_name: str = "knowledge_base",
      chunk_size: int = 800,
      chunk_overlap: int = 150,
      cache_dir: str | Path | None = None,
  )
  ```
- **Deterministic Document ID (`make_doc_id(source)`):**
  - Builds `<slug>-<8-char-sha1>` from the normalized source string (e.g. `company-handbook-13421540`).
  - For `ingest_text(..., source="manual")`, hashes `f"manual:{clean_title}"` so distinct manual notes don't collide.
- **Methods & Guarantees:**
  - `ingest_text(title, content, source="manual", doc_id=None, extra_metadata=None)` — deletes all existing chunks with `where={"doc_id": resolved_doc_id}` *before* calling `upsert(ids=[f"{doc_id}::chunk_{i}"], ...)` so shrinking a document never leaves stale trailing chunks. Keeps only primitive metadata values (`str`, `int`, `float`, `bool`).
  - `ingest_file(file_path)` — loads via `load_file_text()`, uses resolved absolute path as `source` and file stem as `title`.
  - `ingest_directory(directory_path, glob_pattern="**/*")` — skips ignored directories (`.git`, `.venv`, `__pycache__`, `node_modules`, `chroma_db`, `model_cache`), skips unsupported extensions, and collects per-file errors without aborting the batch.
  - `search(query, top_k=5, source_filter=None)` — returns `[]` cleanly on empty query, `top_k <= 0`, empty collection, or empty filter match. Clamps `n_results` to `min(top_k, available)` so ChromaDB never raises an error when fewer chunks exist than `top_k`.
  - `list_documents()` — aggregates unique `doc_id`s from `collection.get(include=["metadatas"])` sorted by `doc_id`.
  - `get_document(doc_id)` — returns ordered chunks and reconstructed `full_text` for a single `doc_id` (or `None` if not found), backing `rag://documents/{doc_id}`.
  - `delete_document(doc_id)` — deletes all matching chunk IDs and returns `deleted_chunks`.
  - `stats()` — returns collection name, resolved DB path, document count, chunk count, and embedding model name.

---

### Interface 6: Document Loader & Chunker Interface (`rag_mcp_server/chunker.py`)

- **Role:** Converts raw files into clean text and splits text into semantically coherent, overlapping chunks.
- **Source File:** [rag_mcp_server/chunker.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_mcp_server/chunker.py)
- **Public Contract:**
  - `SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".py", ".json", ".csv", ".pdf"})`
  - `DocumentChunk` (frozen dataclass): `doc_id`, `source`, `title`, `chunk_index`, `text`, `metadata`.
  - `load_file_text(file_path: Path) -> tuple[str, dict[str, Any]]`:
    - Validates file existence and supported extension.
    - For `.pdf`: uses `pypdf.PdfReader` and prefixes each non-empty page with `[Page N]`, recording `page_count` in metadata.
    - For text/code/markdown files: reads UTF-8 with `errors="replace"`.
    - Records `extension` in metadata.
  - `chunk_text(text, *, doc_id, source, title, chunk_size=800, chunk_overlap=150, extra_metadata=None) -> list[DocumentChunk]`:
    - Splits on Markdown heading boundaries (`\n(?=#{1,6}\s)`), tracking `section`.
    - **Orphan-heading prevention:** attaches a standalone heading line to the first body paragraph in that section (and prefixes split sub-chunks if that first paragraph exceeds `chunk_size`) so chunks never contain just a bare heading like `## Transport & Ports`.
    - Packs paragraphs up to `chunk_size`, starting a new chunk on section changes or overflow with word-aligned `chunk_overlap` from `_tail_overlap()`.
    - Splits oversized single paragraphs on word boundaries via `_split_oversized_text()`.
    - Emits metadata: `doc_id`, `source`, `title`, `chunk_index`, `total_chunks`, optional `section`, plus file metadata (`extension`, optional `page_count`).

---

### Interface 7: Vector Database & Local Embedding Interface (ChromaDB + ONNX)

- **Role:** Generates dense vectors locally at \$0 and performs persistent approximate nearest-neighbor cosine search on disk.
- **Source File:** `_build_embedding_function()` and `LocalRAGStore.__init__()` in [rag_mcp_server/store.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/rag_mcp_server/store.py)
- **Embedding Interface:**
  - Uses `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2` (`all-MiniLM-L6-v2`, 384-dimensional vectors).
  - Overrides `ef.DOWNLOAD_PATH` to `RAG_MODEL_CACHE_DIR` (`./data/model_cache` resolved to an absolute path) so the model is downloaded once and reused completely offline afterwards.
- **Storage Interface:**
  - `chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))` persisting to `./data/chroma_db`.
  - Collection created/opened with `metadata={"hnsw:space": "cosine"}`.
  - Cosine distance `d` returned by ChromaDB is converted to similarity score via:
    ```python
    score = round(1.0 - float(dist), 4)
    ```

---

## 3. How the Interfaces Are Tied Together

Configuration flows from `.env` through **two** entry points:
- **Agent path:** `rag_agent/agent.py` loads `PROJECT_ROOT / ".env"`, configures the LLM via `build_model()`, and passes **resolved absolute RAG paths** into the spawned MCP server subprocess through `_build_mcp_server_env()`.
- **Direct CLI/Server path:** `rag_mcp_server/server.py` and `scripts/ingest.py` also load `PROJECT_ROOT / ".env"` and resolve relative paths against `PROJECT_ROOT`, so running from any working directory always points at the same `data/chroma_db/` and `data/model_cache/`.

| `.env` Variable | Default | Read By | Forwarded via `_build_mcp_server_env()`? |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | `openrouter` | `rag_agent/agent.py` | Inherited (`dict(os.environ)`) |
| `OPENROUTER_API_KEY` | *(empty — user adds key)* | LiteLLM via `rag_agent/agent.py` | Inherited |
| `OPENROUTER_MODEL` | `openrouter/free` | `rag_agent/agent.py` | Inherited |
| `OLLAMA_API_BASE` | `http://localhost:11434` | LiteLLM (`ollama` mode) | Inherited |
| `OLLAMA_MODEL` | `qwen2.5:7b` | `rag_agent/agent.py` | Inherited |
| `GEMINI_MODEL` | `gemini-2.5-flash` | `rag_agent/agent.py` | Inherited |
| `RAG_DB_PATH` | `./data/chroma_db` | `server.py`, `scripts/ingest.py` | Yes — resolved to absolute path |
| `RAG_MODEL_CACHE_DIR` | `./data/model_cache` | `server.py`, `scripts/ingest.py` | Yes — resolved to absolute path |
| `RAG_COLLECTION_NAME` | `knowledge_base` | `server.py`, `scripts/ingest.py` | Yes |
| `RAG_CHUNK_SIZE` | `800` | `server.py`, `scripts/ingest.py` | Yes |
| `RAG_CHUNK_OVERLAP` | `150` | `server.py`, `scripts/ingest.py` | Yes |
| `ANONYMIZED_TELEMETRY` | `False` | `store.py`, `server.py`, `scripts/ingest.py` | Yes — forced `"False"` |
| `MCP_SERVER_URL` | `http://127.0.0.1:8001/mcp` | `external_client/client.py`, `remote_adk_agent/agent.py` | No (client-side only) |
| `MCP_AUTH_TOKEN` | *(generate random secret)* | `server.py` (HTTP mode), `external_client/` | No (HTTP server & client) |
| `RAG_ALLOWED_INGEST_DIR` | `./sample_docs` (HTTP mode) | `server.py` (`_validate_ingest_path()`) | No (HTTP mode default) |
| `MCP_ALLOWED_HOSTS` | *(empty)* | `server.py` (`build_http_app()`) | No (optional HTTP allowlist) |

---

## 4. End-to-End Execution Flows

### Flow 1: Startup & MCP Tool Discovery

```mermaid
sequenceDiagram
    actor User
    participant ADK as "Google ADK (adk web / run)"
    participant Agent as "rag_agent/agent.py"
    participant Toolset as "McpToolset (StdioConnectionParams)"
    participant Server as "rag_mcp_server.server (subprocess)"

    User->>ADK: Launch ADK & select rag_agent
    ADK->>Agent: Import rag_agent -> root_agent
    Agent->>Agent: Load .env, build_model(), create rag_mcp_toolset
    ADK->>Toolset: Get tools for local_rag_agent
    Toolset->>Server: Spawn python -m rag_mcp_server.server (cwd=PROJECT_ROOT, env)
    Toolset->>Server: JSON-RPC initialize (stdin)
    Server-->>Toolset: InitializeResult (capabilities) (stdout)
    Toolset->>Server: JSON-RPC tools/list
    Server-->>Toolset: 6 tool schemas (search, ingest_*, list, delete)
    Toolset-->>ADK: Adapted ADK tool declarations
```

*Note:* `get_store()` is initialized **lazily** on the first tool/resource call, so MCP handshake and `tools/list` finish quickly without waiting to load ONNX Runtime until needed.

---

### Flow 2: RAG Question-Answering Loop

```mermaid
sequenceDiagram
    actor User
    participant ADK as "Google ADK Runner"
    participant LLM as "LiteLLM -> OpenRouter (openrouter/free)"
    participant MCP as "MCPServer (stdio JSON-RPC)"
    participant Store as "LocalRAGStore"
    participant DB as "ONNX + ChromaDB"

    User->>ADK: "How many PTO days do employees get?"
    ADK->>LLM: Messages + system instruction + 6 MCP tool schemas
    LLM-->>ADK: tool_call: search_knowledge_base(query="PTO days employees get", top_k=5)
    ADK->>MCP: JSON-RPC tools/call (search_knowledge_base)
    MCP->>Store: get_store().search(query, top_k=5, source_filter=None)
    Store->>DB: Embed query locally (ONNX) + cosine query
    DB-->>Store: Top-k documents, metadatas, distances
    Store-->>MCP: Scored chunks (score = 1 - distance)
    MCP-->>ADK: JSON text payload (query, count, results)
    ADK->>LLM: Conversation + tool_result JSON
    LLM-->>ADK: Grounded answer citing source/section (e.g. "22 days...")
    ADK-->>User: Final response with source citation
```

---

### Flow 3: Document Ingestion (CLI & Agent Tool Paths)

Documents enter the same `LocalRAGStore` pipeline whether ingested offline via CLI or dynamically by the agent:

```mermaid
sequenceDiagram
    actor User
    participant CLI as "scripts/ingest.py"
    participant Agent as "Google ADK Agent"
    participant MCP as "MCPServer"
    participant Store as "LocalRAGStore"
    participant Chunker as "chunker.py"
    participant DB as "ONNX + ChromaDB"

    alt Path A: CLI Bulk Ingestion
        User->>CLI: uv run python scripts/ingest.py sample_docs
        CLI->>Store: ingest_directory(sample_docs)
    else Path B: Agent-Driven Ingestion over MCP
        User->>Agent: "Index this note / file..."
        Agent->>MCP: tools/call ingest_text / ingest_file / ingest_directory
        MCP->>Store: ingest_text(...) / ingest_file(...) / ingest_directory(...)
    end

    Store->>Chunker: load_file_text(path) [for files]
    Store->>Store: make_doc_id(source)
    Store->>Chunker: chunk_text(content, chunk_size, chunk_overlap)
    Chunker-->>Store: list[DocumentChunk]
    Store->>DB: get(where={"doc_id": id}) -> delete stale chunk IDs
    Store->>DB: upsert(ids, documents, metadatas) [ONNX embeds chunks locally]
    DB-->>Store: Persisted to data/chroma_db/
    Store-->>MCP: Summary JSON (doc_id, chunks_indexed)
```

---

### Flow 4: Reusing the MCP Server from External Clients

Because all RAG logic lives behind `rag_mcp_server.server`, any MCP-compatible client can reuse the exact same knowledge base without Google ADK:

- **Stdio client:** Launch `uv run python -m rag_mcp_server.server` (as verified end-to-end in [tests/test_mcp_server.py](file:///Users/jasmithpranauvbalachandar/Downloads/mcp_rcp/tests/test_mcp_server.py)).
- **HTTP client:** Run `uv run python -m rag_mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8000` and connect to `http://127.0.0.1:8000/mcp`.

---

## 5. Key Guardrails & Pitfalls Handled

- **Clean `stdio` framing:** All server logs go to `sys.stderr`; ChromaDB telemetry is disabled via `ANONYMIZED_TELEMETRY=False`. Any print to `stdout` would corrupt MCP JSON-RPC messages.
- **OpenRouter LiteLLM prefix:** `normalize_openrouter_model()` converts `openrouter/free` → `openrouter/openrouter/free` so LiteLLM strips its own prefix and sends the exact `openrouter/free` router ID to OpenRouter.
- **Ollama tool-calling prefix:** `ollama` mode uses `ollama_chat/<model>` rather than `ollama/<model>` so LiteLLM preserves chat history and tool calls cleanly in ADK.
- **No orphaned heading chunks:** `chunker.py` keeps standalone Markdown headings attached to their first body paragraph (and repeats the heading on split sub-chunks).
- **Idempotent re-ingestion:** `LocalRAGStore.ingest_text()` deletes existing chunks for the deterministic `doc_id` before upserting so shortened/updated files never leave stale trailing chunks.
- **Safe search bounds:** `LocalRAGStore.search()` checks both empty collections and filtered counts before querying so `n_results` never exceeds available chunks.
- **Offline-capable embeddings:** `ONNXMiniLM_L6_V2.DOWNLOAD_PATH` is pointed to `data/model_cache/` inside the project; after the one-time download, embeddings and tests run completely offline at \$0.
