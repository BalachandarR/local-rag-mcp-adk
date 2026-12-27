# Code Guide for Beginners

No deep AI or backend background needed — this guide explains what every file in this project does in plain English.

---

## The Big Picture: Think of a Library

Imagine you built a smart personal library on your laptop:

- **Your documents (`sample_docs/`)** are the **books**.
- **The index-card maker (`chunker.py`)** breaks each book into small, readable **index cards** with titles and page numbers.
- **The meaning-based filing cabinet (`store.py` + `ONNX` + `ChromaDB`)** stores those index cards on your computer and can find cards by *meaning*, not just exact keywords.
- **The librarian at the desk (`server.py`)** takes requests like *"find cards about quantization"* or *"add this new PDF"* using a universal rulebook called **MCP**.
- **Your assistant (`rag_agent/agent.py`)** is built with **Google ADK**. It talks to you in a web chat, asks the librarian for matching index cards, and reads them before replying.
- **The AI brain (OpenRouter free tier)** writes the final human-friendly answer from the cards your assistant hands it.

---

## File-by-File Walkthrough

| File / Folder | Plain-English Role | When You'd Touch It |
| --- | --- | --- |
| [`rag_mcp_server/chunker.py`](../rag_mcp_server/chunker.py) | **The Index-Card Maker.** Opens files (`.pdf`, `.md`, `.txt`, `.py`, `.json`, `.csv`), extracts their text (including `[Page 1]`, `[Page 2]`, … markers for PDFs), and slices them into overlapping bite-sized chunks so search stays accurate. Keeps headings attached to their paragraphs so you never get a useless title-only card. | If you want to support a new file format (like `.docx`) or change how documents are split. |
| [`rag_mcp_server/store.py`](../rag_mcp_server/store.py) | **The Filing Cabinet Manager.** Talks to **ChromaDB** (local vector database) and **ONNX** (local meaning-encoder). Gives every document a consistent ID so re-adding an updated file replaces the old cards instead of creating duplicates. Handles searching, listing, deleting, and counting stats. | If you want to swap ChromaDB for another database or change how search scoring works. |
| [`rag_mcp_server/server.py`](../rag_mcp_server/server.py) | **The Librarian (MCP Server).** Wraps the filing cabinet behind 6 standard MCP actions (search, add text, add file, add folder, list docs, delete doc) plus 3 read-only MCP resources (`rag://stats`, `rag://documents`, `rag://documents/{doc_id}`). Runs quietly in the background when the chat agent launches it, or standalone over HTTP for other apps. | If you want to add a new tool or resource for the AI assistant (or external apps like Cursor / Claude Desktop). |
| [`mcp.json`](../mcp.json) | **Plug-and-Play Connector Card.** Ready-to-copy MCP configuration for tools like Cursor, Claude Desktop, or VS Code — includes both `stdio` and HTTP templates with `${MCP_AUTH_TOKEN}` placeholder (no hardcoded secrets). | When connecting another MCP-compatible app to this server. |
| [`rag_agent/__init__.py`](../rag_agent/__init__.py) | **The Sign on the Door.** Tells Google ADK, *"Hey, there is an agent inside this folder — look in `agent.py`."* | Almost never. |
| [`rag_agent/agent.py`](../rag_agent/agent.py) | **Your Assistant.** Built with **Google ADK (`LlmAgent`)**. Reads your `.env` settings to choose the AI brain (OpenRouter free tier by default, or optional Ollama / Gemini), starts the MCP librarian automatically, and sets the ground rules: *always search the knowledge base first, cite your sources, and never make things up.* | To change the assistant's personality, instructions, or add more tools/MCP servers. |
| [`external_client/client.py`](../external_client/client.py) | **Remote Doorbell (CLI Client).** Connects to your externally exposed HTTP MCP server (`http://...:8001/mcp`) using your `MCP_AUTH_TOKEN`, so you or another device can search, list, ingest, or delete documents from the terminal. | When testing or calling the exposed MCP server from another terminal or device. |
| [`external_client/remote_adk_agent/agent.py`](../external_client/remote_adk_agent/agent.py) | **Remote Chat Assistant.** A separate Google ADK chat agent (`remote_rag_agent`) that talks to the MCP server over HTTP with Bearer auth instead of launching a private background copy. | When you want a browser chat UI (`adk web external_client --port 8086`) connected to the external MCP server. |
| [`scripts/ingest.py`](../scripts/ingest.py) | **The Bulk Loader Shortcut.** A command-line script that drops a single file or whole folder straight into ChromaDB without needing the chat UI. | Whenever you drop new PDFs or notes into a folder and want them indexed immediately. |
| `sample_docs/` | **Example Books.** Contains `company_handbook.md`, `architecture_notes.md`, and `llm_landscape_linkedin_article.pdf` for trying out search and chat right away. | Add or replace files here to test with your own documents. |
| `.env` / `.env.example` | **The Control Panel.** Stores settings like your free OpenRouter API key, which AI model to use, chunk sizes, and folder paths. `.env` is your private copy (never uploaded to Git); `.env.example` is the safe template everyone shares. | When pasting your API key or switching between OpenRouter, Ollama, and Gemini. |
| [`pyproject.toml`](../pyproject.toml) | **The Shopping List.** Lists the Python libraries this project depends on (`google-adk`, `mcp`, `chromadb`, `onnxruntime`, `litellm`, `pypdf`, etc.) so `uv sync` installs the exact same setup anywhere. | Only when adding or removing a Python package. |
| [`tests/test_rag_store.py`](../tests/test_rag_store.py) | **Filing Cabinet Checkup.** Automated checks proving chunking, indexing, duplicate prevention, search accuracy, deleting, and AI-provider switching all work — completely offline. | Run with `uv run pytest -v` after making changes. |
| [`tests/test_mcp_server.py`](../tests/test_mcp_server.py) | **Librarian Checkup (`stdio`).** Starts the real MCP server in a mini test session and verifies every tool and status card responds properly. | Run with `uv run pytest -v` after changing `server.py`. |
| [`tests/test_http_mcp.py`](../tests/test_http_mcp.py) | **Security & HTTP Checkup.** Verifies the `/health` endpoint, confirms `/mcp` rejects missing/wrong tokens (`401`), blocks file ingestion outside `sample_docs/`, and checks the remote ADK agent config. | Run with `uv run pytest -v` after changing HTTP/auth settings. |
| `data/` *(auto-created)* | **Local Storage (Ignored by Git).** Holds `data/chroma_db/` (your saved index cards) and `data/model_cache/` (the small local embedding model downloaded once). Safe to skip when pushing to GitHub. | You don't edit files inside here by hand — `ingest.py` and the agent manage it. |

---

## Plain-English Glossary

- **RAG (Retrieval-Augmented Generation):** Letting an AI *look up your actual files first* and read the matching snippets before answering, instead of guessing from memory.
- **MCP (Model Context Protocol):** A universal "USB-C plug" for AI tools — once you build an MCP server, Google ADK, Claude Desktop, Cursor, and other apps can all plug in and use the exact same tools.
- **Google ADK (Agent Development Kit):** Google's free, open-source toolkit for building AI assistants, managing chat memory, calling tools, and running a built-in web chat UI (`adk web`).
- **Chunking:** Cutting long documents into short, overlapping passages so the search engine can pinpoint the exact paragraph that answers a question.
- **Embeddings:** Converting a paragraph of text into a list of numbers that capture its *meaning* — so searching for *"vacation days"* still finds a paragraph that says *"Paid Time Off (PTO)"*.
- **Vector Database (ChromaDB):** A specialized local filing cabinet built to store those meaning-numbers and quickly find the closest matches to your question.
- **ONNX:** A fast, lightweight engine that runs the tiny `all-MiniLM-L6-v2` meaning-encoder directly on your laptop's CPU — free, private, and offline after the first download.
- **OpenRouter:** A gateway that gives you one API key to reach many AI models, including a `$0` free tier (`openrouter/free` automatically picks an available free model that can use tools).
- **`stdio`:** A private pipe where the assistant launches the MCP server as a quiet helper process and chats with it over standard input/output (no ports or internet needed).
- **`streamable-http`:** An optional web-address mode (for example `http://127.0.0.1:8001/mcp` or `http://<LAN-IP>:8001/mcp`) so *other* apps or devices can connect to your MCP server over HTTP.
- **Bearer Token (`MCP_AUTH_TOKEN`):** A free, random secret password you generate yourself (with `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) and save in `.env`. In external HTTP mode, clients send it as `Authorization: Bearer <token>` so only authorized callers can use `/mcp`. See [external_client/README.md](../external_client/README.md) for the full walkthrough.

---

## Why This Project Costs \$0

| Piece | Where It Runs | Cost |
| --- | --- | --- |
| Google ADK (`adk web` / agent logic) | Your laptop | **\$0** (open source) |
| MCP Server (`rag_mcp_server`) | Your laptop | **\$0** (open source) |
| Embeddings (`all-MiniLM-L6-v2` via ONNX) | Your laptop | **\$0** (runs locally, offline) |
| Vector Database (ChromaDB) | Your laptop (`data/chroma_db/`) | **\$0** (stored on disk) |
| AI Brain (`openrouter/free`) | OpenRouter free tier *(or local Ollama)* | **\$0** (rate-limited free tier) |

---

## Where to Read Next

- Want to understand how every piece talks to every other piece? Read [INTERFACES_EXPLAINED.md](INTERFACES_EXPLAINED.md).
- Want the deep technical details, exact JSON schemas, and sequence diagrams? Read [ARCHITECTURE.md](../ARCHITECTURE.md).
