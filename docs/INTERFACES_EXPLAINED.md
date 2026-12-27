# Interfaces Explained Simply

This guide explains every **connection point** (interface) in this project in plain English, plus two real step-by-step examples so you can follow a message from start to finish.

---

## What Is an "Interface"?

Think of an interface like a **wall outlet or a universal plug**: it's a clear agreement between two parts so they can work together smoothly — and so you can swap one part out later (like changing the AI brain) without rewriting everything else.

---

## Simple Visual Map

```mermaid
flowchart LR
    You["You (Browser Chat)"] -->|"1. Chat UI"| ADK["Your Assistant (Google ADK)"]
    ADK -->|"2. AI Brain Plug"| Brain["OpenRouter Free Tier (or Ollama / Gemini)"]
    ADK -->|"3. Walkie-Talkie Plug (MCP)"| Server["The Librarian (MCP Server)"]
    Server -->|"4. Menu of 6 Tools + Status"| Store["Filing Cabinet Manager (LocalRAGStore)"]
    Store -->|"5. Local Search Engine"| DB["ChromaDB + Local ONNX"]
    Files["Your PDFs & Notes"] -->|"6. Index-Card Maker"| Store
```

---

## Every Interface Explained in Plain English

### 1. You ↔ Chat Web Page (`adk web`)
- **What it is:** The friendly chat window you open in Chrome (`http://127.0.0.1:8085`) — or in your terminal (`uv run adk run rag_agent`).
- **What goes in:** Your plain-English questions or commands (like *"What is Quantization?"* or *"List my documents"*).
- **What comes out:** Grounded answers, plus expandable views showing which tool calls the assistant made behind the scenes.
- **Why it's nice:** Google ADK gives you this entire UI and conversation history for free without building a frontend.

### 2. Your Assistant ↔ AI Brain (Google ADK → OpenRouter / Ollama / Gemini)
- **What it is:** A single switchable plug in `.env` powered by **LiteLLM**.
- **How you swap brains with zero code changes:**
  - `LLM_PROVIDER=openrouter` *(default)* → uses OpenRouter's free router (`openrouter/free`), which automatically picks an available free model that knows how to use tools.
  - `LLM_PROVIDER=ollama` → talks to a local model on your laptop (100% offline, e.g. `qwen2.5:7b`).
  - `LLM_PROVIDER=gemini` → uses Google AI Studio's free tier (`gemini-2.5-flash`).
- **What goes across:** Your question, the assistant's rules (*"search first and cite sources"*), and the list of tools the librarian offers. The AI brain replies either with *"please run this tool"* or with the final answer.

### 3. Your Assistant ↔ The Librarian (MCP `stdio` & External HTTP)
- **What it is:** The **walkie-talkie** between Google ADK (or any other app) and the RAG server using **MCP** (Model Context Protocol).
- **Two ways to connect:**
  - **Default (`stdio` — local only):** When you start `adk web`, the assistant *automatically* launches `rag_mcp_server.server` silently in the background and talks to it through a private internal pipe. No ports, no tokens, nothing reachable outside your Mac.
  - **External HTTP (`streamable-http` — LAN or internet):** Run the MCP server standalone (`--transport streamable-http --host 0.0.0.0 --port 8001`) so other apps, other laptops, or a separate agent (`remote_adk_agent`) can connect to `http://<host>:8001/mcp`.
- **How security works in External HTTP mode (plain English):**
  - **Password lock (`MCP_AUTH_TOKEN`):** Think of this like a **house key you invent yourself** — no signup or paid account needed. Generate one anytime with:
    ```bash
    python3 -c "import secrets; print(secrets.token_urlsafe(32))"
    ```
    Paste it into `.env` as `MCP_AUTH_TOKEN=...`. Every client must send that exact key (`Authorization: Bearer <token>`).
  - **Folder fence (`RAG_ALLOWED_INGEST_DIR`):** Defaults to `./sample_docs` so external clients cannot tell the server to read private files elsewhere on your computer.
  - **Health check vs. `/mcp` in Chrome:**
    - Opening **`/health`** (`http://127.0.0.1:8001/health`) works in Chrome and returns `{"status": "ok", "auth_enabled": true}`.
    - Opening **`/mcp`** in Chrome shows **`401 Unauthorized`** — that's **normal** and proves the lock works, because Chrome doesn't send your Bearer token and `/mcp` is a machine-to-machine API address, not a web page.
- **Step-by-step guide:** See [external_client/README.md](../external_client/README.md) for copy-paste commands to test locally, over Wi-Fi, or through an HTTPS tunnel.

### 4. The Librarian's Menu (6 MCP Tools + 3 Read-Only Resources)
Once connected over MCP, the librarian hands the AI a clear menu of actions and read-only resources (enabled in both ADK agents via `use_mcp_resources=True`, and declared in [`mcp.json`](../mcp.json) for other apps):

| Menu Item | What It Does (Plain English) |
| --- | --- |
| `search_knowledge_base` | Searches your saved index cards for the best matches to a question (optionally limited to one file). |
| `ingest_text` | Adds a pasted note or paragraph directly into your filing cabinet. |
| `ingest_file` | Reads one file (like a PDF or Markdown file) and adds its cards. |
| `ingest_directory` | Scans a whole folder and adds every supported file inside it. |
| `list_documents` | Lists every document currently indexed and how many cards it has. |
| `delete_document` | Removes a document and all of its index cards. |
| `rag://stats` *(resource)* | Reports totals (how many documents, how many chunks, where the database lives, and which embedding model is used). |
| `rag://documents` *(resource)* | Read-only catalog of every indexed document. |
| `rag://documents/{doc_id}` *(resource template)* | Read-only full text and ordered chunks of any single document by its ID. |

**Screenshot — MCP Server Resources List (`external_client/client.py resources`):**

![MCP Server Resources List](images/mcp_resources_list.png)

**Screenshot — Loading MCP Resources in Google ADK Web UI:**

![MCP Resources in Google ADK Web UI](images/mcp_resources_adk_ui.png)

### 5. The Librarian ↔ The Filing Cabinet (`LocalRAGStore` → ChromaDB + ONNX)
- **What it is:** The internal Python connection that actually saves and searches your documents on your Mac.
- **How it works without paid APIs:**
  1. **ONNX (`all-MiniLM-L6-v2`)** runs locally on your laptop to turn text into meaning-numbers.
  2. **ChromaDB** stores those numbers on disk in `data/chroma_db/` and ranks the closest matches for any question.
- **Built-in safety:**
  - Every document gets a stable ID, so updating a file cleanly replaces its old cards (no duplicates or leftover text).
  - If the database is empty (or no filter matches), it calmly returns "0 results" instead of crashing.
  - Because `scripts/ingest.py` uses this exact same Python interface, both the CLI loader and the AI assistant share one single source of truth.

### 6. Your Files ↔ Index Cards (`chunker.py` + `scripts/ingest.py`)
- **What it is:** The doorway that turns raw files on your computer into neat index cards.
- **Supported file types:** `.pdf`, `.md`, `.markdown`, `.txt`, `.py`, `.json`, `.csv`.
- **Smart slicing:**
  - PDFs get page tags (`[Page 1]`, `[Page 2]`, …) so you know where information came from.
  - Markdown headings stay glued to their paragraphs so you never get a meaningless title-only card.
  - Neighboring cards overlap slightly (150 characters by default) so sentences near a split don't lose context.

---

## Follow Two Real Examples Step-by-Step

### Example A: Asking *"What is Quantization?"*
1. **You type** *"What is Quantization?"* in the ADK web chat (`http://127.0.0.1:8085`).
2. **Your assistant (Google ADK)** sends your question plus the librarian's menu to **OpenRouter's free AI brain**.
3. **OpenRouter** decides it needs to check your documents first, so it asks the assistant to call **`search_knowledge_base(query="What is Quantization?")`**.
4. **The assistant** passes that request over the **MCP pipe** to the **librarian (`rag_mcp_server`)**.
5. **The librarian** uses **local ONNX** to turn your question into meaning-numbers, checks **ChromaDB**, and sends back the top matching passages from `llm_landscape_linkedin_article.pdf` (Section 5: *Quantization, QAT, and Distillation*).
6. **OpenRouter** reads those passages and writes a grounded answer citing the PDF — and the chat UI displays it to you.

### Example B: Adding a Brand-New PDF
Dropping a PDF into `sample_docs/` puts a book on the shelf, **but the librarian doesn't create index cards automatically until you ask**. You have two easy ways:
- **Ask in chat:** *"Ingest `sample_docs/my_file.pdf`"* (goes through the MCP `ingest_file` tool).
- **Run in terminal:** `uv run python scripts/ingest.py sample_docs/my_file.pdf` (uses `LocalRAGStore` directly).

Both paths run through the exact same `chunker.py` → `store.py` → local ONNX → ChromaDB pipeline.

---

## Want to Go Deeper?

- For a file-by-file tour and glossary, read [CODE_GUIDE_FOR_BEGINNERS.md](CODE_GUIDE_FOR_BEGINNERS.md).
- For the engineer's reference (exact signatures, JSON payloads, `.env` wiring, and sequence diagrams), read [ARCHITECTURE.md](../ARCHITECTURE.md).
