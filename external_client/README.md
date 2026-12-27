# External MCP Client — Beginner's Step-by-Step Guide

This folder lets **other apps, other terminals, or other devices** connect to your RAG MCP server over HTTP — safely protected by a secret key (`MCP_AUTH_TOKEN`).

---

## What Is `MCP_AUTH_TOKEN`? (Plain English)

Think of `MCP_AUTH_TOKEN` like a **house key (password) that you make up yourself**:

- **No website signup needed.** You do **not** get it from Google, OpenRouter, or GitHub — you generate a random string right on your own computer in 1 second.
- **It is completely free.**
- **Why it exists:** Once the MCP server is reachable on your Wi-Fi or the internet (`0.0.0.0:8001`), anyone who knows the address could otherwise search or delete your documents. The token makes sure only *you* (or apps you give the key to) can use `/mcp`.
- **Both sides must match:** The server checks `.env` for `MCP_AUTH_TOKEN`, and every client must send that exact same token inside the `Authorization: Bearer <your-token>` header.

---

## Step 1 — Generate Your Own Token

Open your terminal and run **either** command:

```bash
# Option A (Python — works on Mac, Windows, Linux)
python3 -c "import secrets; print(secrets.token_urlsafe(32))"

# Option B (OpenSSL — built into macOS & Linux)
openssl rand -base64 32
```

You'll get a long random string (for example `xK9vP2mQ...`). Copy it and paste it into your private `.env` file in the project root:

```dotenv
# Where clients should connect (use your Mac's LAN IP from another device)
MCP_SERVER_URL=http://127.0.0.1:8001/mcp

# Paste your generated secret here (do NOT share or commit .env to GitHub!)
MCP_AUTH_TOKEN=paste-your-generated-token-here

# Safety fence: external clients can only ingest files inside this folder
RAG_ALLOWED_INGEST_DIR=./sample_docs
```

> **Tip:** Keep `.env` private — `.gitignore` already hides it from GitHub. If you ever think someone saw your token, just generate a new one, paste it into `.env`, and restart the server.

---

## Step 2 — Start the Exposed MCP Server

From the project root:

```bash
uv run python -m rag_mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8001
```

Two safety locks turn on automatically in this mode:
1. **Password lock (`MCP_AUTH_TOKEN`):** The server refuses to start on `0.0.0.0` unless `MCP_AUTH_TOKEN` is set in `.env` (unless you deliberately pass `--allow-unauthenticated`).
2. **Folder fence (`RAG_ALLOWED_INGEST_DIR`):** `ingest_file` and `ingest_directory` only allow files inside `./sample_docs` so outsiders cannot read sensitive files on your computer (like `.env` or `/etc/hosts`).

---

## Step 3 — Check If It's Running

Open the **health check** address in your browser (no token needed):

- On the same computer: **http://127.0.0.1:8001/health**
- On another device on the same Wi-Fi: **http://\<your-mac-ip\>:8001/health**

You should see:

```json
{
  "status": "ok",
  "server": "local-rag-mcp",
  "mcp_endpoint": "/mcp",
  "auth_enabled": true
}
```

### Why does `/mcp` show `401 Unauthorized` in Chrome?

**That is completely normal — it means your security lock is working!**
- `/mcp` is a **machine-to-machine API address**, not a normal web page.
- Regular browsers like Chrome do **not** attach your secret `Authorization: Bearer <token>` header when you type a URL into the address bar, so the server rightly says `401 Unauthorized`.

---

## Step 4 — How to Use It (3 Easy Ways)

### Way 1: Use the Built-in Command-Line Client (`external_client/client.py`)

When running on the **same computer**, the client automatically reads `MCP_SERVER_URL` and `MCP_AUTH_TOKEN` from `.env`:

```bash
# Run a full demo: health check, list tools, stats, list docs, and search "Quantization"
uv run python external_client/client.py demo

# See all 6 available MCP tools
uv run python external_client/client.py tools

# Check totals (documents, chunks, embedding model)
uv run python external_client/client.py stats

# List all MCP resources and resource templates
uv run python external_client/client.py resources

# Read any MCP resource URI (e.g. rag://stats, rag://documents, rag://documents/<doc_id>)
uv run python external_client/client.py read-resource rag://documents

# List every indexed document
uv run python external_client/client.py list

# Search your documents
uv run python external_client/client.py search "What is Quantization?" --top-k 3

# Add a short note directly
uv run python external_client/client.py ingest-text --title "Quick Note" --content "Hello remote RAG"

# Index a file inside sample_docs/
uv run python external_client/client.py ingest-file sample_docs/company_handbook.md

# Remove a document by its doc_id (find IDs with the list command)
uv run python external_client/client.py delete <doc_id>
```

**Example output of `resources`:**

![MCP Server Resources List](../docs/images/mcp_resources_list.png)

### Way 2: Use the Remote Chat Web UI (`remote_adk_agent`)

This starts a **separate** Google ADK chat interface that talks to your MCP server over HTTP (using your token) instead of launching a private background copy:

```bash
uv run adk web external_client --port 8086
```

Open **http://127.0.0.1:8086** and select **`remote_adk_agent`** in the top-left dropdown.

### Example: MCP Resources Loaded in Google ADK Web UI

![MCP Resources in Google ADK Web UI](../docs/images/mcp_resources_adk_ui.png)

### Way 3: Connect from Another Device (Same Wi-Fi or Public Internet)

**A. Same Wi-Fi / Office Network (LAN)**
1. On your Mac, find its local IP address:
   ```bash
   ipconfig getifaddr en0
   ```
   *(Try `en1` if `en0` prints nothing.)*
2. From the other device (or terminal), pass `--url` and `--token` (copy the token value from your Mac's `.env`):
   ```bash
   uv run python external_client/client.py --url http://<MAC-LAN-IP>:8001/mcp --token <YOUR_MCP_AUTH_TOKEN> demo
   ```

**B. Outside Your Wi-Fi (Public Internet with HTTPS)**
1. Start a temporary encrypted tunnel pointing at your local server:
   - **Cloudflare Quick Tunnel:**
     ```bash
     cloudflared tunnel --url http://127.0.0.1:8001
     ```
   - **Or ngrok:**
     ```bash
     ngrok http 8001
     ```
2. Give your client the HTTPS URL printed by the tunnel (add `/mcp` at the end) plus your token:
   - URL: `https://<tunnel-domain>/mcp`
   - Header: `Authorization: Bearer <YOUR_MCP_AUTH_TOKEN>`

*(Wait — if you use a custom domain or tunnel and ever see a Host-header rejection, add the hostname to `MCP_ALLOWED_HOSTS` in `.env` and restart the server.)*

---

## Quick Troubleshooting

| What You See | Why It Happens | Easy Fix |
| --- | --- | --- |
| Chrome shows **`401 Unauthorized`** on `/mcp` | Chrome doesn't send your `Bearer` token (and `/mcp` isn't a web page). | Open `/health` in Chrome to verify status, and use `external_client/client.py` or `remote_adk_agent` to use `/mcp`. |
| `client.py` shows **`401 Unauthorized`** | Token sent by client doesn't match `MCP_AUTH_TOKEN` on the server (or server wasn't restarted after editing `.env`). | Copy the exact `MCP_AUTH_TOKEN` from `.env`, restart the server, and retry. |
| Server refuses to start on `0.0.0.0` | Safety lock prevents accidentally exposing an unprotected server. | Generate a token (Step 1) and add `MCP_AUTH_TOKEN=...` to `.env`. |
| **`PermissionError: outside allowed ingestion directory`** | Someone tried to ingest a file outside `RAG_ALLOWED_INGEST_DIR` (`./sample_docs`). | Put the file inside `sample_docs/` (or explicitly update `RAG_ALLOWED_INGEST_DIR` in `.env`). |
| **`address already in use`** on port `8001` | Another copy of the server (or another app) is already using port `8001`. | Stop the old process or pass a different port with `--port 8002`. |
