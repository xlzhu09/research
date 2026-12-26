# Local Agent

A portable local agentic AI app (similar to Claude Code / Codex / Antigravity, plus general day-to-day research) powered by a **FastAPI** backend and **React + Vite** web UI.

## Features

- **Pluggable Model Backends**:
  - **Local Hugging Face Transformers** (`Qwen/Qwen3.5-4B` default, switchable model ID + `nf4` / `fp4` / `BF16` + thinking toggle + one-click VRAM unload).
  - **OpenAI-Compatible API** (works with Ollama, vLLM, SGLang, LM Studio, OpenAI, etc.).
- **Agent Tools**:
  - **Workspace files**: `list_files`, `read_file`, `write_file`, `edit_file`, `search_files` (jailed to the selected workspace root).
  - **Shell execution**: `run_shell` (PowerShell on Windows, bash on Linux/macOS) with **human-in-the-loop approval**.
  - **Web research**: `web_search` (DuckDuckGo, no API key required) and `fetch_url`.
- **Single-Server Portable Mode**: Once `frontend` is built (`npm run build`), FastAPI serves both the API and the React UI on `http://127.0.0.1:8000` (or `0.0.0.0:8000` for LAN / remote access).

## Quick Start

### Option 1: Single-command mode (recommended after `npm run build`)
```powershell
cd local-agent/backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000** in your browser.

### Option 2: Dev mode (hot-reload UI + API)
Terminal 1 (Backend):
```powershell
cd local-agent/backend
uv run uvicorn app.main:app --reload --port 8000
```
Terminal 2 (Frontend):
```powershell
cd local-agent/frontend
npm run dev
```
Then open **http://localhost:5173**.
