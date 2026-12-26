# Local Agent

A lightweight, portable agentic AI app (FastAPI + React/Vite) designed to pair with **vLLM** (or any OpenAI-compatible engine such as SGLang, Ollama, LM Studio, or cloud APIs).

## Features

- **Model-Agnostic Backend**: Connects to any OpenAI-compatible `/v1/chat/completions` endpoint (defaults to local vLLM on `http://127.0.0.1:8001/v1` serving `AxionML/Qwen3.5-4B-NVFP4`).
- **Agent Tools**:
  - **Workspace files**: `list_files`, `read_file`, `write_file`, `edit_file`, `search_files` (jailed to workspace root).
  - **Shell execution**: `run_shell` (PowerShell on Windows, bash on Linux/macOS) with **human-in-the-loop approval**.
  - **Web research**: `web_search` (DuckDuckGo via `ddgs`, free / no API key) and `fetch_url`.
- **Live GPU Telemetry**: Auto-updating NVIDIA GPU utilization, VRAM, temperature, and power draw via `/api/gpu`.
- **Structured Logging**: Writes JSONL + text logs to `local-agent/logs/` and exposes `GET /api/logs`.

## Quick Start

1. **Start vLLM in WSL2** (port `8001`):
   ```powershell
   .\local-agent\start-vllm.ps1
   ```
2. **Start Local Agent** (port `8000`, serves both API and built React UI):
   ```powershell
   cd local-agent/backend
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. Open **http://127.0.0.1:8000** in your browser.

### Frontend Dev Mode (optional hot-reload)
```powershell
cd local-agent/frontend
npm.cmd run dev
```
