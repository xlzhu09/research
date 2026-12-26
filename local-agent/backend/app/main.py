"""FastAPI server for local-agent (SSE chat streaming, tool approvals, live GPU telemetry)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import ApprovalManager, run_agent_stream
from app.config import DEFAULT_WORKSPACE, ModelConfig
from app.gpu_stats import get_gpu_stats
from app.logging_utils import JSONL_LOG_PATH, TEXT_LOG_PATH, log_event, read_recent_logs
from app.providers.openai_compat import OpenAICompatProvider

app = FastAPI(title="Local Agent", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

provider = OpenAICompatProvider()
approvals = ApprovalManager()


class ChatRequest(BaseModel):
    messages: list[dict[str, Any]]
    config: ModelConfig = Field(default_factory=ModelConfig)
    workspace: str = DEFAULT_WORKSPACE
    enabled_tools: list[str] = Field(default_factory=lambda: ["files", "shell", "web"])
    require_approval: bool = True


class ApprovalRequest(BaseModel):
    approval_id: str
    approved: bool


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "default_workspace": DEFAULT_WORKSPACE,
        "log_files": {
            "text": str(TEXT_LOG_PATH),
            "jsonl": str(JSONL_LOG_PATH),
        },
    }


@app.get("/api/gpu")
async def gpu_metrics() -> dict[str, Any]:
    return {"gpu": await get_gpu_stats()}


@app.get("/api/logs")
async def get_logs(limit: int = 100) -> dict[str, Any]:
    return {"events": read_recent_logs(limit=max(1, min(limit, 500)))}


@app.post("/api/approve")
async def approve_tool(req: ApprovalRequest) -> dict[str, Any]:
    ok = approvals.resolve(req.approval_id, req.approved)
    if not ok:
        raise HTTPException(status_code=404, detail="Approval request not found or already resolved")
    return {"ok": True}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    async def event_generator():
        try:
            async for event in run_agent_stream(
                provider=provider,
                history=req.messages,
                config=req.config,
                workspace=req.workspace,
                enabled_tool_groups=req.enabled_tools,
                require_approval=req.require_approval,
                approvals=approvals,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            log_event("chat_error", "stream", error=str(exc))
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# Serve built React frontend if present (single-command deployment)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
