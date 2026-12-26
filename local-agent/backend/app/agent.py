"""Agent loop with clean live status updates, hidden thinking/XML filtering, and structured logs."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from app.config import ModelConfig
from app.logging_utils import log_event
from app.providers.base import BaseLLMProvider, ToolCall, strip_thinking_and_tool_xml
from app.providers.hf_local import HFLocalProvider
from app.tools.registry import APPROVAL_REQUIRED_TOOLS, execute_tool, get_enabled_schemas

SYSTEM_PROMPT = """You are a capable local AI assistant running on the user's machine, helping with both software engineering (code, files, shell commands) and general day-to-day tasks (research, writing, analysis).

Guidelines:
- Use the provided tools when you need to inspect files, edit code, run commands, or look up information on the web.
- Be concise, accurate, and practical.
- When calling a tool, emit the tool call directly without verbose narration.
- If a tool call is rejected by the user, acknowledge it and propose an alternative instead of retrying the same action.
"""


class ApprovalManager:
    """Coordinates human-in-the-loop approvals between the SSE stream and /api/approve."""

    def __init__(self) -> None:
        self._pending: dict[str, asyncio.Future[bool]] = {}

    def create(self) -> tuple[str, asyncio.Future[bool]]:
        approval_id = uuid.uuid4().hex[:12]
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending[approval_id] = fut
        return approval_id, fut

    def resolve(self, approval_id: str, approved: bool) -> bool:
        fut = self._pending.pop(approval_id, None)
        if fut is None or fut.done():
            return False
        fut.set_result(approved)
        return True

    def cancel(self, approval_id: str) -> None:
        fut = self._pending.pop(approval_id, None)
        if fut and not fut.done():
            fut.cancel()


class VisibleStreamFilter:
    """Suppresses <think>...</think> and <tool_call>...</tool_call> during live streaming."""

    def __init__(self, expect_thinking: bool) -> None:
        self._buf = ""
        self._in_think = expect_thinking
        self._in_tool = False
        self._emitted_any = False

    def feed(self, chunk: str) -> tuple[str, str | None]:
        """Returns (visible_text_delta, optional_status_update)."""
        self._buf += chunk
        visible_parts: list[str] = []
        status: str | None = None

        while self._buf:
            if self._in_think:
                end_idx = self._buf.find("</think>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("</think>") :].lstrip("\r\n")
                    self._in_think = False
                    continue
                # Keep tail in case </think> spans chunks
                if len(self._buf) > 16:
                    self._buf = self._buf[-16:]
                break

            if self._in_tool:
                end_idx = self._buf.find("</tool_call>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("</tool_call>") :]
                    self._in_tool = False
                    continue
                if len(self._buf) > 16:
                    self._buf = self._buf[-16:]
                break

            # Not inside think or tool: look for <think> or <tool_call>
            think_idx = self._buf.find("<think>")
            tool_idx = self._buf.find("<tool_call>")
            # Also handle unmatched </think> if model emitted thinking without opening tag
            close_think_idx = self._buf.find("</think>") if not self._emitted_any else -1

            if close_think_idx != -1 and (think_idx == -1 or close_think_idx < think_idx):
                self._buf = self._buf[close_think_idx + len("</think>") :].lstrip("\r\n")
                continue

            candidates = [i for i in (think_idx, tool_idx) if i != -1]
            if candidates:
                first = min(candidates)
                if first > 0:
                    visible_parts.append(self._buf[:first])
                    self._emitted_any = True
                if first == think_idx:
                    self._buf = self._buf[first + len("<think>") :]
                    self._in_think = True
                    status = "Thinking…"
                else:
                    self._buf = self._buf[first + len("<tool_call>") :]
                    self._in_tool = True
                    status = "Preparing tool call…"
                continue

            # Hold back a small tail if buffer ends with a partial '<' tag prefix
            last_lt = self._buf.rfind("<")
            if last_lt != -1 and len(self._buf) - last_lt < len("<tool_call>"):
                safe = self._buf[:last_lt]
                if safe:
                    visible_parts.append(safe)
                    self._emitted_any = True
                self._buf = self._buf[last_lt:]
                break

            visible_parts.append(self._buf)
            self._emitted_any = True
            self._buf = ""

        return "".join(visible_parts), status


def _format_tool_status(name: str, args: dict[str, Any]) -> str:
    if name == "web_search":
        return f"Searching web: \"{args.get('query', '')}\"…"
    if name == "fetch_url":
        return f"Reading {args.get('url', 'page')}…"
    if name == "read_file":
        return f"Reading {args.get('path', 'file')}…"
    if name == "list_files":
        return f"Listing files in {args.get('path', '.')}…"
    if name == "search_files":
        return f"Searching workspace for \"{args.get('query', '')}\"…"
    if name == "write_file":
        return f"Writing {args.get('path', 'file')}…"
    if name == "edit_file":
        return f"Editing {args.get('path', 'file')}…"
    if name == "run_shell":
        return f"Running command: {str(args.get('command', ''))[:60]}…"
    return f"Running {name}…"


async def run_agent_stream(
    provider: BaseLLMProvider,
    history: list[dict[str, Any]],
    config: ModelConfig,
    workspace: str,
    enabled_tool_groups: list[str],
    require_approval: bool,
    approvals: ApprovalManager,
    max_steps: int = 8,
) -> AsyncIterator[dict[str, Any]]:
    """Run multi-step tool-calling loop, yielding clean status + answer SSE events."""
    request_id = uuid.uuid4().hex[:8]
    t_req = time.perf_counter()
    tools = get_enabled_schemas(enabled_tool_groups)
    last_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user"), "")

    log_event(
        "chat_start",
        request_id,
        provider=config.provider,
        model=config.hf_model_id if config.provider == "hf_local" else config.api_model,
        quant=config.hf_quant if config.provider == "hf_local" else "api",
        workspace=workspace,
        tools=enabled_tool_groups,
        prompt=str(last_user)[:300],
    )

    if isinstance(provider, HFLocalProvider) and not provider.is_loaded_for(
        config.hf_model_id, config.hf_quant
    ):
        yield {
            "type": "status",
            "message": f"Loading {config.hf_model_id} ({config.hf_quant}) onto GPU…",
        }

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\nCurrent workspace: {workspace}"},
        *history,
    ]

    for step in range(1, max_steps + 1):
        yield {"type": "step_start", "step": step}
        step_status = (
            f"Thinking ({config.thinking_effort})…"
            if config.enable_thinking
            else ("Working…" if step == 1 else "Analyzing results…")
        )
        yield {"type": "status", "message": step_status}

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage: dict[str, Any] = {}
        stream_filter = VisibleStreamFilter(expect_thinking=config.enable_thinking)
        emitted_answer_tokens = False

        async for chunk in provider.stream_chat(messages, tools, config):
            if chunk.text_delta:
                text_parts.append(chunk.text_delta)
                visible_delta, status_msg = stream_filter.feed(chunk.text_delta)
                if status_msg:
                    yield {"type": "status", "message": status_msg}
                if visible_delta:
                    if not emitted_answer_tokens:
                        emitted_answer_tokens = True
                        yield {"type": "status", "message": "Writing response…"}
                    yield {"type": "token", "content": visible_delta}
            if chunk.done:
                tool_calls = chunk.tool_calls
                usage = chunk.usage

        raw_text = "".join(text_parts)
        cleaned_text = strip_thinking_and_tool_xml(raw_text)

        log_event(
            "llm_step",
            request_id,
            step=step,
            elapsed_s=usage.get("elapsed_s"),
            tool_calls=[{"name": tc.name, "args": tc.arguments} for tc in tool_calls],
            raw_preview=raw_text[:400],
        )

        if not tool_calls:
            total_s = round(time.perf_counter() - t_req, 2)
            yield {"type": "status", "message": ""}
            yield {"type": "done", "content": cleaned_text, "usage": {"elapsed_s": total_s}}
            log_event("chat_done", request_id, steps=step, elapsed_s=total_s)
            return

        # Clear any intermediate pre-tool narration so only clean tool cards + final answer appear
        yield {"type": "step_text", "content": ""}

        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            yield {"type": "status", "message": _format_tool_status(tc.name, tc.arguments)}
            yield {
                "type": "tool_call",
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
            }

            approved = True
            if require_approval and tc.name in APPROVAL_REQUIRED_TOOLS:
                approval_id, fut = approvals.create()
                log_event("approval_requested", request_id, tool=tc.name, args=tc.arguments)
                yield {"type": "status", "message": f"Waiting for approval: {tc.name}…"}
                yield {
                    "type": "approval_required",
                    "approval_id": approval_id,
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
                try:
                    approved = await asyncio.wait_for(fut, timeout=300.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    approvals.cancel(approval_id)
                    approved = False
                log_event("approval_resolved", request_id, tool=tc.name, approved=approved)

            t_tool = time.perf_counter()
            if not approved:
                result = "User rejected this tool execution."
            else:
                result = await execute_tool(tc.name, tc.arguments, workspace)
            tool_s = round(time.perf_counter() - t_tool, 2)

            log_event(
                "tool_result",
                request_id,
                tool=tc.name,
                approved=approved,
                elapsed_s=tool_s,
                output_preview=result[:400],
            )

            yield {
                "type": "tool_result",
                "id": tc.id,
                "name": tc.name,
                "approved": approved,
                "elapsed_s": tool_s,
                "output": result,
            }

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": result,
                }
            )

    total_s = round(time.perf_counter() - t_req, 2)
    log_event("chat_done", request_id, steps=max_steps, elapsed_s=total_s, note="max_steps_reached")
    yield {"type": "status", "message": ""}
    yield {"type": "done", "content": "Reached maximum tool steps.", "usage": {"elapsed_s": total_s}}
