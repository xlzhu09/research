"""OpenAI-compatible API provider (works with vLLM, SGLang, Ollama, LM Studio, OpenAI, etc.)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator

import httpx

from app.config import ModelConfig
from app.providers.base import BaseLLMProvider, StreamChunk, ToolCall, parse_tool_calls_from_text


class OpenAICompatProvider(BaseLLMProvider):
    """Streams chat completions from any OpenAI-compatible /v1/chat/completions endpoint."""

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        config: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        base_url = config.api_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        payload: dict[str, Any] = {
            "model": config.api_model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_new_tokens,
            "stream": True,
        }
        if config.enable_thinking:
            payload["reasoning_effort"] = config.thinking_effort
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        full_text_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"API error {resp.status_code} from {url}: {body[:500]}")

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    content = delta.get("content")
                    if content:
                        full_text_parts.append(content)
                        yield StreamChunk(text_delta=content)

                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tc_acc.setdefault(
                            idx,
                            {"id": tc_delta.get("id") or f"call_{uuid.uuid4().hex[:8]}", "name": "", "arguments": ""},
                        )
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]

        tool_calls: list[ToolCall] = []
        for idx in sorted(tc_acc):
            entry = tc_acc[idx]
            try:
                args = json.loads(entry["arguments"]) if entry["arguments"] else {}
            except json.JSONDecodeError:
                args = {"raw": entry["arguments"]}
            tool_calls.append(
                ToolCall(id=entry["id"], name=entry["name"], arguments=args if isinstance(args, dict) else {})
            )

        if not tool_calls:
            # Fallback if server emitted <tool_call> tags in content
            _, tool_calls = parse_tool_calls_from_text("".join(full_text_parts))

        elapsed = time.perf_counter() - t0
        yield StreamChunk(done=True, tool_calls=tool_calls, usage={"elapsed_s": round(elapsed, 2)})
