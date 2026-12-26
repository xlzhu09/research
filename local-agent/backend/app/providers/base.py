"""Abstract base class and shared types for pluggable LLM providers."""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.config import ModelConfig


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class StreamChunk:
    """Single streamed event from a provider turn."""

    text_delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False
    usage: dict[str, Any] = field(default_factory=dict)


# 1. Qwen3.5 XML format: <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)

# 2. Qwen3 / Hermes JSON format: <tool_call>{"name": ..., "arguments": {...}}</tool_call>
JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# 3. Fenced JSON fallback
FENCED_TOOL_RE = re.compile(r"```(?:json|tool_call)\s*(\{.*?\})\s*```", re.DOTALL)

# Thinking block cleanup
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _coerce_param_value(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if val in ("true", "false", "null"):
        return json.loads(val)
    if (val.startswith("{") and val.endswith("}")) or (val.startswith("[") and val.endswith("]")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    # Try int / float
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def strip_thinking_and_tool_xml(text: str) -> str:
    """Remove <think>...</think> (or unmatched leading ...</think>) and <tool_call>...</tool_call>."""
    cleaned = THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = XML_TOOL_CALL_RE.sub("", cleaned)
    cleaned = JSON_TOOL_CALL_RE.sub("", cleaned)
    return cleaned.strip()


def parse_tool_calls_from_text(text: str) -> tuple[str, list[ToolCall]]:
    """Extract tool calls from Qwen3.5 XML, Qwen3/Hermes JSON, or fenced JSON blocks."""
    calls: list[ToolCall] = []

    # 1. Qwen3.5 XML format
    for match in XML_TOOL_CALL_RE.finditer(text):
        fn_name = match.group(1).strip()
        body = match.group(2)
        args: dict[str, Any] = {}
        for pmatch in XML_PARAM_RE.finditer(body):
            pname = pmatch.group(1).strip()
            pval = _coerce_param_value(pmatch.group(2))
            args[pname] = pval
        calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=fn_name, arguments=args))
    if calls:
        return strip_thinking_and_tool_xml(text), calls

    def _try_parse_json(raw_json: str) -> ToolCall | None:
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict) or "name" not in obj:
            return None
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        return ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=str(obj["name"]), arguments=args)

    # 2. JSON inside <tool_call>
    for match in JSON_TOOL_CALL_RE.finditer(text):
        tc = _try_parse_json(match.group(1))
        if tc:
            calls.append(tc)
    if calls:
        return strip_thinking_and_tool_xml(text), calls

    # 3. Fenced JSON fallback
    for match in FENCED_TOOL_RE.finditer(text):
        tc = _try_parse_json(match.group(1))
        if tc and "arguments" in match.group(1):
            calls.append(tc)
    if calls:
        cleaned = FENCED_TOOL_RE.sub("", text)
        return strip_thinking_and_tool_xml(cleaned), calls

    return strip_thinking_and_tool_xml(text), []


class BaseLLMProvider(ABC):
    """Interface implemented by both local HF Transformers and OpenAI-compatible backends."""

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        config: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        """Yield incremental text deltas and final tool_calls."""
        raise NotImplementedError

    def status(self) -> dict[str, Any]:
        return {}

    def unload(self) -> None:
        """Free GPU memory if applicable."""
        return None
