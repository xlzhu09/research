"""Verifiable reward functions for Qwen3.5 XML and Qwen3/Hermes JSON tool calling."""

from __future__ import annotations

import json
import re
from typing import Any

# Qwen3.5 XML format: <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
XML_TOOL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)

# Qwen3 / Hermes JSON format: <tool_call>{"name": ..., "arguments": {...}}</tool_call>
JSON_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _coerce_value(raw: str) -> Any:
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
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _normalize_value(v: Any) -> Any:
    """Normalize minor type/whitespace differences (e.g. '10' vs 10, float 10.0 vs 10)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        return _coerce_value(v)
    if isinstance(v, dict):
        return {str(k): _normalize_value(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_normalize_value(x) for x in v]
    return v


def extract_tool_calls(text: str) -> tuple[bool, list[dict[str, Any]]]:
    """Parse tool calls from model completion.

    Returns (is_valid_format, calls).
    - If text has no <tool_call> tag at all: (True, []) -> valid abstention.
    - If text has <tool_call> tags that fail to parse cleanly: (False, []).
    """
    if "<tool_call>" not in text:
        return True, []

    calls: list[dict[str, Any]] = []

    # 1. Try Qwen3.5 XML format
    xml_matches = list(XML_TOOL_RE.finditer(text))
    if xml_matches:
        for m in xml_matches:
            fn_name = m.group(1).strip()
            body = m.group(2)
            args: dict[str, Any] = {}
            for pm in XML_PARAM_RE.finditer(body):
                args[pm.group(1).strip()] = _coerce_value(pm.group(2))
            calls.append({"name": fn_name, "arguments": args})
        # Check no dangling unclosed <tool_call>
        valid = len(xml_matches) == text.count("<tool_call>") == text.count("</tool_call>")
        return valid, calls

    # 2. Try JSON format inside <tool_call>
    json_matches = list(JSON_TOOL_RE.finditer(text))
    if json_matches:
        for m in json_matches:
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                return False, []
            if not isinstance(obj, dict) or "name" not in obj:
                return False, []
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return False, []
            if not isinstance(args, dict):
                return False, []
            calls.append({"name": str(obj["name"]), "arguments": args})
        valid = len(json_matches) == text.count("<tool_call>") == text.count("</tool_call>")
        return valid, calls

    return False, []


def _completion_to_text(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return str(comp[0].get("content", ""))
    return str(comp)


def score_prediction(completion_text: str, answers_json: str) -> dict[str, Any]:
    """Compute fine-grained verifiable metrics for a single completion vs ground truth."""
    valid_fmt, pred = extract_tool_calls(completion_text)
    gold = json.loads(answers_json)

    # Case A: Ground truth expects abstention (no tool call)
    if not gold:
        abstained = valid_fmt and len(pred) == 0
        return {
            "format_ok": valid_fmt,
            "tool_match": abstained,
            "exact_match": abstained,
            "arg_f1": 1.0 if abstained else 0.0,
        }

    if not valid_fmt or not pred:
        return {"format_ok": False, "tool_match": False, "exact_match": False, "arg_f1": 0.0}

    pred_names = sorted(c["name"] for c in pred)
    gold_names = sorted(c["name"] for c in gold)
    tool_match = pred_names == gold_names

    norm_pred = sorted(
        json.dumps({"name": c["name"], "arguments": _normalize_value(c["arguments"])}, sort_keys=True)
        for c in pred
    )
    norm_gold = sorted(
        json.dumps({"name": c["name"], "arguments": _normalize_value(c["arguments"])}, sort_keys=True)
        for c in gold
    )
    exact_match = norm_pred == norm_gold

    # Partial argument credit (key-value overlap across calls) for smoother GRPO gradients
    pred_kv = {
        (c["name"], k, json.dumps(_normalize_value(v), sort_keys=True))
        for c in pred
        for k, v in c["arguments"].items()
    }
    gold_kv = {
        (c["name"], k, json.dumps(_normalize_value(v), sort_keys=True))
        for c in gold
        for k, v in c["arguments"].items()
    }
    if not gold_kv and tool_match:
        arg_f1 = 1.0
    elif not pred_kv or not gold_kv:
        arg_f1 = 0.0
    else:
        inter = len(pred_kv & gold_kv)
        arg_f1 = (2.0 * inter) / (len(pred_kv) + len(gold_kv))

    return {
        "format_ok": True,
        "tool_match": tool_match,
        "exact_match": exact_match,
        "arg_f1": arg_f1,
    }


def format_reward(completions: list[Any], answers: list[str], **kwargs: Any) -> list[float]:
    """+0.2 for valid parseable tool-call syntax (or clean abstention when gold == [])."""
    out: list[float] = []
    for comp, ans in zip(completions, answers):
        s = score_prediction(_completion_to_text(comp), ans)
        out.append(0.2 if s["format_ok"] else 0.0)
    return out


def accuracy_reward(completions: list[Any], answers: list[str], **kwargs: Any) -> list[float]:
    """Dense verifiable reward up to +0.8: +0.25 tool names, +0.25 arg F1, +0.30 exact match."""
    out: list[float] = []
    for comp, ans in zip(completions, answers):
        s = score_prediction(_completion_to_text(comp), ans)
        r = (0.25 if s["tool_match"] else 0.0) + (0.25 * s["arg_f1"]) + (0.30 if s["exact_match"] else 0.0)
        out.append(round(r, 4))
    return out
