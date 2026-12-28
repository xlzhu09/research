"""Dataset loading and chat-template formatting for xLAM 60k (+ optional irrelevance negative set)."""

from __future__ import annotations

import json
from typing import Any

from datasets import Dataset, concatenate_datasets, load_dataset


def xlam_tools_to_openai(xlam_tools_str: str) -> list[dict[str, Any]]:
    """Convert xLAM's JSON tool specification into OpenAI/Qwen chat_template function schemas."""
    raw_tools = json.loads(xlam_tools_str)
    openai_tools: list[dict[str, Any]] = []
    for t in raw_tools:
        params = t.get("parameters", {})
        properties: dict[str, Any] = {}
        required: list[str] = []
        if isinstance(params, dict):
            for pname, pspec in params.items():
                if isinstance(pspec, dict):
                    ptype = str(pspec.get("type", "string")).lower()
                    # Map Python-style types used in xLAM to JSON Schema types
                    type_map = {
                        "str": "string",
                        "int": "integer",
                        "float": "number",
                        "bool": "boolean",
                        "list": "array",
                        "dict": "object",
                    }
                    json_type = type_map.get(ptype.split(",")[0].strip(), "string")
                    properties[pname] = {
                        "type": json_type,
                        "description": str(pspec.get("description", "")),
                    }
                    if "optional" not in ptype and "default" not in pspec:
                        required.append(pname)
                else:
                    properties[pname] = {"type": "string"}
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": str(t.get("description", "")),
                    "parameters": schema,
                },
            }
        )
    return openai_tools


def load_xlam_splits(
    tokenizer: Any,
    n_train: int = 2000,
    n_eval: int = 300,
    seed: int = 42,
    enable_thinking: bool = False,
    include_irrelevance: int = 0,
) -> tuple[Dataset, Dataset]:
    """Load disjoint train/eval splits of xLAM 60k.

    Eval is always pinned to the tail of the shuffled 60k dataset (`[len-n_eval : len]`)
    so `n_train` can scale freely up to `60000 - n_eval` with zero leakage.
    """
    full_ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train").shuffle(seed=seed)
    n_total = len(full_ds)
    eval_start = max(0, n_total - n_eval)
    train_end = min(n_train, eval_start)

    raw_train = full_ds.select(range(train_end))
    raw_eval = full_ds.select(range(eval_start, n_total))

    def _format_row(row: dict[str, Any]) -> dict[str, Any]:
        tools = xlam_tools_to_openai(row["tools"])
        template_kwargs: dict[str, Any] = {
            "tools": tools,
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if not enable_thinking:
            template_kwargs["enable_thinking"] = False
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["query"]}], **template_kwargs
            )
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["query"]}], **template_kwargs
            )
        return {
            "prompt": prompt,
            "answers": row["answers"],
            "query": row["query"],
        }

    train_ds = raw_train.map(_format_row, remove_columns=raw_train.column_names)
    eval_ds = raw_eval.map(_format_row, remove_columns=raw_eval.column_names)

    if include_irrelevance > 0:
        irr = load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train").shuffle(seed=seed)
        irr = irr.select(range(min(include_irrelevance, len(irr))))

        def _format_irr(row: dict[str, Any]) -> dict[str, Any]:
            tools = xlam_tools_to_openai(row["tools"])
            template_kwargs: dict[str, Any] = {
                "tools": tools,
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if not enable_thinking:
                template_kwargs["enable_thinking"] = False
            try:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["query"]}], **template_kwargs
                )
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["query"]}], **template_kwargs
                )
            return {"prompt": prompt, "answers": "[]", "query": row["query"]}

        irr = irr.map(_format_irr, remove_columns=irr.column_names)
        train_ds = concatenate_datasets([train_ds, irr]).shuffle(seed=seed)

    return train_ds, eval_ds
