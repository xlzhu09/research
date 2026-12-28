"""Evaluate zero-shot or RL-trained checkpoint on held-out xLAM 60k split."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from src.data import load_xlam_splits
from src.rewards import score_prediction


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SLM tool-use accuracy on xLAM.")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="Base HF model or full-param checkpoint dir.")
    p.add_argument("--adapter", default="", help="Optional LoRA/QLoRA adapter directory.")
    p.add_argument(
        "--no-merge",
        action="store_true",
        help="Keep LoRA adapter unmerged during eval (default merges via merge_and_unload when possible).",
    )
    p.add_argument("--n-eval", type=int, default=300, help="Number of pinned tail held-out eval examples.")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--output", default="", help="Optional JSON file path to save metrics.")
    return p.parse_args()


def load_model_for_eval(model_id: str, adapter: str, merge_adapter: bool = True):
    cfg = AutoConfig.from_pretrained(model_id)
    is_vlm = type(cfg) in AutoModelForImageTextToText._model_mapping
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    merged = False
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        if merge_adapter and hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
            merged = True
    model.eval()
    return model, merged


def main() -> None:
    args = parse_args()
    print(f"HF_HOME={os.environ.get('HF_HOME', '(default)')}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, merged = load_model_for_eval(args.model, args.adapter, merge_adapter=not args.no_merge)
    if args.adapter:
        print(f"Loaded adapter={args.adapter} (merged={merged})")

    _, eval_ds = load_xlam_splits(
        tokenizer,
        n_train=0,
        n_eval=args.n_eval,
        enable_thinking=args.enable_thinking,
    )

    n = len(eval_ds)
    fmt_ok = tool_ok = exact_ok = 0
    arg_f1_sum = 0.0
    total_tokens = 0
    t0 = time.perf_counter()

    for idx, row in enumerate(eval_ds, start=1):
        inputs = tokenizer(row["prompt"], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[-1] :]
        total_tokens += int(gen_ids.numel())
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        s = score_prediction(text, row["answers"])
        fmt_ok += int(s["format_ok"])
        tool_ok += int(s["tool_match"])
        exact_ok += int(s["exact_match"])
        arg_f1_sum += s["arg_f1"]

        if idx % 20 == 0 or idx == n:
            elapsed = time.perf_counter() - t0
            print(
                f"[{idx}/{n}] fmt={fmt_ok/idx:.1%} tool={tool_ok/idx:.1%} "
                f"exact={exact_ok/idx:.1%} arg_f1={arg_f1_sum/idx:.3f} ({elapsed:.1f}s)"
            )

    metrics = {
        "model": args.model,
        "adapter": args.adapter or None,
        "merged": merged if args.adapter else None,
        "n_eval": n,
        "format_valid_rate": round(fmt_ok / n, 4),
        "tool_name_accuracy": round(tool_ok / n, 4),
        "exact_match_accuracy": round(exact_ok / n, 4),
        "avg_arg_f1": round(arg_f1_sum / n, 4),
        "avg_gen_tokens": round(total_tokens / n, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print("\n=== Eval Summary ===")
    print(json.dumps(metrics, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
