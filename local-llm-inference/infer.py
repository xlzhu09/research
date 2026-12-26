"""Minimal local Hugging Face LLM/VLM inference script (BF16, NF4, or FP4)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import time

# Ensure HF_HOME points to D:\hf_cache if unset (e.g. IDE terminals opened before env var was set).
if not os.environ.get("HF_HOME") and os.path.isdir(r"D:\hf_cache"):
    os.environ["HF_HOME"] = r"D:\hf_cache"

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HF LLM inference.")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.5-4B",
        help="Hugging Face model ID (e.g., Qwen/Qwen3.5-4B, Qwen/Qwen3-8B, microsoft/Phi-4-mini-instruct).",
    )
    parser.add_argument(
        "--prompt",
        default="Explain post-training quantization in 3 concise bullet points.",
        help="User prompt.",
    )
    parser.add_argument(
        "--quant",
        choices=["none", "nf4", "fp4"],
        default="none",
        help="Quantization mode: none (BF16), nf4 (4-bit NF4), or fp4 (4-bit FP4 via bitsandbytes).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0 for greedy decoding).",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking mode if supported by the model's chat template (e.g., Qwen3 / Qwen3.5).",
    )
    return parser.parse_args()


def load_model(model_id: str, quant: str):
    config = AutoConfig.from_pretrained(model_id)
    is_vlm = type(config) in AutoModelForImageTextToText._model_mapping
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM

    model_kwargs: dict = {
        "device_map": "auto",
        "dtype": torch.bfloat16,
    }
    if importlib.util.find_spec("triton") is None:
        model_kwargs["use_kernels"] = False
    if quant in ("nf4", "fp4"):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"] if is_vlm else ["lm_head"],
        )

    return model_cls.from_pretrained(model_id, **model_kwargs)


def main() -> None:
    args = parse_args()

    print(f"HF_HOME: {os.environ.get('HF_HOME', '(default)')}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Loading {args.model} (quant={args.quant})...")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.quant)
    load_s = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"Loaded in {load_s:.1f}s | GPU memory allocated: {vram_gb:.2f} GB\n")

    messages = [{"role": "user", "content": args.prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        template_kwargs: dict = {
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": True,
        }
        if args.no_thinking:
            template_kwargs["enable_thinking"] = False
        inputs = tokenizer.apply_chat_template(messages, **template_kwargs).to(model.device)
    else:
        inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "streamer": streamer,
        "do_sample": args.temperature > 0,
    }
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature

    t1 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    gen_s = time.perf_counter() - t1

    new_tokens = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
    tok_per_s = new_tokens / gen_s if gen_s > 0 else 0.0
    print(f"\n--- Generated {new_tokens} tokens in {gen_s:.2f}s ({tok_per_s:.1f} tok/s) ---")


if __name__ == "__main__":
    main()
