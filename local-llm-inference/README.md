# local-llm-inference

Local Hugging Face SLM/LLM inference using `uv` + PyTorch CUDA 12.8 (`sm_120` / RTX 5070).

## Setup

1. Sync dependencies (installs Python 3.12 + CUDA 12.8 PyTorch automatically):
   ```powershell
   uv sync
   ```
2. Log in to Hugging Face (required for gated models like Gemma / Llama):
   ```powershell
   uv run hf auth login
   ```

## Usage

Run `Qwen/Qwen3.5-4B` in 4-bit FP4 (or NF4 / BF16):
```powershell
uv run python infer.py --model Qwen/Qwen3.5-4B --quant fp4 --prompt "Explain KV caching in 3 bullets."
```

Run `Qwen/Qwen3.5-4B` in full BF16 (~8.7 GB VRAM) with thinking disabled:
```powershell
uv run python infer.py --model Qwen/Qwen3.5-4B --quant none --no-thinking --prompt "Explain KV caching in 3 bullets."
```

Run an 8B–14B model in 4-bit NF4:
```powershell
uv run python infer.py --model Qwen/Qwen3-8B --quant nf4 --prompt "Summarize LoRA vs QLoRA."
```

## Notes

- Model weights are cached in `HF_HOME` (`D:\hf_cache`) so they do not consume `C:\` space.
- Supports both text-only causal LMs (`AutoModelForCausalLM`) and multimodal conditional-generation models like Qwen3.5 (`AutoModelForImageTextToText`).
