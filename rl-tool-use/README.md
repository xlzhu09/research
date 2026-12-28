# rl-tool-use

RLVR (**GRPO**) experiments for Small Language Model tool calling on **`Salesforce/xlam-function-calling-60k`**, designed for a single **RTX 5070 (12 GB VRAM)** in **WSL2 Ubuntu**.

Supports direct apples-to-apples comparisons between:
- `--mode full` — Full-parameter BF16 text backbone + 8-bit AdamW (vision encoder frozen)
- `--mode lora` — Full-precision BF16 LoRA
- `--mode qlora` — 4-bit NF4 QLoRA (scales up to 4B–8B models)

See [EXPERIMENTS.md](./EXPERIMENTS.md) for the live benchmark table and ablation results.

## One-Time Prerequisites

1. Click **Agree and access repository** on [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (`gated=auto`, instant approval).
2. Run inside **WSL2 Ubuntu** (reusing `D:\hf_cache` via `/mnt/d/hf_cache`):
   ```bash
   export HF_HOME=/mnt/d/hf_cache
   cd /path/to/research/rl-tool-use
   ```

## Usage (inside WSL2)

### 1. Zero-shot Baseline Eval
```bash
/root/rl-tool-use-venv/bin/python -m src.eval \
  --model Qwen/Qwen3.5-0.8B \
  --n-eval 100 \
  --output outputs/baseline_0.8b.json
```

### 2. Full-Parameter GRPO (`Qwen/Qwen3.5-0.8B`)
```bash
/root/rl-tool-use-venv/bin/python -m src.train_grpo \
  --model Qwen/Qwen3.5-0.8B \
  --mode full \
  --n-train 2000 \
  --num-generations 4 \
  --lr 5e-6 \
  --output-dir outputs/qwen3.5-0.8b-grpo-full
```

### 3. BF16 LoRA GRPO Ablation (same model, same data)
```bash
/root/rl-tool-use-venv/bin/python -m src.train_grpo \
  --model Qwen/Qwen3.5-0.8B \
  --mode lora \
  --n-train 2000 \
  --num-generations 4 \
  --lr 2e-5 \
  --beta 0.04 \
  --output-dir outputs/qwen3.5-0.8b-grpo-lora
```

### 4. Post-RL Eval
```bash
# Full-param checkpoint:
/root/rl-tool-use-venv/bin/python -m src.eval --model outputs/qwen3.5-0.8b-grpo-full --n-eval 100

# LoRA adapter:
/root/rl-tool-use-venv/bin/python -m src.eval --model Qwen/Qwen3.5-0.8B --adapter outputs/qwen3.5-0.8b-grpo-lora --n-eval 100
```

## Optional: Auto-Archive Checkpoints to Google Drive (`rclone`)

1. One-time OAuth setup in WSL2 (`rclone config` → `n` → name `gdrive` → select **Google Drive** → leave client_id/secret blank → scope `1` → auto-config browser login):
   ```bash
   wsl -d Ubuntu -u root -- rclone config
   ```
2. Pass `--gdrive-dest` (add `--gdrive-move` to delete local copy after verified upload):
   ```bash
   /root/rl-tool-use-venv/bin/python -m src.train_grpo \
     --mode lora --n-train 2000 \
     --gdrive-dest gdrive:research-artifacts/rl-tool-use
   ```
