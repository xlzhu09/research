# RLVR Tool-Use Experiment Log

Structured benchmark of **RL with Verifiable Rewards (GRPO)** for Small Language Model tool calling on **`Salesforce/xlam-function-calling-60k`**.

---

## Experimental Setup

- **Hardware:** 1× NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`), Intel Core Ultra 7 265F, 32 GB RAM, WSL2 Ubuntu (`torch 2.14.1+cu130`, `trl 1.20.0`, `peft 0.22.0`, `bitsandbytes 0.51.0`).
- **Base Model:** `Qwen/Qwen3.5-0.8B` (`873M` params, `Qwen3_5ForConditionalGeneration`; vision encoder frozen, `enable_thinking=False` for low-latency direct tool calls).
- **Dataset:** [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (`seed=42`).
  - **Train:** first `2,000` rows (`0:2000`).
  - **Held-Out Eval:** permanently pinned tail `300` rows (`59700:60000`, zero leakage for any `n_train ≤ 59,700`).
- **Verifiable Rewards (`src/rewards.py`, max `+1.0`):**
  - `format_reward` (`+0.20`): valid parseable `<tool_call>` XML/JSON with balanced tags (or clean abstention when gold is empty).
  - `accuracy_reward` (`+0.80`): `+0.25` exact tool-name multiset match + `0.25 × Arg F1` (normalized key-value overlap) + `+0.30` exact `(name, arguments)` match.
- **Training Hyperparameters:** BF16 LoRA (`r=16, α=32, dropout=0.05` on attention + MLP projections), `num_generations=4`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=2`, `max_completion_length=192`, `lr=2e-5`, `β=0.04` (KL regularization), `optim=adamw_bnb_8bit`, `gradient_checkpointing=True`, `1 epoch`.
- **Evaluation Protocol:** Greedy decoding (`do_sample=False`, natural EOS stop so parallel multi-tool calls are never truncated, `max_new_tokens=256`). LoRA adapters are merged via `merge_and_unload()` prior to evaluation.

---

## Results (`n_eval = 300` Pinned Tail Split)

| Experiment | Mode | Train N | Format Valid | Tool Name Acc | Exact Match | Avg Arg F1 | Avg Gen Tokens | Eval Time (300 ex) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Zero-Shot)** | — | 0 | 82.7% | 80.7% | 56.3% | 0.7022 | 94.6 | 608.1s |
| **BF16 LoRA GRPO (merged)** | `lora` (`r=16, β=0.04`) | 2,000 | **99.3%** (+16.7%) | **98.3%** (+17.7%) | **76.0%** (+19.7%) | **0.8902** (+0.188) | **74.4** (-21%) | **408.6s** (-33%) |

---

## Key Findings

1. **Massive RLVR gains at `0.8B` scale:** With just 2,000 prompts (~3.3% of xLAM 60k) and purely programmatic verifiable rewards (no reward model, no SFT), `Qwen/Qwen3.5-0.8B` jumped **`+19.7` points on Exact Match** (`56.3% → 76.0%`), **`+17.7` points on Tool Name Accuracy** (`80.7% → 98.3%`), and **`+0.188` on Arg F1** (`0.702 → 0.890`).
2. **Near-perfect structural reliability:** Format validity rose from `82.7% → 99.3%` (`298 / 300` valid), eliminating almost all malformed XML/JSON tool calls.
3. **Emergent speed & conciseness:** Merged LoRA inference ran **33% faster** (`608.1s → 408.6s`) and generated **21% fewer tokens** (`94.6 → 74.4`) with no explicit length penalty—primarily by eliminating rambling/malformed generations.
4. **Evaluation pitfall caught:** Stopping generation on `</tool_call>` artificially truncates parallel multi-tool calls (deflating `tool_name_accuracy` from `98.3%` down to `42.7%`); allowing natural EOS stop is essential for parallel tool-calling benchmarks.

---

## Planned Next Experiments

1. **Abstention / Irrelevance calibration:** Mix `MadeAgents/xlam-irrelevance-7.5k` (`--include-irrelevance 400`) and evaluate on both xLAM + BFCL (`simple`, `parallel`, `irrelevance`).
2. **Error analysis on the remaining 24% non-exact-match cases:** Inspect argument value formatting vs. optional default parameters.
3. **Scale up to `Qwen/Qwen3.5-4B` (`--mode qlora`)** and test the merged/LoRA adapter live inside `local-agent` via WSL2 vLLM.
