"""GRPO (RLVR) training script for Qwen/Qwen3.5-0.8B (Full-Param, BF16 LoRA, or 4-bit QLoRA)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import GRPOConfig, GRPOTrainer

from src.data import load_xlam_splits
from src.rewards import accuracy_reward, format_reward


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an SLM on xLAM 60k with GRPO (RLVR).")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument(
        "--mode",
        choices=["full", "lora", "qlora"],
        default="full",
        help="full (BF16 + 8-bit AdamW, vision frozen), lora (BF16 LoRA), or qlora (4-bit NF4 LoRA).",
    )
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-eval", type=int, default=300)
    p.add_argument("--include-irrelevance", type=int, default=0, help="Optional negative abstention rows.")
    p.add_argument("--num-generations", type=int, default=4, help="GRPO group size G.")
    p.add_argument("--batch-size", type=int, default=1, help="per_device_train_batch_size (prompts per step).")
    p.add_argument("--grad-accum", type=int, default=4, help="gradient_accumulation_steps.")
    p.add_argument("--save-steps", type=int, default=250, help="Checkpoint save interval in optimizer steps.")
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty (0.0 saves a ref model copy in full mode).")
    p.add_argument("--enable-thinking", action="store_true")
    default_out = (
        "/mnt/d/rl_outputs/qwen3.5-0.8b-grpo"
        if os.path.isdir("/mnt/d")
        else "outputs/qwen3.5-0.8b-grpo"
    )
    p.add_argument("--output-dir", default=default_out)
    p.add_argument("--save-total-limit", type=int, default=2, help="Max intermediate checkpoints to keep.")
    p.add_argument(
        "--save-optimizer",
        action="store_true",
        help="Also save optimizer/scheduler states in checkpoints (default saves weights/adapter only).",
    )
    p.add_argument(
        "--gdrive-dest",
        default="",
        help="Optional rclone remote destination (e.g. 'gdrive:research-artifacts/rl-tool-use').",
    )
    p.add_argument(
        "--gdrive-move",
        action="store_true",
        help="Move (delete local after verified upload) instead of copying when --gdrive-dest is set.",
    )
    p.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="Optional checkpoint directory to resume training from (e.g., outputs/.../checkpoint-1500).",
    )
    return p.parse_args()


def load_trainable_model(model_id: str, mode: str):
    cfg = AutoConfig.from_pretrained(model_id)
    is_vlm = type(cfg) in AutoModelForImageTextToText._model_mapping
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM

    kwargs: dict = {"dtype": torch.bfloat16, "device_map": "auto"}
    if mode == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"] if is_vlm else ["lm_head"],
        )

    model = cls.from_pretrained(model_id, **kwargs)

    # Freeze unused vision encoder on multimodal Qwen3.5 models to save VRAM & optimizer state
    if is_vlm and hasattr(model, "model") and hasattr(model.model, "visual"):
        for param in model.model.visual.parameters():
            param.requires_grad = False

    return model, is_vlm


def main() -> None:
    args = parse_args()
    print(f"HF_HOME={os.environ.get('HF_HOME', '(default)')} | mode={args.mode} | model={args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, _ = load_xlam_splits(
        tokenizer,
        n_train=args.n_train,
        n_eval=args.n_eval,
        enable_thinking=args.enable_thinking,
        include_irrelevance=args.include_irrelevance,
    )

    model, _ = load_trainable_model(args.model, args.mode)

    peft_config = None
    if args.mode in ("lora", "qlora"):
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )

    grpo_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.epochs,
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_bnb_8bit",
        beta=args.beta,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=not args.save_optimizer,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[format_reward, accuracy_reward],
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=peft_config,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved trained checkpoint to {args.output_dir}")

    if args.gdrive_dest:
        rclone_bin = shutil.which("rclone")
        if not rclone_bin:
            print("Warning: rclone not found in PATH; skipping Google Drive upload.")
        else:
            run_name = Path(args.output_dir).name
            remote_target = f"{args.gdrive_dest.rstrip('/')}/{run_name}"
            action = "move" if args.gdrive_move else "copy"
            print(f"Uploading {args.output_dir} -> {remote_target} via rclone {action}...")
            subprocess.run([rclone_bin, action, args.output_dir, remote_target, "--progress"], check=True)
            print(f"Google Drive archive complete: {remote_target}")


if __name__ == "__main__":
    main()
