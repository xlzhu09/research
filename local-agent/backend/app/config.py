"""Application configuration and provider settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Ensure HF_HOME points to D:\hf_cache if unset and available (avoids filling C:).
if not os.environ.get("HF_HOME") and os.path.isdir(r"D:\hf_cache"):
    os.environ["HF_HOME"] = r"D:\hf_cache"


class ModelConfig(BaseModel):
    provider: Literal["hf_local", "openai_compat"] = "hf_local"
    # Local Hugging Face Transformers settings
    hf_model_id: str = "Qwen/Qwen3.5-4B"
    hf_quant: Literal["none", "nf4", "fp4"] = "nf4"
    enable_thinking: bool = True
    thinking_effort: Literal["low", "medium", "high"] = "medium"
    # OpenAI-compatible API settings (vLLM, SGLang, Ollama, OpenAI, etc.)
    api_base_url: str = "http://127.0.0.1:11434/v1"
    api_model: str = "qwen3:8b"
    api_key: str = ""
    # Generation parameters
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=1024, ge=64, le=8192)


THINKING_BUDGET_TOKENS: dict[str, int] = {
    "low": 256,
    "medium": 768,
    "high": 2048,
}


DEFAULT_WORKSPACE = str(Path(__file__).resolve().parents[3])  # research repo root
