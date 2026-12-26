"""Application configuration for OpenAI-compatible model backends (vLLM, Ollama, etc.)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    api_base_url: str = "http://127.0.0.1:8001/v1"
    api_model: str = "AxionML/Qwen3.5-4B-NVFP4"
    api_key: str = ""
    enable_thinking: bool = True
    thinking_effort: Literal["low", "medium", "high"] = "medium"
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=2048, ge=64, le=16384)


DEFAULT_WORKSPACE = str(Path(__file__).resolve().parents[3])  # research repo root
