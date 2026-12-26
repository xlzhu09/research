"""Local Hugging Face Transformers provider with streaming and VRAM lifecycle management."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import json
import threading
import time
from typing import Any, AsyncIterator

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
    TextIteratorStreamer,
)

from app.config import THINKING_BUDGET_TOKENS, ModelConfig
from app.providers.base import BaseLLMProvider, StreamChunk, parse_tool_calls_from_text


class ThinkingBudgetLogitsProcessor(LogitsProcessor):
    """Forces </think> once generated thinking tokens exceed the configured effort budget."""

    def __init__(self, tokenizer: Any, prompt_len: int, max_think_tokens: int) -> None:
        self._prompt_len = prompt_len
        self._max_think_tokens = max_think_tokens
        end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        self._end_think_id: int | None = end_ids[-1] if len(end_ids) == 1 else None
        self._finished = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._finished or self._end_think_id is None:
            return scores
        gen_ids = input_ids[0, self._prompt_len :]
        if gen_ids.numel() > 0 and int(gen_ids[-1].item()) == self._end_think_id:
            self._finished = True
            return scores
        if gen_ids.numel() >= self._max_think_tokens:
            scores.fill_(float("-inf"))
            scores[:, self._end_think_id] = 0.0
            self._finished = True
        return scores


class HFLocalProvider(BaseLLMProvider):
    """Loads and streams from a local Hugging Face model, unloading cleanly on model switch."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._loaded_key: tuple[str, str] | None = None
        self._load_seconds: float = 0.0

    def is_loaded_for(self, model_id: str, quant: str) -> bool:
        return self._loaded_key == (model_id, quant) and self._model is not None

    def status(self) -> dict[str, Any]:
        vram_gb = (
            round(torch.cuda.memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "loaded": self._model is not None,
            "model_id": self._loaded_key[0] if self._loaded_key else None,
            "quant": self._loaded_key[1] if self._loaded_key else None,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "vram_gb": vram_gb,
            "load_seconds": round(self._load_seconds, 1),
        }

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_loaded(self, model_id: str, quant: str) -> None:
        key = (model_id, quant)
        with self._lock:
            if self._loaded_key == key and self._model is not None:
                return
            self._unload_locked()

            t0 = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            config = AutoConfig.from_pretrained(model_id)
            is_vlm = type(config) in AutoModelForImageTextToText._model_mapping
            model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM

            model_kwargs: dict[str, Any] = {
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

            model = model_cls.from_pretrained(model_id, **model_kwargs)
            self._tokenizer = tokenizer
            self._model = model
            self._loaded_key = key
            self._load_seconds = time.perf_counter() - t0

    def _prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        config: ModelConfig,
    ):
        tokenizer = self._tokenizer
        assert tokenizer is not None

        norm_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "tool":
                norm_messages.append(
                    {
                        "role": "tool",
                        "name": msg.get("name", "tool"),
                        "content": str(msg.get("content", "")),
                    }
                )
            elif role == "assistant" and msg.get("tool_calls"):
                norm_tcs = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    norm_tcs.append(
                        {
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": args},
                        }
                    )
                norm_messages.append(
                    {
                        "role": "assistant",
                        "content": str(msg.get("content") or ""),
                        "tool_calls": norm_tcs,
                    }
                )
            else:
                norm_messages.append({"role": role, "content": str(msg.get("content", ""))})

        template_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": True,
        }
        if not config.enable_thinking:
            template_kwargs["enable_thinking"] = False

        try:
            if tools:
                return tokenizer.apply_chat_template(
                    norm_messages, tools=tools, **template_kwargs
                ).to(self._model.device)
            return tokenizer.apply_chat_template(norm_messages, **template_kwargs).to(
                self._model.device
            )
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(norm_messages, **template_kwargs).to(
                self._model.device
            )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        config: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._ensure_loaded, config.hf_model_id, config.hf_quant)

        assert self._model is not None and self._tokenizer is not None
        inputs = await loop.run_in_executor(None, self._prepare_inputs, messages, tools, config)
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        think_budget = THINKING_BUDGET_TOKENS.get(config.thinking_effort, 768)
        effective_max_tokens = (
            max(config.max_new_tokens, think_budget + 512)
            if config.enable_thinking
            else config.max_new_tokens
        )

        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": effective_max_tokens,
            "streamer": streamer,
            "do_sample": config.temperature > 0,
        }
        if config.temperature > 0:
            gen_kwargs["temperature"] = config.temperature
        if config.enable_thinking:
            prompt_len = int(inputs["input_ids"].shape[-1])
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [ThinkingBudgetLogitsProcessor(self._tokenizer, prompt_len, think_budget)]
            )
        # Prevent Qwen3.5 / SLMs from hallucinating extra assistant turns after emitting a tool call
        if tools:
            gen_kwargs["stop_strings"] = ["</tool_call>"]
            gen_kwargs["tokenizer"] = self._tokenizer

        error_holder: list[BaseException] = []
        t0 = time.perf_counter()

        def _generate() -> None:
            try:
                with torch.inference_mode():
                    self._model.generate(**gen_kwargs)
            except BaseException as exc:  # noqa: BLE001
                error_holder.append(exc)

        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _pump() -> None:
            try:
                for token_text in streamer:
                    loop.call_soon_threadsafe(queue.put_nowait, token_text)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        gen_thread = threading.Thread(target=_generate, daemon=True)
        pump_thread = threading.Thread(target=_pump, daemon=True)
        gen_thread.start()
        pump_thread.start()

        full_text_parts: list[str] = []
        while True:
            piece = await queue.get()
            if piece is None:
                break
            full_text_parts.append(piece)
            yield StreamChunk(text_delta=piece)

        gen_thread.join(timeout=5.0)
        if error_holder:
            raise error_holder[0]

        full_text = "".join(full_text_parts)
        _, tool_calls = parse_tool_calls_from_text(full_text)
        elapsed = time.perf_counter() - t0
        yield StreamChunk(
            done=True,
            tool_calls=tool_calls,
            usage={"elapsed_s": round(elapsed, 2)},
        )
