"""Structured JSONL + human-readable file logging for local-agent."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
TEXT_LOG_PATH = LOG_DIR / "agent.log"
JSONL_LOG_PATH = LOG_DIR / "agent.jsonl"


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("local_agent")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = RotatingFileHandler(
        TEXT_LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


logger = _setup_logger()


def log_event(event_type: str, request_id: str, **fields: Any) -> None:
    """Write a structured event to agent.jsonl and a readable summary to agent.log."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "event": event_type,
        **fields,
    }
    try:
        with JSONL_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass

    summary_parts = [f"{k}={repr(v)[:200]}" for k, v in fields.items()]
    logger.info("[%s] %s %s", request_id, event_type, " ".join(summary_parts))


def read_recent_logs(limit: int = 100) -> list[dict[str, Any]]:
    if not JSONL_LOG_PATH.is_file():
        return []
    lines = JSONL_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
