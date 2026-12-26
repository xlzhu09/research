"""Lightweight async GPU telemetry via nvidia-smi (with graceful non-NVIDIA fallback)."""

from __future__ import annotations

import asyncio
import shutil
from typing import Any


def _to_float(val: str) -> float | None:
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return None


async def get_gpu_stats() -> dict[str, Any]:
    """Query live GPU utilization, VRAM, temperature, and power draw."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"available": False}

    try:
        proc = await asyncio.create_subprocess_exec(
            nvidia_smi,
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
        if proc.returncode != 0:
            return {"available": False}
        first_line = stdout_b.decode("utf-8", errors="replace").strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 7:
            return {"available": False}

        name = parts[0]
        util_pct = _to_float(parts[1]) or 0.0
        mem_used_mb = _to_float(parts[2]) or 0.0
        mem_total_mb = _to_float(parts[3]) or 0.0
        temp_c = _to_float(parts[4])
        power_w = _to_float(parts[5])
        power_limit_w = _to_float(parts[6])

        mem_used_gb = round(mem_used_mb / 1024.0, 2)
        mem_total_gb = round(mem_total_mb / 1024.0, 2)
        mem_pct = round((mem_used_mb / mem_total_mb) * 100.0, 1) if mem_total_mb > 0 else 0.0

        return {
            "available": True,
            "name": name,
            "utilization_pct": round(util_pct, 1),
            "memory_used_gb": mem_used_gb,
            "memory_total_gb": mem_total_gb,
            "memory_pct": mem_pct,
            "temperature_c": round(temp_c) if temp_c is not None else None,
            "power_w": round(power_w, 1) if power_w is not None else None,
            "power_limit_w": round(power_limit_w, 0) if power_limit_w is not None else None,
        }
    except Exception:  # noqa: BLE001
        return {"available": False}
