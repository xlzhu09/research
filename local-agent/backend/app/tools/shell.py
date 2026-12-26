"""Cross-platform shell execution tool (requires human-in-the-loop approval)."""

from __future__ import annotations

import asyncio
import platform
from pathlib import Path

MAX_OUTPUT_CHARS = 8000


async def run_shell(workspace: str, command: str, timeout_s: int = 60) -> str:
    cwd = Path(workspace).resolve()
    if not cwd.is_dir():
        return f"Error: workspace directory does not exist: {cwd}"

    if platform.system() == "Windows":
        args = ["powershell", "-NoProfile", "-Command", command]
    else:
        args = ["bash", "-lc", command]

    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return f"Error: command timed out after {timeout_s}s."

    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    parts = [f"Exit code: {proc.returncode}"]
    if stdout:
        parts.append(f"STDOUT:\n{stdout[:MAX_OUTPUT_CHARS]}")
    if stderr:
        parts.append(f"STDERR:\n{stderr[:MAX_OUTPUT_CHARS]}")
    return "\n\n".join(parts)
