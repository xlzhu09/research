"""Workspace-scoped file tools (read, write, edit, list, search)."""

from __future__ import annotations

import os
from pathlib import Path

IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}


def resolve_safe_path(workspace: str, rel_path: str) -> Path:
    root = Path(workspace).resolve()
    target = (root / rel_path).resolve() if not Path(rel_path).is_absolute() else Path(rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{rel_path}' escapes workspace root '{root}'") from exc
    return target


def list_files(workspace: str, path: str = ".", max_entries: int = 120) -> str:
    target = resolve_safe_path(workspace, path)
    if not target.exists():
        return f"Error: path does not exist: {path}"
    if target.is_file():
        return f"{target.name} ({target.stat().st_size} bytes)"

    root = Path(workspace).resolve()
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            rel_file = (rel_dir / fname).as_posix()
            entries.append(rel_file)
            if len(entries) >= max_entries:
                entries.append(f"... (truncated at {max_entries} files)")
                return "\n".join(entries)
    return "\n".join(entries) if entries else "(empty directory)"


def read_file(workspace: str, path: str, start_line: int = 1, end_line: int = 250) -> str:
    target = resolve_safe_path(workspace, path)
    if not target.is_file():
        return f"Error: file not found: {path}"
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error reading {path}: {exc}"

    total = len(lines)
    s = max(1, start_line)
    e = min(total, max(s, end_line))
    numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
    header = f"File: {path} (lines {s}-{e} of {total})"
    return header + "\n" + "\n".join(numbered)


def write_file(workspace: str, path: str, content: str) -> str:
    target = resolve_safe_path(workspace, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {path}"


def edit_file(workspace: str, path: str, old_text: str, new_text: str) -> str:
    target = resolve_safe_path(workspace, path)
    if not target.is_file():
        return f"Error: file not found: {path}"
    original = target.read_text(encoding="utf-8")
    count = original.count(old_text)
    if count == 0:
        return f"Error: old_text not found in {path}"
    updated = original.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    return f"Replaced 1 occurrence in {path} (matched {count} total)"


def search_files(workspace: str, query: str, path: str = ".", max_matches: int = 40) -> str:
    target = resolve_safe_path(workspace, path)
    root = Path(workspace).resolve()
    query_lower = query.lower()
    matches: list[str] = []

    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            try:
                if fpath.stat().st_size > 1_000_000:
                    continue
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if query_lower in line.lower():
                    rel = fpath.relative_to(root).as_posix()
                    matches.append(f"{rel}:{lineno}: {line.strip()[:180]}")
                    if len(matches) >= max_matches:
                        matches.append(f"... (truncated at {max_matches} matches)")
                        return "\n".join(matches)
    return "\n".join(matches) if matches else f"No matches found for '{query}'."
