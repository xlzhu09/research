"""Tool schemas, approval policy, and execution dispatcher."""

from __future__ import annotations

import asyncio
from typing import Any

from app.tools import files, shell, web

# Tools that mutate disk or execute arbitrary commands require human approval by default.
APPROVAL_REQUIRED_TOOLS = {"run_shell", "write_file", "edit_file"}

ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in workspace"},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-indexed end line (default 250)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "old_text": {"type": "string", "description": "Exact text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Case-insensitive substring search across text files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "path": {"type": "string", "description": "Optional subdirectory (default '.')"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command inside the workspace (PowerShell on Windows, bash on Linux/macOS).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using DuckDuckGo for up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Number of results (default 5)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and extract readable text from an HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL"},
                },
                "required": ["url"],
            },
        },
    },
]

TOOL_GROUPS = {
    "files": {"list_files", "read_file", "write_file", "edit_file", "search_files"},
    "shell": {"run_shell"},
    "web": {"web_search", "fetch_url"},
}


def get_enabled_schemas(enabled_groups: list[str]) -> list[dict[str, Any]]:
    allowed: set[str] = set()
    for group in enabled_groups:
        allowed.update(TOOL_GROUPS.get(group, set()))
    return [t for t in ALL_TOOL_SCHEMAS if t["function"]["name"] in allowed]


async def execute_tool(name: str, arguments: dict[str, Any], workspace: str) -> str:
    loop = asyncio.get_running_loop()
    try:
        if name == "list_files":
            return await loop.run_in_executor(
                None, files.list_files, workspace, str(arguments.get("path", "."))
            )
        if name == "read_file":
            return await loop.run_in_executor(
                None,
                files.read_file,
                workspace,
                str(arguments["path"]),
                int(arguments.get("start_line", 1)),
                int(arguments.get("end_line", 250)),
            )
        if name == "write_file":
            return await loop.run_in_executor(
                None, files.write_file, workspace, str(arguments["path"]), str(arguments["content"])
            )
        if name == "edit_file":
            return await loop.run_in_executor(
                None,
                files.edit_file,
                workspace,
                str(arguments["path"]),
                str(arguments["old_text"]),
                str(arguments["new_text"]),
            )
        if name == "search_files":
            return await loop.run_in_executor(
                None,
                files.search_files,
                workspace,
                str(arguments["query"]),
                str(arguments.get("path", ".")),
            )
        if name == "run_shell":
            return await shell.run_shell(
                workspace, str(arguments["command"]), int(arguments.get("timeout_s", 60))
            )
        if name == "web_search":
            return await web.web_search(str(arguments["query"]), int(arguments.get("max_results", 5)))
        if name == "fetch_url":
            return await web.fetch_url(str(arguments["url"]))
        return f"Error: unknown tool '{name}'"
    except Exception as exc:  # noqa: BLE001
        return f"Tool '{name}' failed: {exc}"
