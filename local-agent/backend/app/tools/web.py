"""Web search (DuckDuckGo via ddgs) and URL text fetching tools."""

from __future__ import annotations

import asyncio

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

MAX_PAGE_CHARS = 8000


def _sync_web_search(query: str, max_results: int = 5) -> str:
    results = list(DDGS().text(query, max_results=max_results))
    if not results:
        return f"No search results found for '{query}'."
    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "")
        href = item.get("href", "")
        body = item.get("body", "")
        lines.append(f"{idx}. {title}\n   URL: {href}\n   {body}")
    return "\n\n".join(lines)


async def web_search(query: str, max_results: int = 5) -> str:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, _sync_web_search, query, max_results)
    except Exception as exc:  # noqa: BLE001
        return f"Web search error: {exc}"


async def fetch_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20.0),
            follow_redirects=True,
            headers={"User-Agent": "local-agent/0.1 (+https://localhost)"},
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            text = resp.text
    except Exception as exc:  # noqa: BLE001
        return f"Error fetching {url}: {exc}"

    if "html" in content_type.lower() or "<html" in text[:500].lower():
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        cleaned = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    else:
        cleaned = text

    if len(cleaned) > MAX_PAGE_CHARS:
        return cleaned[:MAX_PAGE_CHARS] + "\n... (truncated)"
    return cleaned or "(empty page)"
