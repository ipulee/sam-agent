"""Pluggable web search providers (free DuckDuckGo HTML backend by default)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 13; Mobile) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36"
)


@dataclass(frozen=True)
class SearchResult:
    """Normalized single web search result."""

    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    """Protocol implemented by all pluggable search backends."""

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        """Search the web and return normalized results."""


def unwrap_ddg_url(raw_href: str) -> str:
    """Extract the target URL from DuckDuckGo redirect links (`uddg` query param)."""
    if not raw_href:
        return ""
    href = raw_href.strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return href


def parse_ddg_html(html: str, *, max_results: int = 5) -> list[SearchResult]:
    """Parse DuckDuckGo HTML search page into normalized SearchResult objects."""
    soup = BeautifulSoup(html, "html.parser")
    results: list[SearchResult] = []
    for block in soup.select(".result"):
        link = block.select_one("a.result__a")
        if link is None:
            continue
        title = link.get_text(" ", strip=True)
        url = unwrap_ddg_url(str(link.get("href") or ""))
        snippet_el = block.select_one(".result__snippet")
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        if not title or not url:
            continue
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


class DuckDuckGoHtmlSearchProvider:
    """Zero-API-key web search provider using DuckDuckGo HTML endpoint."""

    SEARCH_URL = "https://html.duckduckgo.com/html/"

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        """Execute a DuckDuckGo HTML search query."""
        cleaned = query.strip()
        if not cleaned:
            return []
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        async with httpx.AsyncClient(
            timeout=self._timeout_seconds,
            headers=headers,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            response = await client.post(self.SEARCH_URL, data={"q": cleaned})
            response.raise_for_status()
            return parse_ddg_html(response.text, max_results=max_results)
