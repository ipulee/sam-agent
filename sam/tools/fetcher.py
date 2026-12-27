"""Lightweight pure-Python web page text extractor for ResearcherWorker."""

from __future__ import annotations

import logging
import re
from typing import Protocol

import httpx
from bs4 import BeautifulSoup

from sam.tools.search import DEFAULT_USER_AGENT

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_DROP_TAGS = ("script", "style", "noscript", "svg", "nav", "footer", "header", "aside")


class PageFetcher(Protocol):
    """Protocol implemented by pluggable web page content fetchers."""

    async def fetch_text(self, url: str, *, max_chars: int = 2500) -> str:
        """Fetch a web page URL and return cleaned readable text."""


def extract_clean_text(html: str, *, max_chars: int = 2500) -> str:
    """Strip boilerplate tags from HTML and return compact readable text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in _DROP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    main_el = soup.find("article") or soup.find("main") or soup.body or soup
    raw = main_el.get_text(" ", strip=True)
    cleaned = _WS_RE.sub(" ", raw).strip()
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


class WebPageFetcher:
    """Lightweight httpx + BeautifulSoup page fetcher safe for Termux and Gemma 4 TPM."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    async def fetch_text(self, url: str, *, max_chars: int = 2500) -> str:
        if not url.startswith(("http://", "https://")):
            return ""
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds,
                headers=headers,
                follow_redirects=True,
                transport=self._transport,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                ctype = (response.headers.get("content-type") or "").lower()
                if "html" not in ctype and "text/" not in ctype:
                    return ""
                return extract_clean_text(response.text, max_chars=max_chars)
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Page fetch skipped for %s: %s", url, exc)
            return ""
