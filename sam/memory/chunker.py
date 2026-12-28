"""Structure-aware pure-Python text/Markdown chunker and Obsidian [[wikilink]] extractor."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")


@dataclass(frozen=True)
class TextChunk:
    """Single bounded document chunk preserving its Markdown heading breadcrumb."""

    index: int
    total: int
    heading_path: tuple[str, ...]
    text: str

    def format_with_breadcrumb(self) -> str:
        if not self.heading_path:
            return self.text
        crumb = " > ".join(self.heading_path)
        return f"[Section: {crumb}]\n{self.text}"


def compute_sha256(text: str) -> str:
    """Return deterministic SHA-256 hex digest for deduplicating ingested files."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_wikilinks(text: str, *, max_links: int = 30) -> list[str]:
    """Extract unique Obsidian-style [[Target]] or [[Target|Alias]] links from Markdown."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in _WIKILINK_RE.findall(text):
        target = raw.strip()
        if target.lower().endswith(".md"):
            target = target[:-3].strip()
        if not target:
            continue
        key = target.lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(target)
        if len(found) >= max_links:
            break
    return found


def chunk_text(
    text: str,
    *,
    max_chars: int = 1800,
    is_markdown: bool = True,
) -> list[TextChunk]:
    """Split text into bounded chunks preserving headings and reopening fenced code blocks."""
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []
    limit = max(200, max_chars)

    if len(cleaned) <= limit:
        first_heading: tuple[str, ...] = ()
        if is_markdown:
            for line in cleaned.splitlines():
                m = _HEADING_RE.match(line)
                if m:
                    first_heading = (m.group(2).strip(),)
                    break
        return [TextChunk(index=1, total=1, heading_path=first_heading, text=cleaned)]

    raw_chunks: list[tuple[tuple[str, ...], str]] = []
    heading_stack: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    chunk_heading: tuple[str, ...] = ()
    active_fence: str | None = None
    active_fence_header: str = ""

    def _flush() -> None:
        nonlocal current_lines, current_len, chunk_heading
        if not current_lines:
            return
        body_lines = list(current_lines)
        if active_fence is not None:
            body_lines.append(active_fence)
        body = "\n".join(body_lines).strip()
        if body:
            raw_chunks.append((chunk_heading, body))
        current_lines = [active_fence_header] if active_fence is not None else []
        current_len = sum(len(ln) + 1 for ln in current_lines)
        chunk_heading = tuple(heading_stack)

    for line in cleaned.splitlines():
        if is_markdown:
            fence_match = _FENCE_RE.match(line.lstrip())
            if fence_match:
                marker = fence_match.group(1)
                if active_fence is None:
                    active_fence = marker
                    active_fence_header = line.lstrip()
                elif marker.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                    active_fence = None
                    active_fence_header = ""
            elif active_fence is None:
                h_match = _HEADING_RE.match(line)
                if h_match:
                    level = len(h_match.group(1))
                    title = h_match.group(2).strip()
                    if current_lines and current_len >= max(200, limit // 2):
                        _flush()
                    heading_stack = heading_stack[: level - 1]
                    heading_stack.append(title)
                    if not current_lines:
                        chunk_heading = tuple(heading_stack)

        line_len = len(line) + 1
        if current_lines and current_len + line_len > limit:
            _flush()

        # Hard-split extraordinarily long single lines safely.
        if len(line) > limit:
            for start in range(0, len(line), limit):
                part = line[start : start + limit]
                current_lines.append(part)
                current_len += len(part) + 1
                if current_len >= limit:
                    _flush()
            continue

        if not current_lines:
            chunk_heading = tuple(heading_stack)
        current_lines.append(line)
        current_len += line_len

    if active_fence is not None:
        active_fence = None
        active_fence_header = ""
    _flush()

    total = len(raw_chunks)
    return [
        TextChunk(index=idx, total=total, heading_path=hp, text=body)
        for idx, (hp, body) in enumerate(raw_chunks, start=1)
    ]
