"""Modular WorkerAgents executing specialized subtasks on the 'hands' tier."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from sam.core.rate_limiter import RateLimitManager
from sam.core.state_manager import SubtaskRecord
from sam.tools.fetcher import PageFetcher, WebPageFetcher
from sam.tools.search import (
    DuckDuckGoHtmlSearchProvider,
    SearchProvider,
    build_concise_query,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerContext:
    """Inputs handed to a worker when executing a single subtask."""

    goal: str
    subtask: SubtaskRecord
    dependency_outputs: list[tuple[int, str, str]]
    memory_context: str = ""

    def format_dependencies(self) -> str:
        if not self.dependency_outputs:
            return "(None)"
        return "\n\n".join(
            f"[Step {seq}: {title}]\n{text.strip()}"
            for seq, title, text in self.dependency_outputs
        )


class BaseWorker(ABC):
    """Abstract base class for all SAM worker agents."""

    worker_type: str

    def __init__(self, rate_limiter: RateLimitManager) -> None:
        self._rate_limiter = rate_limiter

    @abstractmethod
    async def run(self, ctx: WorkerContext) -> str:
        """Execute the subtask and return its text result."""


class ResearcherWorker(BaseWorker):
    """Searches the web (pluggable SearchProvider) and extracts grounded notes."""

    worker_type = "researcher"

    def __init__(
        self,
        rate_limiter: RateLimitManager,
        search_provider: SearchProvider | None = None,
        page_fetcher: PageFetcher | None = None,
        *,
        max_results: int = 5,
    ) -> None:
        super().__init__(rate_limiter)
        self._search_provider = search_provider or DuckDuckGoHtmlSearchProvider()
        # Only enable live page fetching by default when using the real DuckDuckGo provider.
        self._page_fetcher = (
            page_fetcher
            if page_fetcher is not None
            else (WebPageFetcher() if search_provider is None else None)
        )
        self._max_results = max_results

    async def run(self, ctx: WorkerContext) -> str:
        query = build_concise_query(ctx.subtask.title, ctx.subtask.instruction, max_words=8)
        search_block = "(No external search results available.)"
        fetched_excerpt = ""
        try:
            results = await self._search_provider.search(
                query,
                max_results=self._max_results,
            )
            if results:
                search_block = "\n".join(
                    f"- {r.title}\n  URL: {r.url}\n  Snippet: {r.snippet}"
                    for r in results
                )
                if self._page_fetcher is not None:
                    excerpt = await self._page_fetcher.fetch_text(
                        results[0].url,
                        max_chars=2200,
                    )
                    if excerpt:
                        fetched_excerpt = f"\n\nTop Source Excerpt ({results[0].url}):\n{excerpt}"
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.warning("Web search failed for query=%r: %s", query, exc)
            search_block = f"(Web search failed gracefully: {exc})"

        memory_block = (
            f"\nPrior memory context:\n{ctx.memory_context.strip()}\n"
            if ctx.memory_context.strip()
            else ""
        )
        prompt = (
            f"Overall Goal: {ctx.goal}\n"
            f"Task Title: {ctx.subtask.title}\n"
            f"Instruction: {ctx.subtask.instruction}\n"
            f"{memory_block}\n"
            f"Previous Step Outputs:\n{ctx.format_dependencies()}\n\n"
            f"Web Search Results:\n{search_block}{fetched_excerpt}\n\n"
            "Extract concise, factual research notes grounded in the sources above. "
            "Include source URLs when present and clearly flag any missing facts."
        )
        response = await self._rate_limiter.generate(
            prompt=prompt,
            tier="hands",
            system_instruction=(
                "You are a factual Researcher Worker. Never invent URLs or facts. "
                "Distinguish clearly between sourced facts and gaps."
            ),
            temperature=0.2,
        )
        return response.text.strip()


class SummarizerWorker(BaseWorker):
    """Condenses upstream worker outputs into crisp, structured insights."""

    worker_type = "summarizer"

    async def run(self, ctx: WorkerContext) -> str:
        prompt = (
            f"Overall Goal: {ctx.goal}\n"
            f"Task Title: {ctx.subtask.title}\n"
            f"Instruction: {ctx.subtask.instruction}\n\n"
            f"Inputs to Summarize:\n{ctx.format_dependencies()}\n\n"
            "Produce a concise, structured summary preserving key facts, numbers, and URLs."
        )
        response = await self._rate_limiter.generate(
            prompt=prompt,
            tier="hands",
            system_instruction=(
                "You are a precise Summarizer Worker. Be concise, structured, and faithful to the input."
            ),
            temperature=0.2,
        )
        return response.text.strip()


class WriterWorker(BaseWorker):
    """Drafts clear deliverables based on instructions and prior outputs."""

    worker_type = "writer"

    async def run(self, ctx: WorkerContext) -> str:
        memory_block = (
            f"\nPrior memory context:\n{ctx.memory_context.strip()}\n"
            if ctx.memory_context.strip()
            else ""
        )
        prompt = (
            f"Overall Goal: {ctx.goal}\n"
            f"Task Title: {ctx.subtask.title}\n"
            f"Instruction: {ctx.subtask.instruction}\n"
            f"{memory_block}\n"
            f"Reference Outputs:\n{ctx.format_dependencies()}\n\n"
            "Write a clear, accurate, well-structured response fulfilling this subtask."
        )
        response = await self._rate_limiter.generate(
            prompt=prompt,
            tier="hands",
            system_instruction=(
                "You are a clear, thorough Writer Worker. Reply in the same language as the goal "
                "and remain strictly faithful to provided facts."
            ),
            temperature=0.4,
        )
        return response.text.strip()


def build_default_workers(
    rate_limiter: RateLimitManager,
    search_provider: SearchProvider | None = None,
) -> dict[str, BaseWorker]:
    """Construct the default SAM worker registry."""
    researcher = ResearcherWorker(rate_limiter, search_provider=search_provider)
    summarizer = SummarizerWorker(rate_limiter)
    writer = WriterWorker(rate_limiter)
    return {
        researcher.worker_type: researcher,
        summarizer.worker_type: summarizer,
        writer.worker_type: writer,
    }
