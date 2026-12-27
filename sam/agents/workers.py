"""Modular WorkerAgents executing specialized subtasks on the 'hands' tier."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import httpx

from sam.agents.coder import BuildApprovalCallback, CoderAgent
from sam.core.rate_limiter import QuotaExhaustedError, RateLimitManager
from sam.core.state_manager import SubtaskRecord
from sam.memory.icm_store import ICMStore
from sam.tools.fetcher import PageFetcher, WebPageFetcher
from sam.tools.search import (
    DuckDuckGoHtmlSearchProvider,
    SearchProvider,
    build_concise_query,
)
from sam.tools.workspace import WorkspaceSandbox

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


class CoderWorker(BaseWorker):
    """Executes bounded coding subtasks inside a workspace sandbox via CoderAgent."""

    worker_type = "coder"

    def __init__(
        self,
        rate_limiter: RateLimitManager,
        *,
        workspace: WorkspaceSandbox | None = None,
        workspace_dir: Path | str = Path("workspace"),
        undo_dir: Path | str = Path("data") / "undo",
        icm_store: ICMStore | None = None,
        tier: str = "brain",
        mode: str = "safe",
        max_steps: int = 8,
        auto_approve: bool = False,
        approval_callback: BuildApprovalCallback | None = None,
        notify_enabled: bool = True,
    ) -> None:
        super().__init__(rate_limiter)
        self._workspace = workspace
        self._workspace_dir = Path(workspace_dir)
        self._undo_dir = Path(undo_dir)
        self._icm_store = icm_store
        self._tier = tier
        self._mode = mode
        self._max_steps = max_steps
        self._auto_approve = auto_approve
        self._approval_callback = approval_callback
        self._notify_enabled = notify_enabled

    async def run(self, ctx: WorkerContext) -> str:
        ws = self._workspace or WorkspaceSandbox(
            self._workspace_dir,
            undo_dir=self._undo_dir,
        )
        deps = ctx.format_dependencies()
        dep_section = f"\n\nContext from previous steps:\n{deps}" if deps != "(None)" else ""
        task_prompt = (
            f"Overall Goal: {ctx.goal}\n"
            f"Subtask: {ctx.subtask.title}\n"
            f"Instruction: {ctx.subtask.instruction}{dep_section}"
        )
        coder = CoderAgent(
            rate_limiter=self._rate_limiter,
            workspace=ws,
            icm_store=self._icm_store,
            tier=self._tier,
            max_steps=self._max_steps,
            notify_enabled=self._notify_enabled,
        )
        result = await coder.run(
            task_prompt,
            mode=self._mode,
            auto_approve=self._auto_approve,
            approval_callback=self._approval_callback,
        )
        if result.status == "WAITING_QUOTA":
            raise QuotaExhaustedError(result.error_message or result.summary)

        files_txt = ", ".join(result.modified_files) if result.modified_files else "none"
        compile_txt = ""
        if result.compile_check is not None:
            compile_txt = f"\npy_compile: {'PASS' if result.compile_check.ok else 'FAIL'}"
        undo_txt = f"\nUndo batch: {result.undo_batch_id}" if result.undo_batch_id else ""
        return (
            f"{result.summary}\n\n"
            f"Modified files ({result.mode}): {files_txt}"
            f"{compile_txt}{undo_txt}"
        ).strip()


def build_default_workers(
    rate_limiter: RateLimitManager,
    search_provider: SearchProvider | None = None,
    *,
    workspace_dir: Path | str = Path("workspace"),
    undo_dir: Path | str = Path("data") / "undo",
    icm_store: ICMStore | None = None,
    coder_tier: str = "brain",
    coder_mode: str = "safe",
    coder_max_steps: int = 8,
    coder_auto_approve: bool = False,
    coder_approval_callback: BuildApprovalCallback | None = None,
    notify_enabled: bool = True,
) -> dict[str, BaseWorker]:
    """Construct the default SAM worker registry."""
    researcher = ResearcherWorker(rate_limiter, search_provider=search_provider)
    summarizer = SummarizerWorker(rate_limiter)
    writer = WriterWorker(rate_limiter)
    coder = CoderWorker(
        rate_limiter,
        workspace_dir=workspace_dir,
        undo_dir=undo_dir,
        icm_store=icm_store,
        tier=coder_tier,
        mode=coder_mode,
        max_steps=coder_max_steps,
        auto_approve=coder_auto_approve,
        approval_callback=coder_approval_callback,
        notify_enabled=notify_enabled,
    )
    return {
        researcher.worker_type: researcher,
        summarizer.worker_type: summarizer,
        writer.worker_type: writer,
        coder.worker_type: coder,
    }
