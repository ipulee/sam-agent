"""Runtime factory wiring SAM core, agents, and closed-loop ICM memory."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import httpx

from sam.agents.orchestrator import ApprovalCallback, EventCallback, Orchestrator
from sam.config import Settings, load_settings
from typing import Any

from sam.core.gemini_client import GeminiRestClient
from sam.core.openai_compat_client import OpenAICompatClient
from sam.core.rate_limiter import RateLimitManager
from sam.core.state_manager import StateManager
from sam.memory.curator import MemoryCurator
from sam.memory.icm_store import ICMStore
from sam.memory.embedder import EmbeddingClient
from sam.agents.critic import CriticAgent
from sam.tools.search import SearchProvider


@dataclass(frozen=True)
class SAMRuntime:
    """Fully wired SAM runtime bundle."""

    settings: Settings
    client: GeminiRestClient
    rate_limiter: RateLimitManager
    state_manager: StateManager
    icm_store: ICMStore
    memory_curator: MemoryCurator
    embedder: EmbeddingClient | None
    critic: CriticAgent | None
    orchestrator: Orchestrator
    recovery_summary: dict[str, int]


@contextlib.asynccontextmanager
async def build_sam_runtime(
    *,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    search_provider: SearchProvider | None = None,
    approval_callback: ApprovalCallback | None = None,
    on_event: EventCallback | None = None,
    enable_auto_curate: bool = True,
    enable_critic: bool = True,
) -> AsyncIterator[SAMRuntime]:
    """Build and cleanly tear down a closed-loop SAM runtime."""
    cfg = settings or load_settings()
    state_manager = StateManager(cfg.db_path)
    icm_store = ICMStore(cfg.db_path)

    async with contextlib.AsyncExitStack() as stack:
        client = await stack.enter_async_context(
            GeminiRestClient(
                api_key=cfg.gemini_api_key,
                base_url=cfg.gemini_api_base_url,
                timeout_seconds=cfg.http_timeout_seconds,
                transport=transport,
            )
        )
        provider_clients: dict[str, Any] = {}
        for p_cfg in cfg.providers:
            extra_headers = (
                {"X-Title": "sam-agent"}
                if p_cfg.name == "openrouter"
                else None
            )
            p_client = await stack.enter_async_context(
                OpenAICompatClient(
                    provider=p_cfg.name,
                    api_key=p_cfg.api_key,
                    base_url=p_cfg.base_url,
                    timeout_seconds=cfg.http_timeout_seconds,
                    transport=transport,
                    extra_headers=extra_headers,
                )
            )
            provider_clients[p_cfg.name] = p_client

        rate_limiter = RateLimitManager(
            settings=cfg,
            client=client,
            provider_clients=provider_clients,
        )
        embedder = (
            EmbeddingClient(settings=cfg, client=client)
            if (cfg.embedding_enabled and cfg.gemini_api_key)
            else None
        )
        critic = (
            CriticAgent(rate_limiter=rate_limiter, min_score=cfg.critic_min_score)
            if (enable_critic and cfg.critic_enabled)
            else None
        )
        memory_curator = MemoryCurator(
            rate_limiter=rate_limiter,
            store=icm_store,
            embedder=embedder,
        )

        async def memory_context_provider(goal: str) -> str:
            query_vec = (
                await embedder.embed_safe(goal, task_type="RETRIEVAL_QUERY")
                if embedder is not None
                else None
            )
            subgraph = icm_store.retrieve_hybrid_subgraph(
                goal,
                query_vector=query_vec,
                max_hops=2,
            )
            return subgraph.format_for_prompt()

        orchestrator = Orchestrator(
            settings=cfg,
            rate_limiter=rate_limiter,
            state_manager=state_manager,
            search_provider=search_provider,
            approval_callback=approval_callback,
            on_event=on_event,
            memory_context_provider=memory_context_provider,
            memory_curator=memory_curator if enable_auto_curate else None,
            critic=critic,
        )
        recovery_summary = orchestrator.recover_on_startup()

        yield SAMRuntime(
            settings=cfg,
            client=client,
            rate_limiter=rate_limiter,
            state_manager=state_manager,
            icm_store=icm_store,
            memory_curator=memory_curator,
            embedder=embedder,
            critic=critic,
            orchestrator=orchestrator,
            recovery_summary=recovery_summary,
        )
