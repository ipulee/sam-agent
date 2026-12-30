"""Fast 1-call question-answering mode grounded in hybrid ICM memory."""

from __future__ import annotations

from dataclasses import dataclass

from sam.app import SAMRuntime
from sam.skills.loader import discover_skills, format_active_skills

FAST_SYSTEM_INSTRUCTION = """You are Sovereign Agentic Memory (SAM) running in Fast Mode.
Answer the user's question concisely and accurately using the provided ICM memory context when relevant.
If the memory context does not contain enough information, state what is known clearly without inventing URLs or facts.
Reply in the same language as the user's question.
"""


@dataclass(frozen=True)
class FastAnswer:
    """Normalized result returned by Fast Mode."""

    text: str
    model: str
    memory_used: bool
    cached: bool


async def answer_fast(
    runtime: SAMRuntime,
    question: str,
    *,
    chat_history: list[tuple[str, str]] | None = None,
) -> FastAnswer:
    """Answer a question in a single hands-tier call backed by hybrid ICM + short-term chat."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty.")

    query_vec = (
        await runtime.embedder.embed_safe(cleaned, task_type="RETRIEVAL_QUERY")
        if runtime.embedder is not None
        else None
    )
    subgraph = runtime.icm_store.retrieve_hybrid_subgraph(
        cleaned,
        query_vector=query_vec,
        max_hops=2,
    )
    memory_ctx = subgraph.format_for_prompt(max_chars=2400)
    memory_block = (
        f"ICM Memory Context:\n{memory_ctx}\n\n"
        if memory_ctx
        else "ICM Memory Context:\n(No matching memory stored yet.)\n\n"
    )
    skill_ctx = format_active_skills(discover_skills(), cleaned, max_total_chars=2400)
    skill_block = f"{skill_ctx}\n\n" if skill_ctx else ""
    history_block = ""
    if chat_history:
        recent = chat_history[-4:]
        turns = [f"User: {u}\nAssistant: {a}" for u, a in recent]
        joined = "\n".join(turns)[-1200:]
        history_block = f"Recent Conversation:\n{joined}\n\n"
    prompt = f"{memory_block}{skill_block}{history_block}User Question:\n{cleaned}"
    response = await runtime.rate_limiter.generate(
        prompt=prompt,
        tier="hands",
        system_instruction=FAST_SYSTEM_INSTRUCTION,
        temperature=0.2,
    )
    return FastAnswer(
        text=response.text.strip(),
        model=response.model,
        memory_used=bool(memory_ctx),
        cached=response.cached,
    )
