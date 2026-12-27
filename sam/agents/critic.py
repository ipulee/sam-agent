"""CriticAgent: single-call factual verifier and hallucination guard ('hands' tier)."""

from __future__ import annotations

from dataclasses import dataclass

from sam.agents.json_utils import extract_json_object
from sam.core.rate_limiter import RateLimitManager
from sam.memory.curator import extract_urls

CRITIC_SYSTEM_INSTRUCTION = """You are the Critic / Verifier Agent of Sovereign Agentic Memory (SAM).
Your job is to verify a draft final answer against the user's goal and the actual worker evidence
before the answer is stored permanently in long-term memory (ICM).

Output STRICT JSON matching this schema (no markdown commentary):
{
  "approved": true,
  "score": 0.9,
  "issues": [],
  "revised_output": null
}

Rules:
- Check for fabricated facts, invented URLs not present in worker evidence, contradictions, or missed parts of the goal.
- If the draft is accurate and grounded, set "approved": true, "issues": [], and "revised_output": null.
- If there are factual errors, unsupported URLs, or missing required points, set "approved": false, list concise "issues", and provide a corrected "revised_output" grounded strictly in the worker evidence.
- Keep "revised_output" in the same language as the draft.
- Score must be between 0.0 and 1.0.
"""


@dataclass(frozen=True)
class CritiqueResult:
    """Normalized verification outcome from CriticAgent."""

    approved: bool
    score: float
    issues: list[str]
    revised_output: str | None


class CriticAgent:
    """Verifies synthesized outputs before returning to the user and curating into ICM."""

    def __init__(
        self,
        rate_limiter: RateLimitManager,
        *,
        min_score: float = 0.6,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._min_score = max(0.0, min(1.0, float(min_score)))

    async def review(
        self,
        *,
        goal: str,
        draft_output: str,
        worker_evidence: str,
    ) -> CritiqueResult:
        """Review `draft_output` against `worker_evidence` in a single hands-tier call."""
        # Keep evidence compact so Gemma 4's 16K TPM cap stays comfortable.
        # Extract ALL valid URLs BEFORE truncating evidence so Critic never flags real URLs as invented.
        valid_urls = extract_urls(worker_evidence, max_urls=30)
        urls_block = "\n".join(f"- {u}" for u in valid_urls) if valid_urls else "(None)"
        compact_evidence = worker_evidence.strip()[:4500]
        compact_draft = draft_output.strip()[:4500]

        prompt = (
            f"User Goal:\n{goal.strip()}\n\n"
            f"Known Valid URLs (extracted from full worker evidence):\n{urls_block}\n\n"
            f"Worker Evidence:\n{compact_evidence or '(None)'}\n\n"
            f"Draft Final Output:\n{compact_draft}\n\n"
            "Verify grounding, URL accuracy (using Known Valid URLs above), and goal completeness. "
            "Return strict JSON."
        )
        response = await self._rate_limiter.generate(
            prompt=prompt,
            tier="hands",
            system_instruction=CRITIC_SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
        )
        payload = extract_json_object(response.text)

        raw_score = payload.get("score", 0.8)
        try:
            score = round(max(0.0, min(1.0, float(raw_score))), 3)
        except (TypeError, ValueError):
            score = 0.8

        raw_issues = payload.get("issues") or []
        issues = [str(item).strip() for item in raw_issues if str(item).strip()] if isinstance(raw_issues, list) else []

        raw_revised = payload.get("revised_output")
        revised: str | None = None
        if isinstance(raw_revised, str) and raw_revised.strip() and raw_revised.strip().lower() != "null":
            revised = raw_revised.strip()

        approved = bool(payload.get("approved", True)) and score >= self._min_score
        return CritiqueResult(
            approved=approved,
            score=score,
            issues=issues,
            revised_output=revised,
        )
