"""Narrowing-only immutable security context for delegated sub-agents and tools."""

from __future__ import annotations

from dataclasses import dataclass

_MODE_RANK: dict[str, int] = {"plan": 0, "safe": 1, "auto-edit": 2}


@dataclass(frozen=True)
class SecurityContext:
    """Immutable permission envelope that child contexts may narrow but never escalate."""

    mode: str = "safe"
    allow_commands: bool = True
    max_steps: int = 8

    def narrow(
        self,
        *,
        mode: str | None = None,
        allow_commands: bool | None = None,
        max_steps: int | None = None,
    ) -> SecurityContext:
        """Return a derived context that is strictly equal or more restrictive."""
        cur_rank = _MODE_RANK.get(self.mode, 1)
        next_mode = self.mode
        if mode is not None:
            req = mode.strip().lower()
            if req in _MODE_RANK and _MODE_RANK[req] < cur_rank:
                next_mode = req

        next_cmds = self.allow_commands
        if allow_commands is False:
            next_cmds = False

        next_steps = self.max_steps
        if max_steps is not None:
            next_steps = max(1, min(self.max_steps, int(max_steps)))

        return SecurityContext(
            mode=next_mode,
            allow_commands=next_cmds,
            max_steps=next_steps,
        )
