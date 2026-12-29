"""Synthesize reusable local SKILL.md files from completed SAM tasks (0 extra API quota)."""

from __future__ import annotations

import re
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets
from sam.core.state_manager import StateManager, TaskStatus
from sam.skills.loader import validate_skill_name


def slugify_skill_name(raw: str, *, fallback: str = "learned-skill") -> str:
    """Convert arbitrary text into a valid Agent Skills lowercase hyphenated name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)[:48].strip("-")
    if cleaned and validate_skill_name(cleaned):
        return cleaned
    return fallback


def learn_skill_from_task(
    db_path: Path,
    task_id: str,
    *,
    name: str | None = None,
    skills_dir: Path | str = Path("skills"),
    overwrite: bool = False,
) -> Path:
    """Generate a valid SKILL.md from a completed task without spending LLM quota."""
    state = StateManager(db_path)
    task = state.get_task(task_id.strip())
    if task is None:
        raise KeyError(f"Task not found: {task_id}")
    if task.status != TaskStatus.COMPLETED:
        raise ValueError(f"Task {task.id} must be COMPLETED before learning (got {task.status.value}).")

    skill_name = slugify_skill_name(name or task.goal)
    if not validate_skill_name(skill_name):
        raise ValueError(f"Invalid skill name: {skill_name}")

    target_dir = Path(skills_dir) / skill_name
    skill_path = target_dir / "SKILL.md"
    if skill_path.exists() and not overwrite:
        raise FileExistsError(f"Skill already exists: {skill_path} (use overwrite/different --name).")

    subtasks = state.list_subtasks(task.id)
    steps_lines = [
        f"{sub.seq}. **{sub.title}** (`{sub.worker_type}`): {scrub_secrets(sub.instruction)}"
        for sub in subtasks
    ]
    steps_block = "\n".join(steps_lines) if steps_lines else "1. Execute the documented workflow carefully."

    summary_desc = scrub_secrets(" ".join((task.plan_summary or task.goal).split()))[:180]
    safe_desc = summary_desc.replace('"', "'")
    safe_goal = scrub_secrets(task.goal.strip())
    safe_output = scrub_secrets((task.final_output or "").strip())[:1600]

    content = (
        "---\n"
        f"name: {skill_name}\n"
        f'description: "{safe_desc}"\n'
        "metadata:\n"
        f"  source_task: {task.id}\n"
        "---\n\n"
        f"# {skill_name}\n\n"
        f"Reusable workflow distilled from completed task `{task.id}`.\n\n"
        f"## Original Goal\n{safe_goal}\n\n"
        f"## Steps\n{steps_block}\n\n"
        f"## Reference Outcome\n{safe_output or '(No final output recorded.)'}\n"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    skill_path.write_text(content, encoding="utf-8")
    return skill_path
