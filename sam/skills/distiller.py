"""Memory-to-Skill distillation: propose draft SKILL.md from repeated episodic patterns."""

from __future__ import annotations

import contextlib
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.skills.learner import slugify_skill_name


def distill_draft_skills(
    db_path: Path,
    *,
    skills_dir: Path | str = Path("skills"),
    min_hits: int = 3,
) -> list[Path]:
    """Create draft SKILL.md files for repeated episodic lessons (0 LLM, never auto-active)."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, pattern, lesson, hit_count
            FROM episodic_lessons
            WHERE hit_count >= ?
            ORDER BY hit_count DESC, updated_at DESC
            LIMIT 5
            """,
            (max(2, min_hits),),
        ).fetchall()

    created: list[Path] = []
    root = Path(skills_dir)
    for row in rows:
        slug = slugify_skill_name(str(row["pattern"]))
        skill_dir = root / slug
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            continue
        desc = scrub_secrets(str(row["pattern"])).replace('"', "'")[:160]
        lesson = scrub_secrets(str(row["lesson"]))[:400]
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(
            "---\n"
            f"name: {slug}\n"
            f'description: "Draft ({row["hit_count"]}x): {desc}"\n'
            "metadata:\n"
            "  status: draft\n"
            f"  source_lesson: {row['id']}\n"
            "---\n\n"
            f"# {slug} (Draft)\n\n"
            f"Distilled from repeated pattern ({row['hit_count']}x):\n\n"
            f"- {lesson}\n",
            encoding="utf-8",
        )
        created.append(skill_file)
    return created
