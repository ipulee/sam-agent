from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SKILL_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_TOKEN_RE = re.compile(r"[0-9a-zA-Z_-]+")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "dan",
        "yang",
        "di",
        "ke",
        "dari",
        "untuk",
        "dengan",
        "apa",
        "itu",
        "ini",
        "adalah",
        "cara",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "when",
        "use",
        "used",
        "using",
    }
)
_OPTIONAL_DIRS: tuple[str, ...] = ("references", "scripts", "assets")
DEFAULT_SKILL_DIRS: tuple[Path, ...] = (Path("skills"), Path(".sam") / "skills")


@dataclass(frozen=True)
class SkillMeta:
    """Stage-1 metadata loaded from SKILL.md YAML frontmatter."""

    name: str
    description: str
    path: Path
    skill_dir: Path
    license: str = ""
    compatibility: str = ""
    allowed_tools: tuple[str, ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class LoadedSkill:
    """Stage-2 activated skill containing instructions body."""

    meta: SkillMeta
    body: str


def validate_skill_name(name: str) -> bool:
    """Validate Agent Skills name rule: 1-64 chars, lowercase alnum/hyphens, no edge/double hyphens."""
    cleaned = name.strip()
    if not cleaned or "--" in cleaned:
        return False
    return bool(_SKILL_NAME_RE.match(cleaned))


def _strip_quotes(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    return val


def parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Parse minimal YAML frontmatter from SKILL.md without external PyYAML dependency."""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized.strip()

    end_idx = normalized.find("\n---", 4)
    if end_idx == -1:
        return {}, normalized.strip()

    raw_header = normalized[4:end_idx]
    rest = normalized[end_idx + 4 :]
    if rest.startswith("\n"):
        rest = rest[1:]
    body = rest.strip()

    data: dict[str, object] = {}
    nested_key: str | None = None

    for line in raw_header.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        is_indented = line.startswith((" ", "\t"))
        if is_indented and nested_key == "metadata" and ":" in line:
            k, v = line.strip().split(":", 1)
            meta_dict = data.setdefault("metadata", {})
            if isinstance(meta_dict, dict) and k.strip():
                meta_dict[k.strip()] = _strip_quotes(v)
            continue

        nested_key = None
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        clean_key = key.strip().lower()
        clean_val = raw_val.strip()
        if not clean_key:
            continue
        if clean_key == "metadata" and not clean_val:
            data["metadata"] = {}
            nested_key = "metadata"
            continue
        data[clean_key] = _strip_quotes(clean_val)

    return data, body


def _read_skill_meta(skill_file: Path) -> SkillMeta | None:
    try:
        raw = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    front, _ = parse_frontmatter(raw)
    if not front:
        return None

    raw_name = str(front.get("name") or skill_file.parent.name).strip()
    description = str(front.get("description") or "").strip()[:1024]
    if not validate_skill_name(raw_name) or not description:
        return None

    raw_tools = str(front.get("allowed-tools") or "").strip()
    allowed_tools = tuple(t for t in raw_tools.split() if t) if raw_tools else ()

    raw_meta = front.get("metadata")
    meta_pairs: tuple[tuple[str, str], ...] = ()
    if isinstance(raw_meta, dict):
        meta_pairs = tuple((str(k), str(v)) for k, v in raw_meta.items())

    return SkillMeta(
        name=raw_name,
        description=description,
        path=skill_file,
        skill_dir=skill_file.parent,
        license=str(front.get("license") or "").strip(),
        compatibility=str(front.get("compatibility") or "").strip()[:500],
        allowed_tools=allowed_tools,
        metadata=meta_pairs,
    )


def discover_skills(skills_dirs: list[Path] | tuple[Path, ...] | None = None) -> list[SkillMeta]:
    """Scan configured directories for valid <skill>/SKILL.md files (Stage 1: metadata only)."""
    roots = list(skills_dirs) if skills_dirs is not None else list(DEFAULT_SKILL_DIRS)
    found: dict[str, SkillMeta] = {}

    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if not child.is_dir():
                continue
            skill_file = child / "SKILL.md"
            if not skill_file.is_file():
                continue
            meta = _read_skill_meta(skill_file)
            if meta is not None and meta.name not in found:
                found[meta.name] = meta

    return list(found.values())


def load_skill_body(meta: SkillMeta, *, max_chars: int = 12000) -> LoadedSkill:
    """Load the full Markdown body of a skill on demand (Stage 2: activation)."""
    raw = meta.path.read_text(encoding="utf-8", errors="replace")
    _, body = parse_frontmatter(raw)
    if len(body) > max_chars:
        body = body[: max_chars - 3].rstrip() + "..."
    return LoadedSkill(meta=meta, body=body)


def list_skill_resources(meta: SkillMeta) -> dict[str, list[str]]:
    """List optional bundled files under references/, scripts/, and assets/ (never executed)."""
    resources: dict[str, list[str]] = {}
    for folder in _OPTIONAL_DIRS:
        sub = meta.skill_dir / folder
        if not sub.is_dir():
            continue
        try:
            items = sorted(p.name for p in sub.iterdir() if p.is_file())
        except OSError:
            continue
        if items:
            resources[folder] = items
    return resources


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in _STOP_WORDS
    }


def match_skills(
    query: str,
    skills: list[SkillMeta],
    *,
    max_results: int = 2,
) -> list[SkillMeta]:
    """Select the most relevant skills for a query using zero-API-call lexical scoring."""
    if not skills or not query.strip():
        return []
    q_lower = query.lower()
    q_tokens = _tokenize(query)
    scored: list[tuple[int, str, SkillMeta]] = []

    for meta in skills:
        score = 0
        if meta.name in q_lower:
            score += 6
        name_tokens = _tokenize(meta.name.replace("-", " "))
        desc_tokens = _tokenize(meta.description)
        score += len(q_tokens & name_tokens) * 3
        score += len(q_tokens & desc_tokens)
        if score >= 2:
            scored.append((score, meta.name, meta))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[: max(1, max_results)]]


def format_skills_catalog(skills: list[SkillMeta], *, max_chars: int = 1200) -> str:
    """Format compact Stage-1 metadata catalog for low-token awareness."""
    if not skills:
        return ""
    lines = ["Available Skills:"]
    for meta in skills:
        desc = meta.description[:140].rstrip()
        lines.append(f"- {meta.name}: {desc}")
    rendered = "\n".join(lines)
    if len(rendered) > max_chars:
        return rendered[: max_chars - 3].rstrip() + "..."
    return rendered


def format_active_skills(
    skills: list[SkillMeta],
    query: str,
    *,
    max_results: int = 2,
    max_total_chars: int = 3600,
) -> str:
    """Return Stage-2 instructions ONLY for skills matching query (0 tokens if none match)."""
    matched = match_skills(query, skills, max_results=max_results)
    if not matched:
        return ""

    blocks: list[str] = []
    remaining = max_total_chars
    for meta in matched:
        if remaining < 120:
            break
        loaded = load_skill_body(meta, max_chars=max(100, remaining - 80))
        if not loaded.body:
            continue
        block = (
            f'<skill_instructions name="{meta.name}">\n'
            f"{loaded.body}\n"
            "</skill_instructions>"
        )
        blocks.append(block)
        remaining -= len(block) + 2

    return "\n\n".join(blocks)
