from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.skills.loader import (
    discover_skills,
    format_active_skills,
    format_skills_catalog,
    list_skill_resources,
    load_skill_body,
    match_skills,
    parse_frontmatter,
    validate_skill_name,
)


def _write_skill(root: Path, folder: str, content: str) -> Path:
    skill_dir = root / folder
    skill_dir.mkdir(parents=True, exist_ok=True)
    path = skill_dir / "SKILL.md"
    path.write_text(content, encoding="utf-8")
    return skill_dir


class TestSkillsLoader(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name) / "skills"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_validate_skill_name_enforces_standard(self) -> None:
        self.assertTrue(validate_skill_name("sqlite-backup"))
        self.assertTrue(validate_skill_name("a"))
        self.assertFalse(validate_skill_name("-leading"))
        self.assertFalse(validate_skill_name("trailing-"))
        self.assertFalse(validate_skill_name("double--hyphen"))
        self.assertFalse(validate_skill_name("UpperCase"))
        self.assertFalse(validate_skill_name("has space"))

    def test_parse_frontmatter_handles_six_fields_and_metadata(self) -> None:
        raw = (
            "---\n"
            "name: sqlite-helper\n"
            'description: "Manage SQLite WAL backups safely."\n'
            "license: MIT\n"
            "compatibility: Python 3.10+\n"
            "allowed-tools: read_file list_files\n"
            "metadata:\n"
            "  author: ipulee\n"
            '  version: "1.0"\n'
            "---\n"
            "\n"
            "# SQLite Helper\n"
            "Use sqlite3.backup() instead of copying WAL files."
        )
        front, body = parse_frontmatter(raw)
        self.assertEqual(front["name"], "sqlite-helper")
        self.assertEqual(front["description"], "Manage SQLite WAL backups safely.")
        self.assertEqual(front["metadata"], {"author": "ipulee", "version": "1.0"})
        self.assertIn("sqlite3.backup()", body)

    def test_discover_skips_invalid_and_keeps_metadata_only(self) -> None:
        _write_skill(
            self.root,
            "sqlite-backup",
            (
                "---\n"
                "name: sqlite-backup\n"
                "description: Backup SQLite WAL databases cleanly.\n"
                "allowed-tools: read_file\n"
                "---\n"
                "Always call sqlite3.backup()."
            ),
        )
        _write_skill(self.root, "bad-skill", "No frontmatter here.")
        _write_skill(
            self.root,
            "Invalid_Name",
            "---\nname: Invalid_Name\ndescription: Should be skipped.\n---\nBody",
        )

        skills = discover_skills([self.root])
        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0].name, "sqlite-backup")
        self.assertEqual(skills[0].allowed_tools, ("read_file",))

        loaded = load_skill_body(skills[0])
        self.assertEqual(loaded.body, "Always call sqlite3.backup().")

    def test_progressive_disclosure_matching_and_zero_token_miss(self) -> None:
        _write_skill(
            self.root,
            "sqlite-backup",
            (
                "---\n"
                "name: sqlite-backup\n"
                "description: Safe online backup for SQLite WAL files.\n"
                "---\n"
                "Step 1: run python -m sam backup."
            ),
        )
        _write_skill(
            self.root,
            "code-review",
            (
                "---\n"
                "name: code-review\n"
                "description: Review Python pull requests for bugs.\n"
                "---\n"
                "Check error handling and tests."
            ),
        )
        skills = discover_skills([self.root])
        self.assertIn("sqlite-backup", format_skills_catalog(skills))

        matched = match_skills("tolong bantu backup sqlite wal", skills)
        self.assertEqual([s.name for s in matched], ["sqlite-backup"])

        active = format_active_skills(skills, "tolong bantu backup sqlite wal")
        self.assertIn('<skill_instructions name="sqlite-backup">', active)
        self.assertIn("python -m sam backup", active)
        self.assertNotIn("Check error handling", active)

        self.assertEqual(format_active_skills(skills, "resep nasi goreng"), "")

    def test_list_skill_resources_lists_optional_dirs(self) -> None:
        sdir = _write_skill(
            self.root,
            "demo-skill",
            "---\nname: demo-skill\ndescription: Demo skill with resources.\n---\nBody",
        )
        (sdir / "references").mkdir()
        (sdir / "references" / "guide.md").write_text("ref", encoding="utf-8")
        (sdir / "scripts").mkdir()
        (sdir / "scripts" / "check.py").write_text("print('hi')", encoding="utf-8")

        meta = discover_skills([self.root])[0]
        res = list_skill_resources(meta)
        self.assertEqual(res, {"references": ["guide.md"], "scripts": ["check.py"]})


if __name__ == "__main__":
    unittest.main()
