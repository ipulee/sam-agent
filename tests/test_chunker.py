from __future__ import annotations

import unittest

from sam.memory.chunker import chunk_text, compute_sha256, extract_wikilinks


class TestChunker(unittest.TestCase):
    def test_markdown_chunking_preserves_headings_and_reopens_code_fences(self) -> None:
        code_body = "\n".join(f"val_{i} = {i} * 2" for i in range(40))
        doc = (
            "# Guide\n\n"
            "## Install\n\n"
            f"```python\n{code_body}\n```\n\n"
            "## Usage\n\n"
            + ("Run sam cleanly on Termux. " * 20)
        )
        chunks = chunk_text(doc, max_chars=400, is_markdown=True)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].index, 1)
        self.assertEqual(chunks[-1].total, len(chunks))
        # Fenced Python block split across chunks must reopen with ```python
        fenced_chunks = [c for c in chunks if "```python" in c.text]
        self.assertGreaterEqual(len(fenced_chunks), 2)
        self.assertTrue(any("Usage" in c.heading_path for c in chunks))
        self.assertIn("[Section:", chunks[0].format_with_breadcrumb())

    def test_extract_wikilinks_handles_aliases_headers_and_dedup(self) -> None:
        md = (
            "Uses [[SQLite]] and [[SQLite|SQLite DB]] plus "
            "[[WAL Mode#Durability]] and [[Termux.md]]."
        )
        links = extract_wikilinks(md)
        self.assertEqual(links, ["SQLite", "WAL Mode", "Termux"])

    def test_compute_sha256_is_deterministic(self) -> None:
        self.assertEqual(compute_sha256("hello"), compute_sha256("hello"))
        self.assertNotEqual(compute_sha256("hello"), compute_sha256("world"))


if __name__ == "__main__":
    unittest.main()
