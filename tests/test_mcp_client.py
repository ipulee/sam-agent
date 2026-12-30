from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from sam.mcp.client import MCPStdioClient, _sanitized_mcp_env, sieve_mcp_output


class TestMCPStdioClient(unittest.IsolatedAsyncioTestCase):
    def test_sieve_mcp_output_scrubs_truncates_and_wraps(self) -> None:
        raw = "key=gsk_1234567890abcdefghijklmno " + ("x" * 1000)
        res = sieve_mcp_output("demo_tool", raw, max_chars=250)
        self.assertTrue(res.truncated)
        self.assertFalse(res.is_error)
        self.assertIn('<untrusted_data source="mcp:demo_tool">', res.text)
        self.assertIn("[REDACTED_GROQ_KEY]", res.text)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", res.text)
        self.assertIn("[output truncated]", res.text)

    async def test_round_trip_against_sam_mcp_serve_over_stdio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "mcp_rt.db"
            cmd = [sys.executable, "-m", "sam", "mcp", "serve"]
            async with MCPStdioClient(
                cmd,
                extra_env={"SAM_DB_PATH": str(db_path)},
                timeout_seconds=10.0,
            ) as client:
                info = await client.initialize()
                self.assertEqual(info["serverInfo"]["name"], "sam-agent")

                tools = await client.list_tools()
                tool_names = {t.name for t in tools}
                self.assertIn("icm_search", tool_names)
                self.assertIn("icm_remember", tool_names)

                rem = await client.call_tool(
                    "icm_remember",
                    {
                        "topic": "MCP Client",
                        "content": "SAM talks stdio JSON-RPC cleanly.",
                    },
                )
                self.assertFalse(rem.is_error)
                self.assertIn('<untrusted_data source="mcp:icm_remember">', rem.text)

                srch = await client.call_tool("icm_search", {"query": "MCP Client"})
                self.assertFalse(srch.is_error)
                self.assertIn("SAM talks stdio JSON-RPC cleanly.", srch.text)

                stats = await client.call_tool("icm_stats")
                self.assertIn('"knowledge_items": 1', stats.text)

    async def test_invalid_command_raises_cleanly(self) -> None:
        client = MCPStdioClient(["nonexistent_sam_mcp_binary_xyz"])
        with self.assertRaises(OSError):
            await client.start()

    def test_sanitized_mcp_env_filters_extra_env_secrets(self) -> None:
        env = _sanitized_mcp_env(
            {
                "PYTHONPATH": "/custom/syn-os",
                "OPENAI_API_KEY": "sk-should-be-dropped",
                "GITHUB_TOKEN": "ghp-should-be-dropped",
                "MY_PRIVATE_KEY": "pem-should-be-dropped",
            }
        )
        self.assertEqual(env.get("PYTHONPATH"), "/custom/syn-os")
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("MY_PRIVATE_KEY", env)


if __name__ == "__main__":
    unittest.main()
