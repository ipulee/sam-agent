from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from sam.mcp.server import ICMMcpServer, SUPPORTED_PROTOCOL_VERSIONS


class TestICMMcpServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "mcp.db"
        self.server = ICMMcpServer(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_initialize_negotiates_version_and_notifications_are_silent(self) -> None:
        init_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        resp = self.server.handle_message(init_req)
        assert resp is not None
        self.assertEqual(resp["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(resp["result"]["serverInfo"]["name"], "sam-agent")
        self.assertIn("<icm_memory_data>", resp["result"]["instructions"])

        fallback_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"},
            }
        )
        fallback_resp = self.server.handle_message(fallback_req)
        assert fallback_resp is not None
        self.assertEqual(fallback_resp["result"]["protocolVersion"], SUPPORTED_PROTOCOL_VERSIONS[0])

        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(self.server.handle_message(notif))

    def test_ping_and_tools_list(self) -> None:
        ping = self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}))
        assert ping is not None
        self.assertEqual(ping["result"], {})

        tools_resp = self.server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"})
        )
        assert tools_resp is not None
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {"icm_search", "icm_remember", "icm_list_entities", "icm_stats", "icm_forget"},
        )

    def test_remember_search_wraps_data_and_scrubs_secrets(self) -> None:
        remember = self.server.handle_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "icm_remember",
                        "arguments": {
                            "topic": "SQLite WAL",
                            "content": "Safe online backup; key=gsk_1234567890abcdefghijklmno",
                            "source_urls": ["https://sqlite.org/wal.html"],
                            "entities": [
                                {"name": "SAM", "type": "project", "description": "Portable agent"},
                                {"name": "SQLite", "type": "tool", "description": "WAL database"},
                            ],
                            "relations": [
                                {
                                    "source": "SAM",
                                    "relation": "USES",
                                    "target": "SQLite",
                                    "evidence": "durable memory",
                                }
                            ],
                        },
                    },
                }
            )
        )
        assert remember is not None
        self.assertFalse(remember["result"]["isError"])
        summary = json.loads(remember["result"]["content"][0]["text"])
        self.assertEqual(summary["entities_upserted"], 2)
        self.assertEqual(summary["relations_upserted"], 1)

        search = self.server.handle_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "icm_search", "arguments": {"query": "SQLite"}},
                }
            )
        )
        assert search is not None
        text = search["result"]["content"][0]["text"]
        self.assertIn("<icm_memory_data>", text)
        self.assertIn("[SAM] --(USES)--> [SQLite]", text)
        self.assertIn("[REDACTED_GROQ_KEY]", text)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", text)

    def test_stats_list_entities_and_forget(self) -> None:
        self.server.call_tool(
            "icm_remember",
            {"entities": [{"name": "Termux", "type": "platform", "description": "Android shell"}]},
        )
        stats_resp = self.server.call_tool("icm_stats")
        stats = json.loads(stats_resp["content"][0]["text"])
        self.assertEqual(stats["entities"], 1)

        list_resp = self.server.call_tool("icm_list_entities", {"limit": 10})
        listed = json.loads(list_resp["content"][0]["text"])
        self.assertEqual(listed["entities"][0]["name"], "Termux")

        forget_ok = self.server.call_tool("icm_forget", {"target": "Termux"})
        self.assertFalse(forget_ok["isError"])

        forget_miss = self.server.call_tool("icm_forget", {"target": "Termux"})
        self.assertTrue(forget_miss["isError"])

    def test_parse_error_and_unknown_method(self) -> None:
        bad = self.server.handle_message("{not valid json")
        assert bad is not None
        self.assertEqual(bad["error"]["code"], -32700)

        unknown = self.server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 99, "method": "resources/list"})
        )
        assert unknown is not None
        self.assertEqual(unknown["error"]["code"], -32601)

    def test_serve_stream_round_trip(self) -> None:
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        ]
        in_buf = io.StringIO("\n".join(lines) + "\n")
        out_buf = io.StringIO()
        rc = self.server.serve_stream(in_buf, out_buf)
        self.assertEqual(rc, 0)
        outputs = [json.loads(line) for line in out_buf.getvalue().splitlines()]
        self.assertEqual([o["id"] for o in outputs], [1, 2])


if __name__ == "__main__":
    unittest.main()
