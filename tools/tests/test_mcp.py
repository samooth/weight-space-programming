"""Tests for the stdio MCP wrapper."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.errors import WspError  # noqa: E402
from wsp.io import TensorBundle, save_bundle  # noqa: E402
from wsp.mcp import MCPServer  # noqa: E402


def _initialize(server: MCPServer, msg_id: int = 1) -> dict:
    return server.handle({"jsonrpc": "2.0", "id": msg_id, "method": "initialize", "params": {}})


class MCPTests(unittest.TestCase):
    def test_initialize_and_ping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server = MCPServer([td])
            response = _initialize(server)
            self.assertEqual(response["result"]["serverInfo"]["name"], "wsp-mcp")
            self.assertEqual(response["result"]["protocolVersion"], "2024-11-05")
            self.assertEqual(server.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})

    def test_tools_list_and_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_path = root / "model.npz"
            save_bundle(TensorBundle({"w": np.array([1.0, 2.0], dtype=np.float32)}), bundle_path)
            server = MCPServer([root])

            tools = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
            names = [tool["name"] for tool in tools]
            self.assertIn("list_tensors", names)

            response = server.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "list_tensors", "arguments": {"path": str(bundle_path)}},
                }
            )
            self.assertNotIn("error", response)
            payload = json.loads(response["result"]["content"][0]["text"])
            self.assertEqual(payload["tensor_count"], 1)

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root.parent / "outside.npz"
            server = MCPServer([root / "allowed"])
            response = server.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "list_tensors", "arguments": {"path": str(outside)}},
                }
            )
            self.assertIn("error", response)
            self.assertIn("outside the allowed roots", response["error"]["message"])

    def test_read_only_hides_mutating_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server = MCPServer([td], read_only=True)
            tools = server.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/list"})["result"]["tools"]
            names = [tool["name"] for tool in tools]
            self.assertNotIn("apply_edit", names)
            self.assertIn("list_tensors", names)

    def test_unknown_method_and_tool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server = MCPServer([td])
            self.assertIn("error", server.handle({"jsonrpc": "2.0", "id": 7, "method": "nope"}))
            response = server.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "not_a_tool", "arguments": {}},
                }
            )
            self.assertIn("error", response)

    def test_stdio_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server = MCPServer([td])
            stdin = io.StringIO(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
            )
            stdout = io.StringIO()
            server.serve(stdin=stdin, stdout=stdout)
            lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["result"]["serverInfo"]["name"], "wsp-mcp")

    def test_requires_root(self) -> None:
        with self.assertRaises(WspError):
            MCPServer([])


if __name__ == "__main__":
    unittest.main()