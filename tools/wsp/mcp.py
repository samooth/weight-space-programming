"""Minimal MCP (Model Context Protocol) stdio server for WSP tools.

Implements the JSON-RPC methods used by MCP clients:
``initialize``, ``tools/list``, ``tools/call`` and ``ping``.

The server is deliberately small and secure by default::

  * stdio only (no network listener);
  * every path argument must resolve under an allowlisted root;
  * ``--read-only`` removes mutating tools;
  * no user code is executed and no model is downloaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .errors import WspError

PROTOCOL_VERSION = "2024-11-05"
MUTATING_TOOLS = {"apply_edit", "merge_models", "graft_tensors", "write_html_report"}
PATH_ARGUMENTS = {"path", "base", "edited", "model", "out", "manifest"}


def _load_tool_schemas() -> List[Dict[str, Any]]:
    path = Path(__file__).resolve().parent.parent / "llm" / "tool_schemas.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WspError(f"could not read tool schemas: {exc}") from exc
    return raw if isinstance(raw, list) else []


class MCPServer:
    """A line-delimited JSON-RPC MCP server exposing the WSP adapter."""

    def __init__(
        self,
        allowed_roots: Sequence[Path | str],
        *,
        read_only: bool = False,
        allow_any: bool = False,
    ) -> None:
        self.roots = [Path(root).expanduser().resolve() for root in allowed_roots]
        if not self.roots and not allow_any:
            raise WspError("at least one --allow-root is required (or pass allow_any=True)")
        self.read_only = bool(read_only)
        self.tool_functions = self._load_functions()
        self.schemas = [
            schema for schema in _load_tool_schemas() if self._is_allowed(schema.get("function", {}).get("name"))
        ]

    @staticmethod
    def _load_functions() -> Dict[str, Any]:
        try:
            from llm.wsp_tools import TOOL_FUNCTIONS
        except ImportError:
            # Allow running as ``python -m wsp.mcp`` from tools/.
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llm"))
            from wsp_tools import TOOL_FUNCTIONS  # type: ignore

        return dict(TOOL_FUNCTIONS)

    def _is_allowed(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        if self.read_only and name in MUTATING_TOOLS:
            return False
        return name in self.tool_functions

    def _check_paths(self, arguments: Dict[str, Any]) -> None:
        if not self.roots:
            return
        for key, value in arguments.items():
            if key not in PATH_ARGUMENTS or not isinstance(value, str) or not value:
                continue
            candidate = Path(value).expanduser().resolve()
            if any(candidate == root or root in candidate.parents for root in self.roots):
                continue
            # Output paths may point to a file that does not exist yet; still
            # require its parent directory to be inside an allowed root.
            if key in {"out", "manifest"} and any(
                candidate.parent == root or root in candidate.parent.parents for root in self.roots
            ):
                continue
            raise WspError(f"path {value!r} is outside the allowed roots")

    def _tools_list(self) -> Dict[str, Any]:
        tools = []
        for schema in self.schemas:
            function = schema.get("function", {})
            tools.append(
                {
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "inputSchema": function.get("parameters", {"type": "object"}),
                }
            )
        return {"tools": tools}

    def _call_tool(self, name: Any, arguments: Any) -> Dict[str, Any]:
        if not isinstance(name, str) or not self._is_allowed(name):
            raise WspError(f"unknown or disallowed tool: {name!r}")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise WspError("tool arguments must be an object")
        self._check_paths(arguments)
        result = self.tool_functions[name](**arguments)
        text = json.dumps(result, ensure_ascii=False, default=str, indent=2)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def handle(self, message: Any) -> Optional[Dict[str, Any]]:
        """Handle one JSON-RPC message, returning a response (or None)."""

        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(None, -32600, "invalid JSON-RPC request")
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        if method == "notifications/initialized" or method == "notifications/cancelled":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "wsp-mcp", "version": __version__},
            }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": self._tools_list()}
        if method == "tools/call":
            try:
                if not isinstance(params, dict):
                    raise WspError("params must be an object")
                result = self._call_tool(params.get("name"), params.get("arguments"))
                return {"jsonrpc": "2.0", "id": msg_id, "result": result}
            except (WspError, TypeError) as exc:
                # Tool errors are reported as JSON-RPC errors so clients can
                # distinguish them from a successful tool call.
                return self._error(msg_id, -32000, str(exc))
        return self._error(msg_id, -32601, f"method not found: {method}")

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": code, "message": message},
        }

    def serve(self, stdin: Any = None, stdout: Any = None) -> None:
        """Serve line-delimited JSON-RPC over stdio until EOF."""

        stdin = stdin if stdin is not None else sys.stdin
        stdout = stdout if stdout is not None else sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response = self._error(None, -32700, "parse error")
            else:
                response = self.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()


def serve_stdio(
    allowed_roots: Sequence[Path | str],
    *,
    read_only: bool = False,
    allow_any: bool = False,
) -> None:
    """Convenience entry point used by the CLI."""

    MCPServer(allowed_roots, read_only=read_only, allow_any=allow_any).serve()