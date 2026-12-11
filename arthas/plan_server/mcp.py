"""A minimal MCP server over stdio: initialize, ping, tools/list, tools/call.

JSON-RPC 2.0, one message per line. Only protocol messages go to stdout:
``protected_stdout`` moves file descriptor 1 to stderr first, so output from
tools that hefra runs (nvcc, ptxas) cannot corrupt the stream.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sys

from . import __version__

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "hefra-arthas-plan"
INSTRUCTIONS = ("Planning tools for hefra Stage 2. A decision (target, placement, profile, options) is data; "
                "hefra decides legality. Errors name the refusing stage: decision, target, stage2, environment.")


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


@contextmanager
def protected_stdout():
    """Yield a text stream on the original stdout while fd 1 points at stderr."""
    sys.stdout.flush()
    original = os.dup(1)
    os.dup2(2, 1)
    saved, sys.stdout = sys.stdout, sys.stderr
    stream = os.fdopen(original, "w", encoding="utf-8", buffering=1)
    try:
        yield stream
    finally:
        stream.flush()
        sys.stdout = saved


def handle(server, method: str, params: dict) -> dict:
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__}, "instructions": INSTRUCTIONS}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": server.list_tools()}
    if method == "tools/call":
        name = params.get("name")
        if name not in server.tools:
            raise RpcError(-32602, f"unknown tool: {name!r}")
        envelope = server.call(name, params.get("arguments") or {})
        return {"content": [{"type": "text", "text": json.dumps(envelope, ensure_ascii=False)}],
                "structuredContent": envelope, "isError": not envelope["ok"]}
    raise RpcError(-32601, f"method not found: {method}")


def serve(server, stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin

    def run(out):
        def send(message):
            out.write(json.dumps(message, ensure_ascii=False) + "\n")
            out.flush()

        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"}})
                continue
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}})
                continue
            if "id" not in message:  # notification: initialized, cancelled, ...
                continue
            params = message.get("params") or {}
            try:
                if not isinstance(params, dict):
                    raise RpcError(-32602, "params must be an object")
                send({"jsonrpc": "2.0", "id": message["id"], "result": handle(server, message.get("method"), params)})
            except RpcError as exc:
                send({"jsonrpc": "2.0", "id": message["id"], "error": {"code": exc.code, "message": str(exc)}})

    if stdout is not None:
        run(stdout)
    else:
        with protected_stdout() as out:
            run(out)
