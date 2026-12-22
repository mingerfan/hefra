"""MCP stdio connection to an isolated or remote HEFRA PlanServer."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import os
import shlex
import sys
import subprocess
import threading
from typing import Optional

PROTOCOL_VERSION = "2025-06-18"

#: plan_server error stages -> Arthas failure classes
FAILURE_OF_STAGE = {
    "arguments": "invalid_args",
    "decision": "invalid_args",
    "target": "compile_error",
    "artifact": "compile_error",
    "stage2": "compile_error",
    "runtime": "config_rejected",
    "environment": "not_capable",
    "internal": "not_capable",
    "transport": "transport_unknown",
    # code slots (P3)
    "workspace": "invalid_args",
    "build": "compile_error",
    "verify": "numerical_fail",
}


class PlanServerError(RuntimeError):
    """The connection itself failed (not a tool refusal, which comes back as an envelope)."""


@dataclass
class PlanClient:
    command: list                      # argv that starts ``... -m arthas.plan_server serve``
    cwd: Optional[str] = None
    log: Optional[Path] = None         # where the server's stderr goes
    timeout: float = 3600.0            # per call, seconds
    environment: dict = field(default_factory=dict, repr=False)
    _proc: Optional[subprocess.Popen] = field(default=None, init=False, repr=False)
    _next_id: int = field(default=0, init=False, repr=False)
    _log_file: object = field(default=None, init=False, repr=False)
    server_info: dict = field(default_factory=dict, init=False)

    # -- connection ---------------------------------------------------------

    def start(self) -> dict:
        if self._proc is not None and self._proc.poll() is None:
            return self.server_info
        if self.log is not None:
            Path(self.log).parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log, "a", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        env.update(self.environment)
        self._proc = subprocess.Popen(self.command, cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._log_file or subprocess.DEVNULL, text=True, bufsize=1)
        reply = self._request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                             "clientInfo": {"name": "arthas-hefra", "version": "0.1.0"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.server_info = reply
        return reply

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()
                self._proc.wait()
            if self._proc.stdout:
                self._proc.stdout.close()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    # -- calls ----------------------------------------------------------------

    def list_tools(self) -> list:
        return self._request("tools/list", {})["tools"]

    def call(self, name: str, arguments: dict) -> dict:
        """The tool's envelope ``{"ok", "tool", "result" | "errors"}``.

        A dead connection is reported as an envelope with stage ``transport``
        (Arthas: ``transport_unknown``), so a search can record it and stop
        rather than guess whether the action ran.
        """
        try:
            reply = self._request("tools/call", {"name": name, "arguments": arguments})
            envelope = reply.get("structuredContent")
            if envelope is None:
                envelope = json.loads(reply["content"][0]["text"])
            if not isinstance(envelope, dict) or type(envelope.get("ok")) is not bool:
                raise PlanServerError("missing tool result envelope")
            return envelope
        except (PlanServerError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
            return {"ok": False, "tool": name, "errors": [{"stage": "transport", "type": "PlanServerError",
                                                           "message": str(exc)}]}

    # -- wire -----------------------------------------------------------------

    def _send(self, message: dict) -> None:
        if self._proc is None or self._proc.poll() is not None:
            raise PlanServerError(f"plan_server is not running (exit {None if self._proc is None else self._proc.returncode})")
        try:
            self._proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise PlanServerError(f"cannot write to plan_server: {exc}") from exc

    def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        ident = self._next_id
        self._send({"jsonrpc": "2.0", "id": ident, "method": method, "params": params})
        line = self._readline()
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PlanServerError(f"non-JSON line from plan_server: {line[:200]!r}") from exc
        if not isinstance(message, dict) or not ("result" in message or "error" in message):
            raise PlanServerError("invalid plan_server reply")
        if message.get("id") != ident:
            raise PlanServerError(f"reply id {message.get('id')} does not match request {ident}")
        if "error" in message:
            raise PlanServerError(f"{method}: {message['error'].get('message')}")
        return message["result"]

    def _readline(self) -> str:
        box = {}

        def read():
            box["line"] = self._proc.stdout.readline()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(self.timeout)
        if reader.is_alive():
            raise PlanServerError(f"no reply from plan_server within {self.timeout:.0f} s")
        line = box.get("line", "")
        if not line:
            raise PlanServerError(f"plan_server closed its output (exit {self._proc.poll()}); see {self.log}")
        return line


def local_client(hefra_root: Path, workspace: Path, *, b3: bool = False, environment: Optional[dict] = None,
                 **options) -> PlanClient:
    """A server process in a local hefra checkout (needs its native build for compile/measure).

    ``-P`` keeps the working directory off the child's import path, so the
    source root is named here. The caller's own PYTHONPATH does not reach the child.
    """
    root = str(Path(hefra_root).resolve())
    command = [sys.executable, "-BP", "-m", "arthas.plan_server", *(["--b3"] if b3 else []), "serve"]
    env = dict(environment or {}, PYTHONPATH=root, ARTHAS_PLAN_WORKSPACE=str(workspace), PYTHONDONTWRITEBYTECODE="1")
    return PlanClient(command, cwd=root, environment=env, **options)


def ssh_command(host: str, remote_script: str, *, srun: Optional[str] = None) -> list:
    """Start the server on ``host``; ``srun`` wraps it in a Slurm step (e.g. on SCNet gpu9).

    ``remote_script`` prepares the environment and execs ``python -m arthas.plan_server serve``.
    """
    inner = f"bash {shlex.quote(remote_script)}"
    if srun:
        inner = f"{srun} {inner}"
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=10", host, f"export LC_ALL=C; {inner}"]
