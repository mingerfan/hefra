"""Bounded DeepSeek worker calls with content-free accounting and safe errors."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


from .paths import REPO

BASELINE = REPO / "DSL/DSL_agent/scripts/baseline"
if BASELINE.is_dir():
    if str(BASELINE) not in sys.path:
        sys.path.insert(0, str(BASELINE))
    from agent_credentials import load_api_key, validate_key
    from deepseek_http_worker import safe_diagnostics
    from generation_protocol import Config
else:
    def validate_key(value: str, name: str = "API_KEY") -> str:
        if not isinstance(value, str):
            raise ValueError(f"Invalid credential {name}")
        cleaned = value.strip()
        if not cleaned or any(ord(ch) < 33 or ord(ch) > 126 for ch in cleaned):
            raise ValueError(f"Invalid credential {name}")
        return cleaned

    def load_api_key(repo_root: Path, *, environ: dict | None = None, provider: str = "deepseek") -> str:
        key_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else f"{provider.upper()}_API_KEY"
        env = os.environ if environ is None else environ
        if env.get(key_name):
            return validate_key(env[key_name], key_name)
        env_file = Path(repo_root) / ".env"
        if env_file.is_file() and not env_file.is_symlink() and env_file.stat().st_size <= 4096:
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                k, sep, v = stripped.partition("=")
                if sep and k.strip() == key_name:
                    val = v.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    if val:
                        return validate_key(val, key_name)
        raise ValueError(f"Missing credential {key_name}")

    def safe_diagnostics(data) -> dict:
        if not isinstance(data, dict):
            return {}
        allowed_keys = ("stage", "error_code", "error_param", "error_hint", "status",
                        "elapsed_seconds", "connect_seconds", "headers_seconds", "body_seconds")
        out = {}
        for k in allowed_keys:
            if k in data and isinstance(data[k], (str, int, float)):
                out[k] = data[k]
        return out

    @dataclass(frozen=True)
    class Config:
        model: str = "deepseek-flash"
        reasoning_effort: str = "none"
        max_tokens: int = 8192
        timeout_seconds: float = 120.0
        stream: bool = False

        def settings(self) -> dict:
            values = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "stream": self.stream,
                "thinking": {"type": "disabled" if self.reasoning_effort == "none" else "enabled"},
            }
            if self.reasoning_effort != "none":
                values["reasoning_effort"] = self.reasoning_effort
            return values


DEFAULT_BUDGET_CALLS = 450


@dataclass(frozen=True)
class ProviderSpec:
    """Declarative specification for an OpenAI-compatible chat completions provider."""

    name: str
    url: str
    api_key_env: str | None
    default_model: str
    supports_json_mode: bool = True
    supports_thinking_field: bool = False
    supports_reasoning_effort: bool = False
    use_max_completion_tokens: bool = False
    allow_empty_key: bool = False


PROVIDERS: dict[str, ProviderSpec] = {
    "deepseek": ProviderSpec(
        name="deepseek",
        url="https://api.deepseek.com/chat/completions",
        api_key_env="DEEPSEEK_API_KEY",
        default_model="deepseek-flash",
        supports_json_mode=True,
        supports_thinking_field=True,
        supports_reasoning_effort=False,
    ),
    "openai": ProviderSpec(
        name="openai",
        url="https://api.openai.com/v1/chat/completions",
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4.1",
        supports_json_mode=True,
        supports_reasoning_effort=True,
        use_max_completion_tokens=False,
    ),
    "openai_reasoning": ProviderSpec(
        name="openai_reasoning",
        url="https://api.openai.com/v1/chat/completions",
        api_key_env="OPENAI_API_KEY",
        default_model="o4-mini",
        supports_json_mode=True,
        supports_reasoning_effort=True,
        use_max_completion_tokens=True,
    ),
    "local_openai": ProviderSpec(
        name="local_openai",
        url="http://127.0.0.1:8000/v1/chat/completions",
        api_key_env="LOCAL_OPENAI_API_KEY",
        default_model="qwen2.5-coder",
        supports_json_mode=True,
        allow_empty_key=True,
    ),
}


def load_provider_api_key(
    provider: str,
    *,
    api_key_env: str | None = None,
    allow_empty: bool = False,
    environ: dict | None = None,
) -> str:
    """Load credentials via approved loaders only; never log or expose values."""
    if provider == "deepseek" and (api_key_env is None or api_key_env == "DEEPSEEK_API_KEY"):
        return load_api_key(REPO, environ=environ, provider="deepseek")
    env = os.environ if environ is None else environ
    key_name = api_key_env or (PROVIDERS[provider].api_key_env if provider in PROVIDERS else None)
    if key_name and env.get(key_name):
        return validate_key(env[key_name], key_name)
    # Check project-root .env for the requested non-DeepSeek key without printing contents.
    env_file = REPO / ".env"
    if key_name and env_file.is_file() and not env_file.is_symlink() and env_file.stat().st_size <= 4096:
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            k, sep, v = stripped.partition("=")
            if sep and k.strip() == key_name:
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if val:
                    return validate_key(val, key_name)
    if allow_empty:
        return ""
    raise ValueError(f"Missing credential {key_name or provider}")


_WORKER_ERRORS = frozenset(("transport_tls_failed", "transport_socket_timeout", "transport_dns_failed",
                            "transport_connection_failed", "transport_remote_disconnected", "transport_incomplete_read"))
_ERRORS = _WORKER_ERRORS | frozenset(("budget_exhausted", "settings_error", "credentials_error", "transport_timeout",
                                     "transport_unavailable", "transport_worker_failed", "invalid_worker_response",
                                     "http_error", "invalid_response", "llm_error"))


class LLMError(Exception):
    def __init__(self, code, diagnostics=None):
        self.code = code if code in _ERRORS else "llm_error"
        self.diagnostics = safe_diagnostics(diagnostics)
        super().__init__(self.code)


@dataclass
class LLMClient:
    budget_path: Path
    model: str = "deepseek-flash"
    reasoning_effort: str = "none"
    max_tokens: int = 16384
    timeout: float = 600
    max_total_calls: int = 300

    def chat(self, messages: list[dict], *, purpose: str) -> dict:
        return self._chat(messages, purpose=purpose, deadline=None)

    def chat_once(self, messages: list[dict], *, purpose: str, deadline: float) -> dict:
        return self._chat(messages, purpose=purpose, deadline=deadline)

    def _chat(self, messages, *, purpose, deadline):
        path = Path(self.budget_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as budget:
            if deadline is None:
                fcntl.flock(budget.fileno(), fcntl.LOCK_EX)
            else:
                while time.monotonic() < deadline:
                    try:
                        fcntl.flock(budget.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(max(0, min(.02, deadline - time.monotonic())))
                else:
                    raise LLMError("transport_timeout")
            budget.seek(0)
            if sum(1 for _ in zip(range(self.max_total_calls), budget)) >= self.max_total_calls:
                raise LLMError("budget_exhausted")
            started = time.monotonic()
            record = dict(ts=datetime.now(timezone.utc).isoformat(), purpose=purpose, model=self.model,
                          status=None, seconds=None, prompt_tokens=None, completion_tokens=None,
                          finish_reason=None, error=None)
            error = None
            diagnostics = {}
            result = None
            try:
                try:
                    body = Config(model=self.model, reasoning_effort=self.reasoning_effort,
                                  max_tokens=self.max_tokens, timeout_seconds=self.timeout).settings()
                    body["messages"] = messages
                except Exception:
                    raise LLMError("settings_error") from None
                try:
                    key = load_api_key(REPO)
                except Exception:
                    raise LLMError("credentials_error") from None
                timeout = self.timeout if deadline is None else min(self.timeout, deadline - time.monotonic())
                if timeout <= 0:
                    raise LLMError("transport_timeout")
                wire = json.dumps(dict(api_key=key, body=body, timeout=timeout,
                                       provider="deepseek", loopback_proxy_port=0), separators=(",", ":")).encode()
                worker = BASELINE / "deepseek_http_worker.py"
                env = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LD_LIBRARY_PATH")
                       if name in os.environ}
                try:
                    completed = subprocess.run([sys.executable, "-I", "-B", str(worker)], input=wire,
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                               timeout=timeout, check=False)
                except subprocess.TimeoutExpired:
                    raise LLMError("transport_timeout") from None
                except OSError:
                    raise LLMError("transport_unavailable") from None
                if len(completed.stderr) <= 8192:
                    for line in completed.stderr.splitlines():
                        if line.startswith(b"DIAG "):
                            try:
                                diagnostics = safe_diagnostics(json.loads(line[5:]))
                            except (ValueError, TypeError):
                                pass
                if completed.returncode != 0:
                    marker = completed.stderr.splitlines()[0] if completed.stderr.splitlines() else b""
                    code = next((item for item in _WORKER_ERRORS if marker == item.encode()), "transport_worker_failed")
                    raise LLMError(code, diagnostics)
                if len(completed.stdout) > 32*1024**2+16:
                    raise LLMError("invalid_worker_response", diagnostics)
                try:
                    status, raw = completed.stdout.split(b"\n", 1)
                    if not re.fullmatch(rb"[1-5][0-9]{2}", status):
                        raise ValueError
                    record["status"] = int(status)
                except (ValueError, TypeError):
                    raise LLMError("invalid_worker_response", diagnostics) from None
                if record["status"] != 200:
                    raise LLMError("http_error", {**diagnostics, "status": record["status"]})
                try:
                    response = json.loads(raw)
                    choice = response["choices"][0]
                    content = choice["message"]["content"]
                    if not isinstance(content, str):
                        raise ValueError
                    usage = {name: value for name, value in response.get("usage", {}).items()
                             if type(value) is int and value >= 0}
                    finish = choice.get("finish_reason")
                    finish = finish if finish in ("stop", "length", "content_filter", "tool_calls", "insufficient_system_resource") else None
                    record.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                                  finish_reason=finish)
                    result = dict(content=content, finish_reason=finish, usage=usage, id=response.get("id"), seconds=None)
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    raise LLMError("invalid_response", diagnostics) from None
            except LLMError as exc:
                error = exc
                record["error"] = exc.code
            finally:
                record["seconds"] = time.monotonic()-started
                budget.seek(0, 2)
                budget.write(json.dumps(record, allow_nan=False)+"\n")
                budget.flush()
            if error is not None:
                raise error
            result["seconds"] = record["seconds"]
            return result


@dataclass
class MultiModelLLMClient:
    """Multi-provider OpenAI-compatible LLM client with isolated worker & hard call budget.

    Supports DeepSeek (deepseek-chat / deepseek-reasoner / deepseek-flash), OpenAI
    (gpt-4.1 / gpt-5 / o3 / o4-mini), and custom OpenAI-compatible endpoints (including
    local vLLM / Ollama servers) while preserving content-free accounting and credentials
    isolation.
    """

    budget_path: Path
    provider: str = "deepseek"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    reasoning_effort: str | None = None
    max_tokens: int = 8192
    temperature: float | None = 0.0
    timeout: float = 300.0
    max_total_calls: int = DEFAULT_BUDGET_CALLS
    json_mode: bool = True
    extra_headers: dict | None = None

    def _spec(self) -> ProviderSpec:
        if self.provider in PROVIDERS:
            base = PROVIDERS[self.provider]
            if self.base_url:
                url = self.base_url.rstrip("/")
                if not url.endswith("/chat/completions"):
                    url = url + "/chat/completions"
                return ProviderSpec(
                    name=base.name,
                    url=url,
                    api_key_env=self.api_key_env or base.api_key_env,
                    default_model=self.model or base.default_model,
                    supports_json_mode=base.supports_json_mode,
                    supports_thinking_field=base.supports_thinking_field,
                    supports_reasoning_effort=base.supports_reasoning_effort,
                    use_max_completion_tokens=base.use_max_completion_tokens,
                    allow_empty_key=base.allow_empty_key,
                )
            return base
        if self.provider == "openai_compatible":
            if not self.base_url:
                raise LLMError("settings_error")
            url = self.base_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url = url + "/chat/completions"
            return ProviderSpec(
                name="openai_compatible",
                url=url,
                api_key_env=self.api_key_env or "OPENAI_API_KEY",
                default_model=self.model or "gpt-4.1",
                supports_json_mode=self.json_mode,
                supports_reasoning_effort=bool(self.reasoning_effort),
                allow_empty_key=url.startswith("http://127.0.0.1") or url.startswith("http://localhost"),
            )
        raise LLMError("settings_error")

    def _build_body(self, messages: list[dict], spec: ProviderSpec) -> dict:
        model_name = self.model or spec.default_model
        if not isinstance(model_name, str) or not model_name.strip():
            raise LLMError("settings_error")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 384000:
            raise LLMError("settings_error")
        body: dict = {"model": model_name, "messages": messages, "stream": False}
        is_reasoning_model = (
            spec.use_max_completion_tokens
            or model_name.startswith(("o1", "o3", "o4"))
            or model_name == "deepseek-reasoner"
        )
        if spec.use_max_completion_tokens or model_name.startswith(("o1", "o3", "o4")):
            body["max_completion_tokens"] = self.max_tokens
        else:
            body["max_tokens"] = self.max_tokens
        if self.json_mode and spec.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.temperature is not None and not is_reasoning_model:
            body["temperature"] = float(self.temperature)
        if self.reasoning_effort and spec.supports_reasoning_effort and self.reasoning_effort != "none":
            body["reasoning_effort"] = self.reasoning_effort
        if spec.supports_thinking_field and model_name.startswith(("deepseek-flash", "deepseek-v4")):
            effort = self.reasoning_effort or "none"
            if effort == "none":
                body["thinking"] = {"type": "disabled"}
            else:
                body["thinking"] = {"type": "enabled"}
                body["reasoning_effort"] = effort
        return body

    def chat(self, messages: list[dict], *, purpose: str) -> dict:
        return self._chat(messages, purpose=purpose, deadline=None)

    def chat_once(self, messages: list[dict], *, purpose: str, deadline: float) -> dict:
        return self._chat(messages, purpose=purpose, deadline=deadline)

    def _chat(self, messages: list[dict], *, purpose: str, deadline: float | None) -> dict:
        path = Path(self.budget_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as budget:
            if deadline is None:
                fcntl.flock(budget.fileno(), fcntl.LOCK_EX)
            else:
                while time.monotonic() < deadline:
                    try:
                        fcntl.flock(budget.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(max(0, min(0.02, deadline - time.monotonic())))
                else:
                    raise LLMError("transport_timeout")
            budget.seek(0)
            if sum(1 for _ in zip(range(self.max_total_calls), budget)) >= self.max_total_calls:
                raise LLMError("budget_exhausted")
            started = time.monotonic()
            spec = self._spec()
            model_name = self.model or spec.default_model
            record = dict(
                ts=datetime.now(timezone.utc).isoformat(),
                purpose=purpose,
                provider=spec.name,
                model=model_name,
                status=None,
                seconds=None,
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason=None,
                error=None,
            )
            error = None
            diagnostics = {}
            result = None
            try:
                body = self._build_body(messages, spec)
                try:
                    key = load_provider_api_key(
                        spec.name,
                        api_key_env=self.api_key_env or spec.api_key_env,
                        allow_empty=spec.allow_empty_key,
                    )
                except Exception:
                    raise LLMError("credentials_error") from None
                timeout = self.timeout if deadline is None else min(self.timeout, deadline - time.monotonic())
                if timeout <= 0:
                    raise LLMError("transport_timeout")
                wire = json.dumps(
                    dict(
                        api_key=key,
                        url=spec.url,
                        body=body,
                        timeout=timeout,
                        extra_headers=self.extra_headers or {},
                    ),
                    separators=(",", ":"),
                ).encode("utf-8")
                worker = Path(__file__).resolve().parent / "tools" / "openai_http_worker.py"
                env = {
                    name: os.environ[name]
                    for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LD_LIBRARY_PATH", "SSL_CERT_FILE")
                    if name in os.environ
                }
                try:
                    completed = subprocess.run(
                        [sys.executable, "-I", "-B", str(worker)],
                        input=wire,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        timeout=timeout + 5.0,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    raise LLMError("transport_timeout") from None
                except OSError:
                    raise LLMError("transport_unavailable") from None
                if len(completed.stderr) <= 8192:
                    for line in completed.stderr.splitlines():
                        if line.startswith(b"DIAG "):
                            try:
                                diagnostics = safe_diagnostics(json.loads(line[5:]))
                            except (ValueError, TypeError):
                                pass
                if completed.returncode != 0:
                    marker = completed.stderr.splitlines()[0] if completed.stderr.splitlines() else b""
                    code = next((item for item in _WORKER_ERRORS if marker == item.encode()), "transport_worker_failed")
                    raise LLMError(code, diagnostics)
                if len(completed.stdout) > 32 * 1024**2 + 16:
                    raise LLMError("invalid_worker_response", diagnostics)
                try:
                    status, raw = completed.stdout.split(b"\n", 1)
                    if not re.fullmatch(rb"[1-5][0-9]{2}", status):
                        raise ValueError
                    record["status"] = int(status)
                except (ValueError, TypeError):
                    raise LLMError("invalid_worker_response", diagnostics) from None
                if record["status"] != 200:
                    raise LLMError("http_error", {**diagnostics, "status": record["status"]})
                try:
                    response = json.loads(raw)
                    choice = response["choices"][0]
                    content = choice["message"]["content"]
                    if not isinstance(content, str):
                        raise ValueError
                    usage = {
                        name: value
                        for name, value in (response.get("usage") or {}).items()
                        if type(value) is int and value >= 0
                    }
                    finish = choice.get("finish_reason")
                    finish = (
                        finish
                        if finish in ("stop", "length", "content_filter", "tool_calls", "insufficient_system_resource")
                        else None
                    )
                    record.update(
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        finish_reason=finish,
                    )
                    result = dict(
                        content=content,
                        finish_reason=finish,
                        usage=usage,
                        id=response.get("id"),
                        provider=spec.name,
                        model=model_name,
                        seconds=None,
                    )
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    raise LLMError("invalid_response", diagnostics) from None
            except LLMError as exc:
                error = exc
                record["error"] = exc.code
            finally:
                record["seconds"] = time.monotonic() - started
                budget.seek(0, 2)
                budget.write(json.dumps(record, allow_nan=False) + "\n")
                budget.flush()
            if error is not None:
                raise error
            result["seconds"] = record["seconds"]
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", required=True)
    args = parser.parse_args()
    root = Path(os.environ["PT_RESULTS"])
    if not root.is_dir():
        raise RuntimeError("PT_RESULTS must exist")
    out = root / ("r7-llm-smoke-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    out.mkdir()
    report = dict(round="R7", complete=False, status=None, error=None)
    try:
        reply = LLMClient(root / "llm_calls.jsonl").chat([
            dict(role="system", content='Reply with JSON {"ok": true}'), dict(role="user", content="ping")], purpose="llm-smoke")
        parsed = json.loads(reply["content"])
        if not isinstance(parsed, dict) or parsed.get("ok") is not True:
            raise ValueError
        report.update(complete=True, status=200, ok=True, usage=reply["usage"], seconds=reply["seconds"],
                      finish_reason=reply["finish_reason"])
    except LLMError as exc:
        report.update(error=exc.code, diagnostics=exc.diagnostics)
    except (ValueError, TypeError):
        report["error"] = "smoke_not_json"
    (out / "REPORT.json").write_text(json.dumps(report, indent=2)+"\n")
    from .registry import append, git_rev, new_run_id

    append(dict(run_id=new_run_id("R7", "none", "llm-smoke"), round="R7", model="none", mode="llm-smoke",
                git_rev=git_rev(), metrics=report, artifacts_dir=str(out), ts=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(report_path=str(out / "REPORT.json"), **report)), flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
