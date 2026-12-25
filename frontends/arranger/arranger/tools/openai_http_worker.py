"""Isolated stdlib OpenAI-compatible HTTP(S) worker; run with python -I -B.

No third-party dependencies, no redirects, default TLS verification enforced for
all remote hosts. Plain HTTP is allowed only for explicit localhost/127.0.0.1
local inference servers (e.g., vLLM / Ollama). Never echoes credentials or free-form
provider error text.
"""

import http.client
import json
import math
import socket
import ssl
import sys
import time
from urllib.parse import urlparse


MAX_REQUEST_BYTES = 2 * 1024**2
MAX_RESPONSE_BYTES = 32 * 1024**2
LOCAL_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))

ERROR_CODES = (
    "invalid_request_error", "rate_limit_error", "insufficient_quota",
    "authentication_error", "permission_error", "model_not_found", "server_error",
)
PARAMS = (
    "model", "max_tokens", "max_completion_tokens", "reasoning_effort",
    "thinking", "response_format", "messages", "stream", "tools", "temperature",
)
HINTS = (
    "max_tokens", "response_format", "rate_limit", "quota", "balance",
    "model", "upstream", "overloaded", "unknown",
)
TLS_REASONS = (
    "UNEXPECTED_EOF_WHILE_READING", "DECRYPTION_FAILED_OR_BAD_RECORD_MAC",
    "SSLV3_ALERT_BAD_RECORD_MAC", "CERTIFICATE_VERIFY_FAILED",
    "TLSV1_ALERT_INTERNAL_ERROR", "WRONG_VERSION_NUMBER", "UNSUPPORTED_PROTOCOL",
)


def _tls_diag(error):
    if not isinstance(error, ssl.SSLError):
        return {}
    kind = (
        "certificate_verification" if isinstance(error, ssl.SSLCertVerificationError)
        else "unexpected_eof" if isinstance(error, ssl.SSLEOFError)
        else "clean_shutdown" if isinstance(error, ssl.SSLZeroReturnError)
        else "protocol_error"
    )
    out = {"tls_error": kind}
    reason = getattr(error, "reason", None)
    if type(reason) is str and reason in TLS_REASONS:
        out["tls_reason"] = reason
    return out


def _safe_error(raw):
    out = {"error_code": "unknown", "error_param": "unknown", "error_hint": "unknown"}
    try:
        data = json.loads(raw)
        err = data.get("error", data)
        if not isinstance(err, dict):
            return out
        for key in ("code", "type"):
            if err.get(key) in ERROR_CODES:
                out["error_code"] = err[key]
        if err.get("param") in PARAMS:
            out["error_param"] = err["param"]
        msg = str(err.get("message", "")).lower()
        for hint in HINTS[:-1]:
            if hint in msg:
                out["error_hint"] = hint
                break
    except (ValueError, TypeError, AttributeError):
        pass
    return out


def _fail(code, diag):
    sys.stderr.buffer.write(f"{code}\nDIAG {json.dumps(diag, separators=(',', ':'))}\n".encode("ascii"))
    sys.stderr.buffer.flush()
    return 1


def _build_ssl_context():
    ctx = ssl.create_default_context()
    # On macOS uv/framework builds, honor standard system trust stores if default has none.
    if ctx.cert_store_stats().get("x509_ca", 0) == 0:
        for candidate in (
            "/etc/ssl/cert.pem",
            "/etc/ssl/certs/ca-certificates.crt",
            "/opt/homebrew/etc/ca-certificates/cert.pem",
        ):
            try:
                ctx.load_verify_locations(cafile=candidate)
                if ctx.cert_store_stats().get("x509_ca", 0) > 0:
                    break
            except OSError:
                continue
    return ctx


def main():
    started = time.monotonic()
    diag = {"stage": "setup"}
    raw_in = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if not raw_in or len(raw_in) > MAX_REQUEST_BYTES:
        return _fail("transport_worker_failed", diag)
    try:
        payload = json.loads(raw_in.decode("utf-8"))
        url = payload["url"]
        body = payload["body"]
        timeout = float(payload["timeout"])
        api_key = payload.get("api_key", "")
        extra_headers = payload.get("extra_headers") or {}
        if not isinstance(url, str) or not isinstance(body, dict) or not (math.isfinite(timeout) and timeout > 0):
            raise ValueError
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return _fail("transport_worker_failed", diag)

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if not host or scheme not in ("https", "http"):
        return _fail("transport_worker_failed", diag)
    if scheme == "http" and host not in LOCAL_HOSTS:
        return _fail("transport_worker_failed", diag)
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    wire_body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "arranger-openai-worker/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for k, v in extra_headers.items():
        if isinstance(k, str) and isinstance(v, str) and k.lower() not in ("authorization", "host", "content-length"):
            headers[k] = v

    conn = None
    try:
        diag["stage"] = "connect"
        t0 = time.monotonic()
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=_build_ssl_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.connect()
        diag["connect_seconds"] = round(time.monotonic() - t0, 4)

        diag["stage"] = "send"
        t1 = time.monotonic()
        conn.request("POST", path, body=wire_body, headers=headers)
        diag["send_seconds"] = round(time.monotonic() - t1, 4)

        diag["stage"] = "headers"
        t2 = time.monotonic()
        response = conn.getresponse()
        diag["headers_seconds"] = round(time.monotonic() - t2, 4)
        diag["status"] = int(response.status)

        diag["stage"] = "body"
        t3 = time.monotonic()
        raw_out = response.read(MAX_RESPONSE_BYTES + 1)
        diag["body_seconds"] = round(time.monotonic() - t3, 4)
        if len(raw_out) > MAX_RESPONSE_BYTES:
            return _fail("invalid_worker_response", diag)
        diag["received_bytes"] = len(raw_out)
        diag["stage"] = "complete"
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        if response.status != 200:
            diag.update(_safe_error(raw_out))
            sys.stderr.buffer.write(f"DIAG {json.dumps(diag, separators=(',', ':'))}\n".encode("ascii"))
            sys.stderr.buffer.flush()
            sys.stdout.buffer.write(f"{response.status}\n".encode("ascii") + b"{}")
            sys.stdout.buffer.flush()
            return 0
        sys.stderr.buffer.write(f"DIAG {json.dumps(diag, separators=(',', ':'))}\n".encode("ascii"))
        sys.stderr.buffer.flush()
        sys.stdout.buffer.write(f"{response.status}\n".encode("ascii") + raw_out)
        sys.stdout.buffer.flush()
        return 0
    except ssl.SSLError as exc:
        diag.update(_tls_diag(exc))
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_tls_failed", diag)
    except socket.timeout:
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_socket_timeout", diag)
    except socket.gaierror:
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_dns_failed", diag)
    except http.client.RemoteDisconnected:
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_remote_disconnected", diag)
    except http.client.IncompleteRead:
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_incomplete_read", diag)
    except (OSError, http.client.HTTPException):
        diag["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return _fail("transport_connection_failed", diag)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
