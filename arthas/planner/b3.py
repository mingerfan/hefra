"""Arthas controller for paired full ResNet-20 (HEFRA B3) latency trials."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Callable

from .search import Candidate


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def plan_from_openai(key_file: Path | None = None, model: str = "") -> dict:
    """Ask only a generic scheduling question. No cluster, model or trial data leaves the host."""
    from .llm.base import LLMError, Request
    from .llm.openai_compat import OpenAICompatClient

    key = key_file.read_text(encoding="utf-8-sig").strip() if key_file else None
    if key_file and (not key or any(c.isspace() for c in key)):
        raise ValueError("expected one API key in the key file")
    client = OpenAICompatClient(provider="openai", model=model, api_key=key, timeout=45, max_retries=1)
    request = Request(
        instructions="Choose generic GPU scheduling defaults. Return one JSON object only.",
        input=(
            "For low latency, should one use direct GPU peer transfers where available or stage "
            "through host memory? Should small parameter buffers be coalesced? Give a generic "
            "recommendation as JSON with keys transfer ('direct' or 'host'), coalesce (boolean), "
            "hypothesis (one short sentence in Chinese)."
        ),
        max_output_tokens=360,
    )
    try:
        reply = client.complete(request)
    except LLMError as exc:
        # Avoid printing provider error bodies, which may echo credentials.
        status = re.search(r"\b[45]\d\d\b", str(exc))
        reason = status.group() if status else type(exc).__name__
        raise RuntimeError(f"OpenAI planning failed ({reason})") from None
    answer = json.loads(reply.text)
    if (reply.truncated or not isinstance(answer, dict) or
            set(answer) != {"transfer", "coalesce", "hypothesis"} or
            answer["transfer"] not in ("direct", "host") or
            type(answer["coalesce"]) is not bool or
            not isinstance(answer["hypothesis"], str) or not answer["hypothesis"].strip()):
        raise ValueError("invalid OpenAI decision")
    choice = {"transport": "p2p" if answer["transfer"] == "direct" else "host_staged",
              "pack_slabs": answer["coalesce"], "hypothesis": answer["hypothesis"]}
    return {"provider": "openai", "model": reply.model, "usage": reply.usage.to_dict(),
            "request_digest": request.digest, "reply_digest": reply.digest, "choice": choice}


def candidates(plan: dict, gpus: list[str]) -> list[Candidate]:
    if len(gpus) < 2 or gpus[0] == gpus[1]:
        raise ValueError("two different GPUs are required")
    choice = plan.get("choice") if isinstance(plan, dict) else None
    if (not isinstance(choice, dict) or choice.get("transport") not in ("p2p", "host_staged")
            or type(choice.get("pack_slabs")) is not bool or not isinstance(choice.get("hypothesis"), str)):
        raise ValueError("invalid B3 plan")
    return [Candidate.make(gpus[:n], choice["transport"], {"pack_slabs": choice["pack_slabs"]},
                           stage="b3", hypothesis=choice["hypothesis"]) for n in (1, 2)]


def adaptive(measure: Callable[[], dict]) -> dict:
    """Choose an actual whole-network sample, keeping its other metrics paired."""
    samples = []
    for _ in range(3):
        sample = measure()
        if not sample["passed"]:
            raise ValueError("ResNet-20 numerical validation failed")
        if type(sample["wall_ns"]) is not int or sample["wall_ns"] <= 0:
            raise ValueError("invalid whole-network latency")
        samples.append(sample)
        if len(samples) == 2:
            lo, hi = sorted(s["wall_ns"] for s in samples)
            if 10 * (hi - lo) <= lo:
                break
    order = sorted(range(len(samples)), key=lambda i: samples[i]["wall_ns"])
    selected = order[0 if len(samples) == 2 else 1]
    return {"samples": samples, "relative_delta": (hi - lo) / lo,
            "rule": "min2" if len(samples) == 2 else "median3",
            "selected_index": selected, "latency_ms": samples[selected]["wall_ns"] / 1e6}


def run_pair(client, plan: dict, out: Path) -> dict:
    """A single allocation keeps the first GPU and the host resources fixed."""
    def call(name, directory, label, **kwargs):
        response = client.call(name, kwargs)
        _write(directory / f"{label}.json", {"request": kwargs, **response})
        if not response["ok"]:
            raise RuntimeError(f"{name}: {response['errors'][0]['message']}")
        return response["result"]

    info = call("b3_info", out, "host")
    print(info, flush=True)
    state = {"host": info, "plan": plan, "cases": {}}
    for cand in candidates(plan, info["gpus"]):
        name = f"{len(cand.gpus)}gpu"
        dest = out / name
        dest.mkdir(exist_ok=True)
        print(f"Preparing {cand.label}", flush=True)
        compiled = call("b3_prepare", dest, "compile", gpus=list(cand.gpus),
                        transport=cand.transport, **dict(cand.options))
        index = 0

        def invoke():
            nonlocal index
            label = "warmup" if index == 0 else f"sample-{index}"
            index += 1
            sample = call("b3_invoke", dest, label)
            print(f"{name} {label}: wall {sample['wall_ns']/1e6:.3f} ms, "
                  f"execution {sample['execution_ns']/1e6:.3f} ms, "
                  f"error {sample['max_abs_error']:.2e}, passed={sample['passed']}", flush=True)
            return sample

        if not invoke()["passed"]:
            raise RuntimeError(f"{name}: warmup failed numerical validation")
        result = adaptive(invoke)
        state["cases"][name] = dict(result, compiled=compiled)
        print(f"{name}: {result['rule']} {result['latency_ms']:.3f} ms", flush=True)
        _write(out / "state.json", state)
    one, two = state["cases"]["1gpu"], state["cases"]["2gpu"]
    state["speedup"] = one["latency_ms"] / two["latency_ms"]
    _write(out / "state.json", state)
    return state
