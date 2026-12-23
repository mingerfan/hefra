"""Run with HEFRA's interpreter and source tree. No model API access on the GPU host."""
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import sys
from time import perf_counter_ns
from types import SimpleNamespace


def fixture():
    """Use the full-size B3 model and independent polynomial and ReLU references."""
    import numpy as np
    from benchmarks.resnet20_staged.resnet20_arch import recipe, seeded_resnet20, synthetic_input

    model, act, image = seeded_resnet20(), recipe(degree=3), synthetic_input(0)
    graph = model.compile(16384, act)
    if len(graph) != 7 or image.shape != (3, 32, 32):
        raise ValueError("expected the full B3 fixture")
    reference = {}
    model.direct(image, act, reference.__setitem__)
    outputs = []
    for segment in graph:
        key = "head.fc" if segment.name == "head" else segment.layers[-1].name + ".act2"
        outputs.append(segment.output.pack(reference[key]))
    relu = model.direct(image, lambda x: np.maximum(x, 0.0))
    return graph, graph[0].input.pack(image), outputs, int(np.argmax(relu))


class B3:
    def __init__(self, workspace):
        self.root = workspace / "b3"
        self.root.mkdir(exist_ok=True)
        self.devices = {}
        self.resources = ExitStack()
        self.ready = False

    def info(self, server, args):
        from .tools import ToolError, hefra_revision, visible_gpus
        self.devices = dict(list(visible_gpus().items())[:2])
        if len(self.devices) != 2:
            raise ToolError("environment", "B3 needs two visible SM80 GPUs")
        return {"benchmark": "resnet20_staged", "gpus": list(self.devices),
                "host": socket.gethostname(), "job": os.getenv("SLURM_JOB_ID"),
                "hefra": hefra_revision()["commit"], "slots": 16384, "degree": 3,
                "input_seed": 0, "weights_seed": 20, "test_key_seed": 0, "catalog": "single"}

    def prepare(self, server, args):
        from .decision import HEFRA_ROOT
        from .targets import derive_target
        from .tools import ToolError
        from benchmarks._single_track_driver import prepare_segment

        gpus, transport, pack = args["gpus"], args["transport"], args["pack_slabs"]
        if (len(self.devices) != 2 or gpus not in (list(self.devices)[:1], list(self.devices)) or type(pack) is not bool
                or (transport is not None if len(gpus) == 1 else transport not in ("p2p", "host_staged"))):
            raise ToolError("arguments", "call b3_info first and select a valid GPU, transport and packing")
        self.ready = False
        self.resources.close()
        machine = HEFRA_ROOT / "arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml"
        target = self.root / f"target-{len(gpus)}.toml"
        target.write_text(derive_target(machine, gpus, transport), encoding="utf-8")
        self.args = SimpleNamespace(backend="cuda", catalog="single", seed=0, degree=3, small=False,
                                    warmup=0, cuda_uuids=",".join(self.devices[g] for g in gpus), target=target)
        graph, self.image, self.refs, self.relu_top = fixture()
        self.parts, details = [], []
        for segment in graph:
            print(f"B3 {gpus} preparing {segment.name}", file=sys.stderr, flush=True)
            part = prepare_segment(self.args, self.root / "cache", segment.name, segment, 16384,
                                   segment.depth, workers=12, pack_slabs=pack)
            self.resources.callback(part.client.close)
            if (part.stats["rotation_steps"] != segment.required_rotations()
                    or part.meta["ranks"] != len(gpus) or part.meta["transport"] != (transport or "none")):
                raise RuntimeError(f"{segment.name}: rotation, transport or rank mismatch")
            self.parts.append(part)
            details.append(dict(part.meta, depth=segment.depth, bundle_sha256=part.bundle_sha256.hex(),
                                compile_seconds=part.compile_s, rotations=part.stats["rotation_count"]))
        self.ready = True
        self.iteration = 0
        return {"segments": details, "async_queues": True, "pack_slabs": pack}

    def invoke(self, server, args):
        import numpy as np
        from benchmarks._single_track_driver import invoke_segment

        if not self.ready:
            from .tools import ToolError
            raise ToolError("arguments", "prepare all B3 segments before invoking")
        nonce = self.iteration * len(self.parts)
        self.iteration += 1
        current, traces = self.image, []
        start = perf_counter_ns()
        for i, part in enumerate(self.parts):
            begin = perf_counter_ns()
            ct = part.client.encrypt(current, part.input_basis, part.input_scale, nonce=nonce + i)
            encrypted = perf_counter_ns()
            out, info, _, meta = invoke_segment(self.args, part, ct)
            ran = perf_counter_ns()
            current = np.asarray(part.client.decrypt(out, part.output_basis, part.output_scale, ncomp=part.ncomp_out))
            end = perf_counter_ns()
            traces.append((current, meta, info, encrypted - begin, ran - encrypted, end - ran))
        wall_ns = end - start

        # Diagnostic work stays outside the timed chain. Never replace a segment's output with its reference.
        rows = []
        for ref, (actual, meta, info, enc, call, dec) in zip(self.refs, traces, strict=True):
            error = float(np.max(np.abs(actual - ref)))
            if not np.isfinite(error) or info.rank_count != meta["ranks"]:
                raise RuntimeError(f"{meta['name']}: non-finite error or unexpected device count")
            rows.append(dict(name=meta["name"], ranks=info.rank_count, max_abs_error=error,
                             encrypt_ns=enc, invoke_wall_ns=call, decrypt_ns=dec,
                             execution_ns=info.execution_ns, end_to_end_ns=info.end_to_end_ns,
                             invocation_wall_ns=info.invocation_wall_ns, h2d_bytes=info.h2d_bytes,
                             d2h_bytes=info.d2h_bytes, reserved_vram_bytes=info.reserved_vram_bytes,
                             p2p_bytes=info.collective_p2p_bytes,
                             staged_bytes=info.collective_d2h_bytes + info.collective_h2d_bytes))
        peak = max(r["max_abs_error"] for r in rows)
        top, expected = int(np.argmax(current[:10].real)), int(np.argmax(self.refs[-1][:10].real))
        totals = {k: sum(r[k] for r in rows) for k in ("execution_ns", "end_to_end_ns", "invocation_wall_ns",
                  "encrypt_ns", "decrypt_ns", "invoke_wall_ns", "p2p_bytes", "staged_bytes", "h2d_bytes", "d2h_bytes")}
        return dict(totals, iteration=self.iteration, segments=rows, wall_ns=wall_ns, max_abs_error=peak,
                    logits=current[:10].real.tolist(), ckks_top1=top, poly_top1=expected, relu_top1=self.relu_top,
                    passed=peak < 1e-7 and top == expected)


def register(server):
    """Add the three stateful tools to this server only. The caller owns the returned stack."""
    from .tools import Tool

    b3 = B3(server.workspace)
    params = {"gpus": {"type": "array", "items": {"type": "string"}},
              "transport": {"enum": [None, "p2p", "host_staged"]}, "pack_slabs": {"type": "boolean"}}
    for name, props, handler in (("b3_info", {}, b3.info), ("b3_prepare", params, b3.prepare),
                                 ("b3_invoke", {}, b3.invoke)):
        schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        server.tools[name] = Tool(name, f"Staged ResNet-20: {name}", schema, handler)
    return b3.resources
