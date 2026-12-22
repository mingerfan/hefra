"""Build and check the Phase 1C non-bootstrap A800 batch locally.

Run from frontends/arranger with PYTHONPATH set to that directory. Only
--live-api enables the ledger-backed DeepSeek client. No GPU is required.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from arranger.analyzer import calibrate
from arranger.crypto_params import get_crypto_profile
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.dsl.typecheck import check
from arranger.fast_pipeline import FastBatchedMockBackend
from arranger.intake import import_module
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.models.info import ModelInfo
from arranger.param_search import adapt_program_header, search_crypto_params
from arranger.planners import agent_tools, rule
from arranger.planners.agent import run_agent
from hefra_arranger_bridge import evaluate_exported_module, export_ptdsl_program
from scripts import export_p2b_real_bert_l0 as bert


HEFRA_NON_BOOT_128BIT = ("hefra_n15_single_128bit", "hefra_n16_single_128bit")
TARGET = get_crypto_profile("hefra_n16_single_128bit")
EXTRA_DEPTH = 1
CALIBRATION, HELDOUT, CONFIRM = 64, 12, 8
L0, L1 = "c04_rmsnorm_swiglu_l0", "c04_rmsnorm_swiglu_l1"
BERT = "c08_bert_l0_ffn_geglu_slice"


class GatedFFN(nn.Module):
    def __init__(self, *, geglu=False, width=32, hidden=128):
        super().__init__()
        self.w_gate = nn.Linear(width, hidden)
        self.w_up = nn.Linear(width, hidden)
        self.w_down = nn.Linear(hidden, width)
        self.geglu = geglu

    def forward(self, x):
        gate = self.w_gate(x)
        gate = F.gelu(gate, approximate="tanh") if self.geglu else F.silu(gate)
        return self.w_down(gate * self.w_up(x))


class PreLNResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 128)
        self.fc2 = nn.Linear(128, 32)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class RMSResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(32, eps=1e-6)
        self.ffn = GatedFFN()

    def forward(self, x):
        return x + self.ffn(self.norm(x))


class WideAndDeep(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_w = nn.Linear(32, 16)
        self.fc1 = nn.Linear(32, 16)
        self.fc_d = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc1(x)
        return self.fc_w(x) + self.fc_d(F.relu(h)) + h*h


class MobileNetDW(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw = nn.Conv2d(4, 4, 3, padding=1, groups=4)
        self.pw = nn.Conv2d(4, 8, 1)

    def forward(self, x):
        y = self.pw(F.hardswish(self.dw(x)))
        return F.adaptive_avg_pool2d(y, 1).flatten(1)


class BasicBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 4)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)
        for bn in (self.bn1, self.bn2):
            bn.running_mean.copy_(torch.linspace(-0.1, 0.1, 4))
            bn.running_var.copy_(torch.linspace(0.8, 1.2, 4))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(x + self.bn2(self.conv2(y)))
        return self.fc(F.adaptive_avg_pool2d(y, 1).flatten(1))


@dataclass
class Case:
    name: str
    model: nn.Module
    calibration: np.ndarray
    heldout: np.ndarray
    confirm: np.ndarray
    provenance: dict


def _synthetic(seed, shape):
    return tuple(np.random.default_rng([seed, part]).uniform(-1., 1., (n, *shape))
                 for part, n in enumerate((CALIBRATION, HELDOUT, CONFIRM)))


def _bert_slice():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(108)
        model = GatedFFN(geglu=True, width=64, hidden=64).double().eval()
    paths = ("split_manifest.json", "pt_agent/bert_base_layer0_weights.npz",
             "samples/calibration.npz", "samples/heldout.npz")
    if not all((bert.CACHE / p).is_file() for p in paths):
        return Case(BERT, model, *_synthetic(108, (64,)),
                    dict(pretrained_cached=False, source="deterministic_fallback", weight_seed=108, input_seed=108))

    # The P2B reader checks the model ID, both train ranges and zero restricted
    # sample reads before opening the two allowed archives.
    audit, w, (cal, held) = bert._read_cache()
    # BERT has a single intermediate dense layer. Split two disjoint row
    # ranges to form a GEGLU variant, keeping the matching output columns.
    with torch.no_grad():
        for layer, weight, bias in (
            (model.w_gate, w["w1"][:64, :64], w["b1"][:64]),
            (model.w_up, w["w1"][64:128, :64], w["b1"][64:128]),
            (model.w_down, w["w2"][:64, :64], w["b2"][:64]),
        ):
            layer.weight.copy_(torch.from_numpy(weight))
            layer.bias.copy_(torch.from_numpy(bias))

    def cls_inputs(split, n):
        x, mask = split
        return np.concatenate([
            bert._attention(x[i:min(i+8, n)].astype(np.float64), mask[i:min(i+8, n)], w)[:, 0, :64]
            for i in range(0, n, 8)
        ])

    inputs = cls_inputs(held, HELDOUT + CONFIRM)
    source = dict(audit, pretrained_cached=True, source="bert_l0_post_attention_cls[:64]",
                  gate_rows=[0, 64], up_rows=[64, 128], down_columns=[0, 64],
                  calibration=f"train[0:{CALIBRATION}]", heldout=f"train[256:{256+HELDOUT}]",
                  confirmation=f"train[{256+HELDOUT}:{256+HELDOUT+CONFIRM}]")
    return Case(BERT, model, cls_inputs(cal, CALIBRATION), inputs[:HELDOUT], inputs[HELDOUT:], source)


def cases():
    factories = (
        ("c01_swiglu_ffn", GatedFFN), ("c02_geglu_ffn", lambda: GatedFFN(geglu=True)),
        ("c03_preln_resmlp", PreLNResidual), (L0, RMSResidual), (L1, RMSResidual),
        ("c05_wide_and_deep_poly", WideAndDeep), ("c06_mobilenet_dw_hardswish", MobileNetDW),
        ("c07_resnet18_basic_block", BasicBlock),
    )
    for seed, (name, make) in enumerate(factories, 100):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = make().double().eval()
        if name == L1:
            # A true second layer sees the first layer's outputs on the same
            # three partitions, never a repeated set of layer-zero inputs.
            with torch.no_grad():
                data = tuple(first_layer.model(torch.from_numpy(x)).numpy()
                             for x in (first_layer.calibration, first_layer.heldout, first_layer.confirm))
            source = dict(source=L0, weight_seed=seed)
        else:
            shape = (4, 8, 8) if isinstance(model, (MobileNetDW, BasicBlock)) else (32,)
            data = _synthetic(seed, shape)
            source = dict(source="synthetic", weight_seed=seed, input_seed=seed)
        case = Case(name, model, *data, source)
        if name == L0:
            first_layer = case
        yield case
    yield _bert_slice()


class _Samples:
    """Only the supplied partitions are addressable by the Agent."""

    def __init__(self, case, input_name):
        self.input_name = input_name
        self.parts = {"heldout": case.heldout, "confirm": case.confirm}

    def get(self, split, n=None):
        return {self.input_name: self.parts[split][:n]}, None


def _rule_source(case, graph, stats):
    degree = {BasicBlock: 255, PreLNResidual: 63, RMSResidual: 63}.get(type(case.model), 31)
    plan = parse(rule.plan(graph, stats, slots=TARGET.slots, deg=degree, margin=1.5))
    if isinstance(case.model, WideAndDeep):
        # A single ReLU has enough depth for a composite approximation.
        act, = [op for op in plan.ops if op.kind == "act"]
        bound = max(map(abs, act.attrs["domain"]))
        act.attrs.update(method="composite", degrees=(15, 15, 15, 15), eps=0.001,
                         deg=None, domain=(-bound, bound))
    return print_program(adapt_program_header(plan, TARGET))


class _PlannerClient:
    def __init__(self, case, graph, stats, api):
        self.case, self.graph, self.stats, self.api = case, graph, stats, api
        self.calls = 0

    def chat(self, messages, *, purpose):
        self.calls += 1
        source = _rule_source(self.case, self.graph, self.stats)
        if self.api is None:
            return dict(content=json.dumps({"program": source}), seconds=0., usage={})
        # No input samples, weight arrays or confirmation results in the prompt.
        request = json.loads(messages[1]["content"])
        request["target"].update(profile=TARGET.name, slots=TARGET.slots, bootstraps=0,
                                 max_depth=TARGET.max_mult_depth)
        request["starting_program"] = source
        request["task"] = ("Return the complete PT-DSL program in JSON for this Hefra batch. "
                           "Keep the starting program's header and weight roles. Preserve its "
                           "approximation domains and degrees unless feedback requires correction.")
        prompt = [messages[0], dict(role="user", content=json.dumps(request)), *messages[2:]]
        return self.api.chat(prompt, purpose=f"phase1c:{self.case.name}:{purpose}")


def _plan(case, graph, stats, work, api, max_iters):
    key, = graph.inputs
    info = ModelInfo(source={}, graph=graph, input_handling={}, inputs=[dict(name=key, shape=graph.tensors[key].shape)],
                     sequence=None, task="classification", metric="classification_top1",
                     threshold={"agreement_pct": 100.}, split={"kind": "phase1c"})
    info.describe_layouts(TARGET.slots)
    ctx = agent_tools.build_context(info, stats, n_val=len(case.heldout), samples=_Samples(case, key))
    ctx.prompt_version = "r8-v8"
    ctx.slots, ctx.crypto_profile = TARGET.slots, TARGET.name
    client = _PlannerClient(case, graph, stats, api)
    cache = work / "warm_start_cache.json" if case.name in (L0, L1) else None
    started = perf_counter()
    # Do not spend a live call on the second layer, even on a cache miss.
    iterations = (0 if case.name == L1 else max_iters) if api else 1
    result = run_agent(ctx, client, tuner=False, max_iters=iterations,
                       trace_path=work/case.name/"trace.jsonl", warm_start_cache=cache,
                       warm_start_early_exit=True)
    seconds = perf_counter() - started
    if result["status"] != "feasible" or result["confirm"]["selected"] is None:
        raise ValueError(f"{case.name}: Agent {result['status']}, {result['error']}, "
                         f"history={result['history']}, confirm={result['confirm']['evals']}")
    if result["llm_calls"] != client.calls:
        raise ValueError(f"{case.name}: inconsistent client accounting")
    hit = result.get("warm_start_hit", False)
    if case.name == L0 and (hit or not cache.is_file() or not client.calls):
        raise ValueError("C04 must start cold and write the confirmed cache")
    if case.name == L1 and (not hit or result["origin"] != "warm_start" or client.calls):
        raise ValueError("C04b must reuse the confirmed C04 program without a client call")
    record = dict(client="deepseek-flash" if api else "dummy", llm_calls=client.calls,
                  api_calls=client.calls if api else 0, seconds=seconds, warm_start_hit=hit,
                  origin="warm_start" if hit else "deepseek-flash" if api else "rule.plan",
                  confirm_passed=result["confirm"]["evals"][-1]["passed"],
                  confirm_max_u=result["confirm"]["evals"][-1]["max_u"])
    return result["best_program"], record


def single_pass(source):
    """Check the exported SSA using Stage 1's eligibility scan and *one* reverse pass."""
    function, = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    linear = {"add", "sub", "neg", "rotate", "conjugate"}
    uses, ops, eligible, roots = defaultdict(list), [], set(), set()
    for stmt in function.body:
        if isinstance(stmt, ast.Return):
            for ref in ast.walk(stmt.value):
                if isinstance(ref, ast.Name):
                    uses[ref.id].append(("return", None))
            continue
        out = stmt.targets[0].id
        op = stmt.value.func.attr
        args = tuple(v.id for v in stmt.value.args if isinstance(v, ast.Name))
        ops.append((op, out, args))
        for v in args:
            uses[v].append((op, out))
        if op == "rescale_next":
            roots.add(args[0])
        if op in ("mul_plain", "relin") or (op in linear and eligible.issuperset(args)):
            eligible.add(out)

    marked = roots.copy()

    def closed(v):
        return all(kind == "rescale_next" or dst in marked for kind, dst in uses[v])

    for op, out, args in reversed(ops):
        if op in linear and out in marked and out in eligible and all(map(closed, args)):
            marked.update(args)
    broken = sum(v not in eligible or not closed(v) for v in marked)
    broken += sum(op in linear and out in marked and not marked.issuperset(args) for op, out, args in ops)
    deferred = sum(op == "mul_plain" and out in marked for op, out, args in ops)
    return dict(roots=len(roots), deferred=deferred, broken=broken)


def _max_error(actual, ref, *, atol=1e-12, rtol=1e-12):
    if actual.shape != ref.shape or not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise ValueError("Non-finite output or incorrect shape")
    delta = np.abs(actual-ref)
    if not np.all(delta <= atol + rtol*np.abs(ref)):
        raise ValueError(f"Output outside tolerance {atol} + {rtol}*abs(ref), max error {delta.max()}")
    return float(delta.max())


def _mock(program, weights, packed, mode):
    backend = FastBatchedMockBackend(program.header.slots, batch=len(packed[0]))
    try:
        backend.bind(packed)
        _, layouts = lower(program, weights, backend, act_mode=mode)
        slots = backend.outputs
        output, = decode_outputs(slots, layouts)
        return output, slots, layouts
    finally:
        backend.release_batch()


def _verify(case, program, weights, bundle, packed):
    with torch.no_grad():
        ref = case.model(torch.from_numpy(case.confirm)).numpy()
    exact, _, _ = _mock(program, weights, packed, "exact")
    approx, slots, layouts = _mock(program, weights, packed, "program")
    exact_error = _max_error(exact, ref)
    approx_error = _max_error(approx, ref, atol=1e-5, rtol=1e-4)
    top = ref.argmax(axis=1)
    exact_agree = float(100*np.mean(exact.argmax(axis=1) == top))
    approx_agree = float(100*np.mean(approx.argmax(axis=1) == top))
    if min(exact_agree, approx_agree) < 100.:
        raise ValueError(f"Confirmation agreement: exact {exact_agree}%, approximate {approx_agree}%")

    # Execute the serialized function for every confirmation sample, including
    # all padding slots. The first of these inputs also goes to the CUDA driver.
    sim_error = 0.
    for i in range(len(ref)):
        sim, _ = evaluate_exported_module(bundle.root, [v[i] for v in packed])
        for actual, expected in zip(sim, slots, strict=True):
            sim_error = max(sim_error, _max_error(actual, expected[i]))
        decoded, = decode_outputs(sim, layouts)
        _max_error(decoded, ref[i], atol=1e-5, rtol=1e-4)
    if sim_error > 1e-11:
        raise ValueError(f"sim_hefra slot error {sim_error}")
    return dict(exact_agreement_pct=exact_agree, approx_agreement_pct=approx_agree,
                exact_max_abs_diff=exact_error, approx_max_abs_diff=approx_error,
                rel_l2=float(np.linalg.norm(approx-ref)/max(np.linalg.norm(ref), 1e-12)),
                sim_hefra_max_abs_diff=sim_error, sim_samples=len(ref))


def _export_case(case, work, api, max_iters, *, target=TARGET):
    graph = import_module(case.model, (torch.from_numpy(case.calibration[:1]),), case.name, frontend="aten")
    stats = calibrate(graph, {graph.inputs[0]: case.calibration})
    bound = float(np.ceil(stats[graph.inputs[0]]["absmax"]))
    source, agent = _plan(case, graph, stats, work, api, max_iters)
    if any(not np.all(np.abs(x) <= bound) for x in (case.heldout, case.confirm)):
        raise ValueError(f"{case.name}: a sample exceeds the calibrated input bound {bound}")
    candidate = replace(parse(source), name=case.name)
    checked = check(candidate, {k: w.shape for k, w in graph.weights.items()}, graph=graph)
    if not checked.ok:
        raise ValueError(f"{case.name}: {checked.diags}")

    # Phase 1C pins the original ring. A comparison run can reuse its exact
    # plan and confirmation inputs while letting parameter search pick N.
    validator = None if target is None else lambda p, spec: dict(
        feasible=spec.name == target.name, reason=f"batch requires N={target.poly_degree}")
    search = search_crypto_params(candidate, graph.weights, candidates=HEFRA_NON_BOOT_128BIT,
                                  require_128bit=True, validator=validator)
    selected = search["selected"]
    if not selected or not selected["budget_ok"] or selected["supports_boot"] or selected["boots_pred"]:
        raise ValueError(f"{case.name}: no eligible 128-bit 0-Boot profile: {search['candidates']}")
    program = parse(search["selected_source"])
    spec = get_crypto_profile(program.header.crypto_profile)
    depth = selected["max_depth"]
    if (target is not None and spec != target) or depth + EXTRA_DEPTH > spec.max_total_depth:
        raise ValueError(f"{case.name}: {depth}+{EXTRA_DEPTH} exceeds {spec.name} depth budget")
    packed = pack_inputs(program, [case.confirm])
    bundle = export_ptdsl_program(search["selected_source"], graph.weights, name=case.name,
                                  output_dir=work/"bundles"/case.name, lazy_rescale=True,
                                  lazy_rescale_mode="linear_only", hoist_rotations=True,
                                  input_bound=bound)
    manifest = bundle.manifest
    fn, = manifest["functions"]
    if (fn["bootstrap_count"] or fn["max_depth"] != depth or manifest["ring_degree"] != spec.poly_degree
            or manifest["slots"] != spec.slots or len(packed) != manifest["total_inputs"]):
        raise ValueError(f"{case.name}: export disagrees with parameter search")
    lazy = fn["lazy_rescale"]
    prop = single_pass(bundle.module_path.read_text())
    if (prop["broken"] or prop["roots"] != lazy["rescale_roots"]
            or prop["deferred"] != lazy["deferred_mul_plain_count"]):
        raise ValueError(f"{case.name}: inconsistent rescale propagation {prop} vs {lazy}")
    errors = _verify(case, program, graph.weights, bundle, packed)
    np.savez(bundle.root/"inputs.npz", **{f"x{i}": x[0] for i, x in enumerate(packed)})
    entry = dict(name=case.name, crypto_profile=spec.name, catalog=spec.hefra_catalog,
                 security_profile="128-bit-ternary", ring_degree=spec.poly_degree, slots=spec.slots,
                 max_depth=depth, max_mult_depth=spec.max_mult_depth, extra_depth=EXTRA_DEPTH,
                 max_total_depth=spec.max_total_depth,
                 bootstrap_count=fn["bootstrap_count"], lazy_rescale=lazy,
                 rotation_hoisting=fn["rotation_hoisting"], tier0_sim_diff=errors["sim_hefra_max_abs_diff"])
    row = dict(entry, **errors, agent=agent, provenance=case.provenance, broken=prop["broken"],
               budget_ok=selected["budget_ok"], boots_pred=selected["boots_pred"],
               input_shape=list(graph.tensors[graph.inputs[0]].shape), input_bound=bound,
               calibration_samples=len(case.calibration), heldout_samples=len(case.heldout),
               confirm_samples=len(case.confirm), program=search["selected_source"])
    return entry, row


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_suite(out_root="/tmp/hefra-p1c", *, live_api=False, ledger=None, max_iters=2):
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    api = None
    if live_api:
        from arranger.llm import MultiModelLLMClient
        api = MultiModelLLMClient(budget_path=Path(ledger) if ledger else root/"llm_calls.jsonl",
                                  provider="deepseek", model="deepseek-flash")
    if max_iters < 1:
        raise ValueError("max_iters must be positive")

    # A new cache for every batch ensures C04 is cold even on a repeat run.
    # Publish the batch manifest only after all nine bundles passed.
    with TemporaryDirectory(dir=root, prefix=".phase1c-") as tmp:
        work = Path(tmp)
        batch, models = [], {}
        for case in cases():
            try:
                entry, row = _export_case(case, work, api, max_iters)
            except Exception as exc:
                exc.add_note(f"While exporting {case.name}")
                raise
            batch.append(entry)
            models[case.name] = row
            print(f"{case.name} depth={entry['max_depth']}+{EXTRA_DEPTH}/{entry['max_total_depth']} "
                  f"rel_l2={row['rel_l2']:.3e} sim={entry['tier0_sim_diff']:.3e} broken={row['broken']}",
                  flush=True)

        cold, warm = models[L0]["agent"], models[L1]["agent"]
        summary = dict(mode="live-api" if live_api else "offline", models=models, count=len(batch),
                       agreement_reference="argmax vs PyTorch float64 on the confirmation partition",
                       rel_l2_reference="approximate output vs PyTorch float64 over the confirmation partition",
                       sim_reference="all slots vs FastBatchedMockBackend in program mode",
                       agent_timing="wall seconds for run_agent including confirmation",
                       pretrained_cached=models[BERT]["provenance"]["pretrained_cached"],
                       api_calls=sum(row["agent"]["api_calls"] for row in models.values()),
                       warm_start=dict(source=L0, target=L1, warm_start_hit=warm["warm_start_hit"],
                                       cold_seconds=cold["seconds"], warm_seconds=warm["seconds"],
                                       cold_llm_calls=cold["llm_calls"], warm_llm_calls=warm["llm_calls"],
                                       client=cold["client"]))
        _write_json(work/"p1c_offline_summary.json", summary)
        _write_json(work/"a800_batch_manifest.json", batch)
        bundles = root/"bundles"
        bundles.mkdir(exist_ok=True)
        for name in models:
            src, dst = work/"bundles"/name, bundles/name
            (dst/"weights").mkdir(parents=True, exist_ok=True)
            # Keep simulation bytecode and Agent traces out of the transfer.
            for path in (src/f"{name}.py", src/"layout_manifest.json", src/"inputs.npz",
                         *(src/"weights").glob("*.f64")):
                path.replace(dst/path.relative_to(src))
        for filename in ("warm_start_cache.json", "p1c_offline_summary.json"):
            (work/filename).replace(root/filename)
        (work/"a800_batch_manifest.json").replace(bundles/"a800_batch_manifest.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("/tmp/hefra-p1c"))
    parser.add_argument("--live-api", action="store_true",
                        help="use real deepseek-flash requests instead of the offline rule client")
    parser.add_argument("--ledger", type=Path, help="shared API ledger (default: OUT_ROOT/llm_calls.jsonl)")
    parser.add_argument("--max-iters", type=int, default=2, help="live Agent iterations per model")
    args = parser.parse_args()
    result = run_suite(**vars(args))
    print(f"{result['count']} bundles in {args.out_root/'bundles'}, "
          f"pretrained_cached={result['pretrained_cached']}, api_calls={result['api_calls']}")
    print(json.dumps(result["warm_start"], indent=2))


if __name__ == "__main__":
    main()
