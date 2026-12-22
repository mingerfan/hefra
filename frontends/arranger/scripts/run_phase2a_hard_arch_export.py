"""Export and verify the offline Phase 2A batch for the A800 runner.

Run from frontends/arranger with PYTHONPATH set to that directory. All
fixtures are deterministic synthetic inputs. No model downloads or GPU.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np

from arranger.crypto_params import audit_crypto_profile, get_crypto_profile
from arranger.kernels.moe_routing import rank_sum_topk_mask
from arranger.kernels.private_forest import (
    compile_tree_ensemble, encode_client_feature_bits, private_gbdt_forest, private_oblivious_forest,
)
from arranger.kernels.private_graph import private_egonet_2layer_batched8, private_egonet_2layer_single
from arranger.kernels.scan_and_state import (
    affine_scan_kogge_stone, kda_decode_step_compact, kda_prefill_wy_compact,
)
from hefra_arranger_bridge import evaluate_exported_module, export_callable
from hefra_arranger_bridge.runner import _load_inputs


PROFILE = get_crypto_profile("hefra_n16_single_128bit")
SLOTS = PROFILE.slots
EXTRA_DEPTH = 1


@dataclass(frozen=True)
class Case:
    name: str
    circuit: Callable
    inputs: list
    expected: list
    details: dict
    tolerance: float = 1e-12


def _forest(oblivious):
    rng = np.random.default_rng(481)
    cuts = np.stack([rng.choice(np.arange(1, 256), 16, replace=False) for _ in range(16)])
    # Each level uses two distinct features and all 32 of their cuts.
    levels = []
    for d in range(8):
        count = 1 if oblivious else 1 << d
        levels.append(32 * d + rng.permutation(np.arange(count * 128) % 32).reshape(128, count))
    keys = np.concatenate(levels, axis=1)
    features, thresholds = keys // 16, cuts.ravel()[keys]
    weights = rng.normal(0, 0.02, (128, 256))
    base = 0.125
    defaults = rng.integers(2, size=keys.shape).astype(bool)
    x = rng.integers(0, 256, 16)
    x[:4] = [0, 255, cuts[2, 0], cuts[3, 10]]
    mask = None if oblivious else np.isin(np.arange(16), [4, 9, 15])
    planes = encode_client_feature_bits(x, slots=SLOTS, missing_mask=mask)
    layout = planes.layout

    # Independent root-to-leaf traversal on the original numeric tests.
    score = base
    for t in range(128):
        leaf = 0
        for d in range(8):
            node = d if oblivious else (1 << d) - 1 + leaf
            f = features[t, node]
            left = defaults[t, node] if mask is not None and mask[f] else x[f] < thresholds[t, node]
            leaf = 2 * leaf + int(not left)
        score += weights[t, leaf]

    spec = dict(feature_indices=features, thresholds=thresholds, leaf_weights=weights, base=base)
    if oblivious:
        name = "p2a_forest_oblivious_128x8"
        kernel = partial(private_oblivious_forest, **spec, fused_extract=True)
    else:
        name = "p2a_forest_gbdt_256splits"
        model = compile_tree_ensemble(dict(spec, default_left=defaults, n_features=16))
        if model.unique_splits != 256:
            raise ValueError("fixture must exercise 256 distinct split keys")
        kernel = partial(private_gbdt_forest, compiled_forest=model)

    def circuit(backend, *xs):
        return kernel(backend, layout.bind(xs))

    return Case(name, circuit, planes, [np.full(SLOTS, score)],
                dict(trees=128, depth=8, unique_splits=int(np.unique(keys).size),
                     missing_features=0 if mask is None else int(mask.sum()), fused_extract=oblivious))


def _scan():
    rng = np.random.default_rng(208)
    a = rng.uniform(0.2, 1.0, (256, 128))
    u = rng.normal(0, 0.2, a.shape)
    # Leave the segment heads nonzero in the input to exercise the reset mask.
    y = np.empty_like(u)
    y[:, 0] = u[:, 0]
    for t in range(1, 128):
        y[:, t] = a[:, t] * y[:, t - 1] + u[:, t]
    return Case("p2a_ssm_kogge_128", partial(affine_scan_kogge_stone, length=128),
                [a, u], [y], dict(length=128, channels=256))


def _kda(tokens):
    rng = np.random.default_rng(426 + tokens)
    shape = (tokens, 2, 128)
    q, k = rng.normal(0, 0.075, (2, *shape))
    v = rng.normal(0, 0.3, shape)
    alpha = rng.uniform(0.5, 1.0, shape)
    beta = rng.uniform(0, 1.0, (tokens, 2, 1))
    state = rng.normal(0, 0.05, (2, 128, 128))
    alpha[0, 0, ::2], alpha[-1, 1, 1::2] = 0.0, 1.0
    if tokens > 1:
        alpha[min(2, tokens - 1), 0, 1::2], beta[tokens // 3, 0] = 0.0, 0.0

    def keys(x):
        return np.tile(x.transpose(2, 1, 0), (1, 1, 128 // tokens))

    def seq(x):
        return np.tile(x, (128 // tokens, 1, 1))

    inputs = [keys(q), keys(k), keys(alpha), seq(v), seq(np.broadcast_to(beta, shape)),
              state.transpose(1, 0, 2)]
    # Serial updates in [head, key, value] order, independent of the WY solve.
    y = np.empty_like(v)
    for t in range(tokens):
        pred = alpha[t, :, :, None] * state
        err = beta[t] * (v[t] - np.einsum("hd,hdv->hv", k[t], pred))
        state = pred + k[t, :, :, None] * err[:, None, :]
        y[t] = np.einsum("hd,hdv->hv", q[t], state)
    if tokens == 1:
        name, kernel = "p2a_kda_decode_step", kda_decode_step_compact
    else:
        name = f"p2a_kda_prefill_wy{tokens}"
        kernel = partial(kda_prefill_wy_compact, chunk_size=tokens)
    return Case(name, kernel, inputs, [seq(y), state.transpose(1, 0, 2)],
                dict(tokens=tokens, heads=2, key_dim=128, value_dim=128, nonzero_carry=True))


def _graph(batch):
    rng = np.random.default_rng(304 + batch)
    edges = rng.random((batch, 64, 64)) < 0.06
    a = (edges | edges.transpose(0, 2, 1) | np.eye(64, dtype=bool)).astype(float)
    degree = a.sum(axis=2)
    a /= np.sqrt(degree[:, :, None] * degree[:, None, :])
    x = rng.normal(0, 0.4, a.shape)
    centers = (a @ (a @ x))[:, 0]
    ref = np.zeros(SLOTS)
    if batch == 1:
        name, kernel = "p2a_gnn_egonet64_single", private_egonet_2layer_single
        inputs = [np.repeat(a[0].T[:, :, None], 8, axis=2), np.tile(x[0], (1, 8))]
        ref[:64] = centers[0]
    else:
        name, kernel = "p2a_gnn_egonet64_batch8", private_egonet_2layer_batched8
        row = np.arange(64)
        diag = np.empty((64, 64, batch))
        for d in range(64):
            diag[(row + d // 8 * 8) % 64, d] = a[:, row, (row + d) % 64].T
        inputs = [diag, x.transpose(1, 2, 0)]
        ref[:64 * batch] = centers.T.ravel()
    return Case(name, kernel, inputs, [ref], dict(nodes=64, features=64, graphs=batch))


def _moe(e, k):
    rng = np.random.default_rng(1931 + e + k)
    tokens = SLOTS // e
    z = np.empty((tokens, e))
    z[:, :k] = rng.uniform(0.05, 1, (tokens, k))
    z[:, k:] = rng.uniform(-1, -0.05, (tokens, e - k))
    z[::2, k - 1:k + 1] = [0.05, -0.05]
    # Include endpoint scores, ties within each side, and the minimum gap.
    z[0, :k], z[0, k:] = 1.0, -1.0
    z[1, :k], z[1, k:] = 0.05, -0.05
    z = rng.permuted(z, axis=1)
    order = np.argsort(-z, axis=1)
    ref = np.zeros_like(z)
    np.put_along_axis(ref, order[:, :k], 1.0, axis=1)
    ranked = np.take_along_axis(z, order, axis=1)
    gap = float(np.min(ranked[:, k - 1] - ranked[:, k]))
    if gap < 0.1:
        raise ValueError("invalid Top-k design margin")
    rounds = 6 if e == 8 else 7
    kernel = partial(rank_sum_topk_mask, num_experts=e, k=k, stage2_rounds=rounds)
    name = "p2a_moe_rank_e8k2" if e == 8 else "p2a_moe_rank_e64k8_d27"
    return Case(name, kernel, [z.T], [ref.T], dict(experts=e, k=k, tokens=tokens,
                min_gap=gap, stage1_rounds=6, stage2_rounds=rounds, fold_scale=True), 1e-5)


def cases():
    yield _forest(True)
    yield _forest(False)
    yield _scan()
    yield _kda(1)
    yield _kda(32)
    yield _graph(1)
    yield _graph(8)
    yield _moe(8, 2)
    yield _moe(64, 8)


def single_pass(source):
    """Check emitted SSA in source order, then propagate each rescale once.

    The Stage 1 eligibility rule is strengthened here to closed, single-use
    trees of same-depth plaintext products. Count occurrences, including
    returns, so add(t, t) cannot hide behind a single consumer instruction.
    """
    fn, = (n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    linear = {"add", "sub", "neg", "rotate", "conjugate"}
    depth = {a.arg: 0 for a in fn.args.args}
    ops, uses, eligible, roots = {}, Counter(), set(), []
    for stmt in fn.body:
        if isinstance(stmt, ast.Return):
            outputs = [n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)]
            uses.update(outputs)
            continue
        v = stmt.targets[0].id
        kind = stmt.value.func.attr
        if kind == "const_raw":
            continue
        args = tuple(a.id for a in stmt.value.args if isinstance(a, ast.Name) and a.id in depth)
        ops[v] = kind, args
        uses.update(args)
        depth[v] = max(depth[a] for a in args) + int(kind in ("mul", "square", "mul_plain"))
        if kind == "rescale_next":
            roots.append(args[0])
        elif kind == "mul_plain" or (kind in linear and eligible.issuperset(args)):
            eligible.add(v)

    owner = {v: v for v in roots}
    levels, bases, leaves = defaultdict(set), defaultdict(set), Counter()
    broken = set()
    for v in reversed(ops):
        if v not in owner:
            continue
        root = owner[v]
        kind, args = ops[v]
        if v not in eligible or uses[v] != 1:
            broken.add(v)
        elif kind in linear:
            if any(uses[a] != 1 or a in owner for a in args):
                broken.add(v)
            else:
                owner.update((a, root) for a in args)
        elif kind == "mul_plain":
            base = args[0]
            levels[root].add(depth[base])
            while base in ops and ops[base][0] in ("rotate", "neg", "conjugate"):
                base = ops[base][1][0]
            bases[root].add(base)
            leaves[root] += 1
    for root in roots:
        mixed_poly = len(bases[root]) > 1 and any(
            b in ops and ops[b][0] in ("mul", "square") for b in bases[root])
        if leaves[root] < 2 or len(levels[root]) != 1 or mixed_poly:
            broken.add(root)
    return dict(roots=len(roots), deferred=sum(leaves.values()), broken=len(broken),
                max_depth=max(depth[v] for v in outputs),
                ops=dict(Counter(kind for kind, _ in ops.values())))


def _verify_export(bundle, case):
    manifest = bundle.manifest
    fn, = manifest["functions"]
    if (manifest["ring_degree"] != PROFILE.poly_degree or manifest["slots"] != SLOTS
            or fn["input_indices"] != list(range(len(case.inputs)))
            or fn["output_indices"] != list(range(len(case.expected)))
            or not fn["hvm1_limits"]["args_within_64"] or fn["bootstrap_count"]
            or fn["max_depth"] + EXTRA_DEPTH > PROFILE.max_mult_depth):
        raise ValueError(f"{case.name} violates the non-bootstrap A800 contract")
    lazy = fn["lazy_rescale"]
    audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
    if (not lazy["enabled"] or lazy["mode"] != "linear_only" or audit["broken"]
            or audit["roots"] != lazy["rescale_roots"] or audit["deferred"] != lazy["deferred_mul_plain_count"]
            or audit["max_depth"] != fn["max_depth"]):
        raise ValueError(f"{case.name} failed single-pass audit: {audit} vs {lazy}")

    # Require the actual archive. The runner otherwise synthesizes random inputs.
    if not (bundle.root / "inputs.npz").is_file():
        raise ValueError(f"{case.name} is missing inputs.npz")
    inputs = _load_inputs(bundle.root, SLOTS, manifest["total_inputs"], seed=0)
    outputs, traces = evaluate_exported_module(bundle.root, inputs)
    trace = traces[case.name]
    ops = audit["ops"]
    if (ops != trace["ops"] or fn["rot_steps"] != trace["rot_steps"]
            or sum(ops.values()) != fn["op_count"] or fn["const_count"] != trace["const_count"]):
        raise ValueError(f"{case.name} export disagrees with sim_hefra trace")
    diffs = []
    for i, (y, ref) in enumerate(zip(outputs, case.expected, strict=True)):
        if y.shape != (SLOTS,):
            raise ValueError(f"{case.name} output {i} has shape {y.shape}")
        diff = float(np.max(np.abs(y - ref.reshape(SLOTS))))
        if not np.isfinite(diff) or diff > case.tolerance:
            raise ValueError(f"{case.name} output {i} max error {diff} exceeds {case.tolerance}")
        diffs.append(diff)
    return audit, diffs


def _export(case, work):
    if not 1 <= len(case.inputs) <= 64:
        raise ValueError(f"{case.name} exceeds the input budget")
    xs = [np.asarray(x, dtype=np.float64).reshape(SLOTS) for x in case.inputs]
    bound = max(2.0, *(float(np.max(np.abs(x))) for x in xs))
    bundle = export_callable(case.circuit, slots=SLOTS, n_inputs=len(xs), output_dir=work / case.name,
                             name=case.name, lazy_rescale=True, lazy_rescale_mode="linear_only",
                             input_bound=bound, allow_bootstrap=False)
    np.savez(bundle.root / "inputs.npz", **{f"x{i}": x for i, x in enumerate(xs)})
    audit, diffs = _verify_export(bundle, case)
    fn, = bundle.manifest["functions"]
    entry = dict(name=case.name, crypto_profile=PROFILE.name, catalog=PROFILE.hefra_catalog,
                 security_profile="128-bit-ternary", encode_route="auto", ring_degree=PROFILE.poly_degree,
                 slots=SLOTS, max_depth=fn["max_depth"], extra_depth=EXTRA_DEPTH,
                 max_mult_depth=PROFILE.max_mult_depth, bootstrap_count=fn["bootstrap_count"],
                 inputs=len(xs), outputs=len(diffs), lazy_rescale=fn["lazy_rescale"],
                 broken=audit["broken"], tier0_sim_diff=max(diffs))
    counts = Counter(audit["ops"])
    result = dict(entry, details=case.details, input_bound=bound, audit=audit,
                  sim_hefra_max_abs_diff=max(diffs), per_output_max_abs=diffs,
                  tolerance=case.tolerance, cc=counts["mul"] + counts["square"],
                  cp=counts["mul_plain"], rotations=counts["rotate"], source_ops=fn["op_count"])
    return entry, result


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_suite(out_root="/tmp/hefra-p2a"):
    """Publish the batch list only after every bundle passes all offline checks."""
    root = Path(out_root)
    bundles = root / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    profile = audit_crypto_profile(PROFILE)
    if (not profile["budget_ok"] or PROFILE.supports_boot or PROFILE.hefra_catalog != "single"
            or PROFILE.poly_degree != 65536 or PROFILE.max_mult_depth != 28):
        raise ValueError("unexpected non-bootstrap crypto profile")
    with TemporaryDirectory(dir=root, prefix=".phase2a-") as tmp:
        work = Path(tmp)
        batch, models = [], {}
        for case in cases():
            item, result = _export(case, work)
            batch.append(item)
            models[case.name] = result
        summary = dict(count=len(models), models=models, budget_ok=profile["budget_ok"],
                       validation="offline_sim_hefra_vs_numpy", synthetic=True)
        _write_json(work / "a800_batch_manifest.json", batch)
        _write_json(work / "p2a_offline_summary.json", summary)
        for name in models:
            src, dst = work / name, bundles / name
            (dst / "weights").mkdir(parents=True, exist_ok=True)
            for path in (src / f"{name}.py", src / "layout_manifest.json", src / "inputs.npz",
                         *(src / "weights").glob("*.f64")):
                path.replace(dst / path.relative_to(src))
        (work / "p2a_offline_summary.json").replace(root / "p2a_offline_summary.json")
        (work / "a800_batch_manifest.json").replace(bundles / "a800_batch_manifest.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("/tmp/hefra-p2a"))
    args = parser.parse_args()
    summary = run_suite(args.out_root)
    for name, row in summary["models"].items():
        print(f"{name}: depth={row['max_depth']} inputs={row['inputs']} outputs={row['outputs']} "
              f"CC={row['cc']} R={row['rotations']} broken={row['broken']} "
              f"max_abs={row['sim_hefra_max_abs_diff']:.3e}")
    print(f"{summary['count']} offline bundles in {args.out_root / 'bundles'}")


if __name__ == "__main__":
    main()
