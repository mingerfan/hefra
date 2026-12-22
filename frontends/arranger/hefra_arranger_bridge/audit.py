"""Strict single-use rescale propagation and full-slot checks on bridge exports."""

import ast
from collections import Counter, defaultdict

import numpy as np

from .runner import _load_inputs
from .sim_hefra import evaluate_exported_module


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


def audit_linear_only(bundle):
    """Require one closed, linear-only rescale forest for this export."""
    fn, = bundle.manifest["functions"]
    lazy = fn["lazy_rescale"]
    audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
    if (not lazy["enabled"] or lazy["mode"] != "linear_only" or audit["broken"]
            or audit["roots"] != lazy["rescale_roots"] or audit["deferred"] != lazy["deferred_mul_plain_count"]
            or audit["max_depth"] != fn["max_depth"]):
        raise ValueError(f"{fn['name']} failed single-pass audit: {audit} vs {lazy}")
    return audit


def replay_export(bundle):
    """Replay the runner's actual input archive, including unused slots and all outputs."""
    manifest = bundle.manifest
    fn, = manifest["functions"]
    name, slots = fn["name"], manifest["slots"]
    audit = audit_linear_only(bundle)
    # Require the actual archive. The runner otherwise synthesizes random inputs.
    if not (bundle.root / "inputs.npz").is_file():
        raise ValueError(f"{name} is missing inputs.npz")
    inputs = _load_inputs(bundle.root, slots, manifest["total_inputs"], seed=0)
    outputs, traces = evaluate_exported_module(bundle.root, inputs)
    trace = traces[name]
    ops = audit["ops"]
    if (ops != trace["ops"] or fn["rot_steps"] != trace["rot_steps"]
            or sum(ops.values()) != fn["op_count"] or fn["const_count"] != trace["const_count"]):
        raise ValueError(f"{name} export disagrees with sim_hefra trace")
    for i, y in enumerate(outputs):
        if y.shape != (slots,) or not np.isfinite(y).all():
            raise ValueError(f"{name} output {i} must be a finite vector of length {slots}")
    return audit, outputs


def verify_export(bundle, expected, tolerance):
    audit, outputs = replay_export(bundle)
    slots = bundle.manifest["slots"]
    name = bundle.manifest["functions"][0]["name"]
    diffs = []
    for i, (y, ref) in enumerate(zip(outputs, expected, strict=True)):
        diff = float(np.max(np.abs(y - ref.reshape(slots))))
        if not np.isfinite(diff) or diff > tolerance:
            raise ValueError(f"{name} output {i} max error {diff} exceeds {tolerance}")
        diffs.append(diff)
    return audit, diffs
