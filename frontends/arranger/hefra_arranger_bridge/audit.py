"""Strict single-use rescale propagation and full-slot checks on bridge exports."""

import ast
from collections import Counter, defaultdict
import json
from types import ModuleType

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
    ops, uses, eligible, explicit_pt_scale, roots, explicit_rescales = {}, Counter(), set(), set(), [], []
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
        depth[v] = (0 if kind == "bootstrap" else
                    max(depth[a] for a in args) + int(kind in ("mul", "square", "mul_plain")))
        if kind == "rescale_next":
            if args and args[0] in explicit_pt_scale:
                explicit_rescales.append(args[0])
            else:
                roots.append(args[0])
        elif kind == "mul_plain":
            is_explicit_encode = (
                len(stmt.value.args) >= 2
                and isinstance(stmt.value.args[1], ast.Call)
                and isinstance(stmt.value.args[1].func, ast.Attribute)
                and stmt.value.args[1].func.attr == "encode"
            )
            if is_explicit_encode:
                explicit_pt_scale.add(v)
            else:
                eligible.add(v)
        elif kind in linear and eligible.issuperset(args):
            eligible.add(v)

    owner = {v: v for v in roots}
    levels, bases, leaves = defaultdict(set), defaultdict(set), Counter()
    broken = set()
    for v in explicit_rescales:
        if uses[v] != 1:
            broken.add(v)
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


def load_liveness_simulator(bundle):
    """Limit peak memory on very large circuits, leaving the artifact untouched.

    Only the in-memory simulator releases dead SSA locals. The audited source,
    original arithmetic and all return operands are preserved.
    """
    from .sim_hefra import SimFheModule, _patched_hefra_native

    path = str(bundle.module_path)
    tree = ast.parse(bundle.module_path.read_text(encoding="utf-8"), filename=path)
    fn, = (node for node in tree.body if isinstance(node, ast.FunctionDef))
    last = {}
    for i, stmt in enumerate(fn.body):
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id.startswith(("v", "k", "x")):
                last[node.id] = i
    deaths = defaultdict(list)
    for name, i in last.items():
        if not isinstance(fn.body[i], ast.Return):
            deaths[i].append(ast.Name(id=name, ctx=ast.Del()))
    body = []
    for i, stmt in enumerate(fn.body):
        body.append(stmt)
        if i in deaths:
            body.append(ast.copy_location(ast.Delete(targets=deaths[i]), stmt))
    fn.body = body
    module = ModuleType("_arranger_slot_replay")
    module.__file__ = path
    with _patched_hefra_native():
        exec(compile(ast.fix_missing_locations(tree), path, "exec"), module.__dict__)
    return SimFheModule(module, bundle.manifest)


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
    if fn["op_count"] >= 8192:
        outputs, traces = load_liveness_simulator(bundle).evaluate(inputs)
    else:
        outputs, traces = evaluate_exported_module(bundle.root, inputs)
    trace = traces[name]
    ops = audit["ops"]
    if (ops != trace["ops"] or fn["rot_steps"] != trace["rot_steps"]
            or sum(ops.values()) != fn["op_count"] or fn["const_count"] != trace["const_count"]):
        raise ValueError(f"{name} export disagrees with sim_hefra trace")
    for i, y in enumerate(outputs):
        if y.shape != (slots,) or not np.isfinite(y).all():
            raise ValueError(f"{name} output {i} must be a finite vector of length {slots}")
    if len(outputs) != manifest["total_outputs"]:
        raise ValueError(f"{name} returned the wrong number of outputs")
    # Observed slot envelopes describe this fixture, independent of Stage 1's interval proof.
    manifest["output_max_abs"] = [float(np.max(np.abs(y))) for y in outputs]
    manifest["input_max_abs"] = [float(np.max(np.abs(x))) for x in inputs]
    if max(manifest["input_max_abs"]) > manifest["input_bound"]:
        raise ValueError(f"{name} exceeds declared input_bound")
    bundle.manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
