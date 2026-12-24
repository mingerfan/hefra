"""Small audit of the emitted Hefra program, including operand multiplicity."""

import ast
from collections import Counter
from functools import reduce
import json
import operator
import tempfile

import numpy as np
from hefra_arranger_bridge import HefraBackend, export_callable
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module

S = 32768


def total(values):
    # No initial plaintext 0 in a closed tree.
    return reduce(operator.add, values)


def write(stats, **values):
    print(json.dumps({**stats, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def audit(bundle, trace):
    (rec,) = bundle.manifest["functions"]
    lazy = rec["lazy_rescale"]
    assert lazy["enabled"] and lazy["mode"] == "linear_only"
    (fn,) = (n for n in ast.parse(bundle.module_path.read_text()).body if isinstance(n, ast.FunctionDef))
    ready = {x.arg for x in fn.args.args}
    fresh = ready.copy()
    depth = dict.fromkeys(ready, 0)
    cc_depth, drops = depth.copy(), depth.copy()
    inputs = len(ready)
    ops, uses, cuts, roots = {}, Counter(), [], []
    for n in fn.body:
        if isinstance(n, ast.Return):
            ret = n.value.elts if isinstance(n.value, ast.Tuple) else [n.value]
            returns = [v.id for v in ret]
            uses.update(returns)
            continue
        v = n.targets[0].id
        kind = n.value.func.attr
        if kind == "const_raw":
            continue
        args = [a.id for a in n.value.args if isinstance(a, ast.Name) and a.id in ready]
        assert args
        ops[v] = (kind, args)
        uses.update(args)
        ready.add(v)
        d = max(depth[a] for a in args)
        h = max(cc_depth[a] for a in args)
        q = max(drops[a] for a in args)
        if kind == "bootstrap":
            cuts.append((d, h, q))
            d = h = q = 0
            fresh.add(v)
        elif kind in ("mul", "square"):
            d += 1
            h += 1
            q += 2
        elif kind == "mul_plain":
            d += 1
            q += int(args[0] not in fresh)
        elif kind == "rescale_next":
            roots.append(args[0])
        elif all(a in fresh for a in args):
            fresh.add(v)
        depth[v], cc_depth[v], drops[v] = d, h, q
    assert max(depth[v] for v in returns) == rec["max_depth"]
    cuts.append(tuple(max(c[v] for v in returns) for c in (depth, cc_depth, drops)))

    kinds = Counter(k for k, _ in ops.values())
    assert kinds == Counter(trace["ops"])
    assert set(trace["rot_steps"]) == set(rec["rot_steps"])
    # Require one actual operand occurrence (including returns) inside each
    # deferred tree. A set of consumers would miss add(t,t).
    visited, sizes = set(), []
    for root in roots:
        stack, bases, levels = [root], set(), []
        while stack:
            v = stack.pop()
            assert v not in visited and uses[v] == 1, (v, uses[v], root)
            visited.add(v)
            kind, args = ops[v]
            if kind == "mul_plain":
                base = args[0]
                levels.append(depth[base])
                while base in ops and ops[base][0] in ("rotate", "neg", "conjugate"):
                    base = ops[base][1][0]
                bases.add(base)
            else:
                assert kind in ("add", "sub", "neg", "rotate", "conjugate")
                stack.extend(args)
        assert len(levels) >= 2 and len(set(levels)) == 1
        if len(bases) > 1:
            assert all(b not in ops or ops[b][0] not in ("mul", "square") for b in bases)
        sizes.append(len(levels))
    assert sum(sizes) == lazy["deferred_mul_plain_count"]
    assert len(roots) == lazy["rescale_roots"]
    # Source-order CT liveness only, without keys, constants or allocator reuse.
    live = peak = inputs
    for _, args in ops.values():
        live += 1
        peak = max(peak, live)
        for a in args:
            uses[a] -= 1
            live -= int(uses[a] == 0)
    assert live == len(set(returns))
    return dict(
        case=fn.name,
        inputs=inputs,
        outputs=len(returns),
        cc=kinds["square"] + kinds["mul"],
        source_ops=len(ops),
        peak_ct=peak,
        cp=kinds["mul_plain"],
        rot=kinds["rotate"],
        keys=len(trace["rot_steps"]),
        depth=max(d for d, _, _ in cuts),
        cc_depth=max(h for _, h, _ in cuts),
        boot=kinds["bootstrap"],
        q43=[q for _, _, q in cuts],
        lazy_trees=len(sizes),
        deferred=sum(sizes),
        poly_skip=lazy["skipped_poly_trees"],
        cp_rescales=kinds["mul_plain"] - sum(sizes) + len(roots),
    )


def free_after_last_use(source):
    """Only for the very large joint graph. Python otherwise keeps >10 GiB
    of float arrays in local SSA variables until sim_hefra reaches return.
    Add del statements only. Audit the original export against the trace.
    """
    (fn,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    last = {}
    for n in fn.body:
        for a in ast.walk(n):
            if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Load) and a.id.startswith("v"):
                last[a.id] = n.lineno
    lines = source.splitlines()
    for name, n in last.items():
        if n < fn.body[-1].lineno:
            lines[n - 1] += "\n    del " + name
    return "\n".join(lines) + "\n"


def run(name, fn, arrays, ref=None, *, atol=2e-11, rtol=2e-11, release_locals=False):
    xs = [np.asarray(a, dtype=np.float64).reshape(S) for a in arrays]

    def checked(b, *args):
        assert isinstance(b, HefraBackend) and b.logN == 16
        return fn(b, *args)

    with tempfile.TemporaryDirectory(prefix="arranger-r2-") as tmp:
        bound = max(2.0, max(float(np.abs(x).max()) for x in xs))
        bundle = export_callable(
            checked,
            slots=S,
            n_inputs=len(xs),
            name=name,
            output_dir=tmp,
            allow_bootstrap=True,
            bootstrap_target_level=21,
            bootstrap_real_projection=True,
            input_bound=bound,
            lazy_rescale=True,
            lazy_rescale_mode="linear_only",
            hoist_rotations=False,
            single_output_split=False,
        )
        if release_locals:
            source = bundle.module_path.read_text()
            bundle.module_path.write_text(free_after_last_use(source))
        ys, traces = evaluate_exported_module(tmp, xs)
        if release_locals:
            bundle.module_path.write_text(source)
        stats = audit(bundle, traces[name])
        if release_locals:
            stats["sim_release_locals"] = True
    assert all(np.isfinite(y).all() for y in ys)
    if ref is not None:
        errs = []
        for got, want in zip(ys, ref, strict=True):
            want = np.asarray(want).reshape(S)
            np.testing.assert_allclose(got, want, atol=atol, rtol=rtol)
            errs.append(float(np.max(np.abs(got - want))))
        stats["max_abs"] = errs
    return stats, ys


def check_trees():
    # Deliberate regression cases. The negative fixtures exercise returned,
    # repeated and different-depth terms, plus distinct polynomial bases.
    x = np.linspace(-0.7, 0.7, S)

    def probe(b, x):
        a = x * 0.1
        b1 = x * 0.2
        p, q = x * x, x.rotate(1) * x
        return (
            x * 0.3 + x.rotate(4) * 0.4,
            a,
            a + x * 0.5,
            b1 + b1.rotate(1),
            p * 0.6 + q * 0.7,
            p * 0.8 + x * 0.9,
        )

    p, q = x * x, np.roll(x, -1) * x
    ref = [
        x * 0.3 + np.roll(x, -4) * 0.4,
        x * 0.1,
        x * 0.6,
        (x + np.roll(x, -1)) * 0.2,
        p * 0.6 + q * 0.7,
        p * 0.8 + x * 0.9,
    ]
    stats, _ = run("linear_only_probe", probe, [x], ref)
    assert (stats["lazy_trees"], stats["deferred"], stats["poly_skip"]) == (1, 2, 1)
    write(stats)
