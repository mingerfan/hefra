"""Export arranger lowered programs into standalone hefra.dsl.native .py modules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

from arranger.backends.base import BackendError
from arranger.kernels.layout import layout_record

from .input_contract import endpoints, input_contracts
from .backend import HefraBackend, HefraConst, HefraOp

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HVM1_MAX_REGS = 64
_LEGACY_HVM1_MAX_INSTR = 8192


@dataclass(frozen=True)
class ExportedFunction:
    name: str
    input_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    ops: tuple[HefraOp, ...]
    const_names: tuple[str, ...]
    rot_steps: tuple[int, ...]
    max_depth: int


@dataclass(frozen=True)
class ExportBundle:
    root: Path
    module_path: Path
    weights_dir: Path
    manifest_path: Path
    manifest: dict


def _validate_ident(name: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.fullmatch(name):
        raise ValueError(f"Expected a valid Python/hefra identifier, got {name!r}")
    return name


def _slice_backend(backend: HefraBackend, output_indices: tuple[int, ...], name: str) -> ExportedFunction:
    if backend._outputs is None:
        raise BackendError("Backend has no declared outputs; call backend.output(...) before exporting")
    op_by_res = {op.result: op for op in backend.ops}
    input_ids = {c.vid: i for i, c in enumerate(backend._inputs)}

    needed_vids: set[str] = set()
    stack = [backend._outputs[i].vid for i in output_indices]
    while stack:
        vid = stack.pop()
        if vid in needed_vids:
            continue
        needed_vids.add(vid)
        op = op_by_res.get(vid)
        if op is not None:
            for arg in op.args:
                if arg in op_by_res or arg in input_ids:
                    stack.append(arg)

    live_ops = tuple(op for op in backend.ops if op.result in needed_vids)
    used_inputs = tuple(sorted(input_ids[vid] for vid in needed_vids if vid in input_ids))
    # Preserve at least input 0 if a degenerate constant-only graph occurs.
    if not used_inputs and backend._inputs:
        used_inputs = (0,)

    live_consts: list[str] = []
    seen_consts: set[str] = set()
    rot_steps: set[int] = set()
    depths: dict[str, int] = {f"x{i}": 0 for i in used_inputs}

    for op in live_ops:
        if op.op == "rotate" and op.step is not None:
            rot_steps.add(op.step)
        if op.op in ("add_plain", "sub_plain", "mul_plain"):
            cname = op.args[1]
            if cname not in seen_consts:
                seen_consts.add(cname)
                live_consts.append(cname)
            depths[op.result] = depths[op.args[0]] + (1 if op.op == "mul_plain" else 0)
        elif op.op in ("mul", "square"):
            depths[op.result] = max(depths[a] for a in op.args) + 1
        elif op.op == "bootstrap":
            depths[op.result] = 0
        else:
            depths[op.result] = max(depths[a] for a in op.args)

    max_depth = max((depths[backend._outputs[i].vid] for i in output_indices), default=0)
    return ExportedFunction(
        name=_validate_ident(name),
        input_indices=used_inputs,
        output_indices=output_indices,
        ops=live_ops,
        const_names=tuple(live_consts),
        rot_steps=tuple(sorted(rot_steps)),
        max_depth=max_depth,
    )


def _apply_shared_rotation_hoisting(fn: ExportedFunction, output_vids: list[str]) -> tuple[ExportedFunction, dict]:
    """Hoist and deduplicate identical rotations and pure linear CSE across multi-branch ops (e.g. Q/K/V)."""
    alias: dict[str, str] = {}
    seen_rot: dict[tuple[str, int], str] = {}
    seen_comm: dict[tuple[str, str, str], str] = {}
    seen_unary: dict[tuple[str, str], str] = {}
    new_ops: list[HefraOp] = []
    rots_saved = 0
    adds_saved = 0

    def resolve(vid: str) -> str:
        while vid in alias:
            vid = alias[vid]
        return vid

    for op in fn.ops:
        args = tuple(resolve(a) for a in op.args)
        if op.op == "rotate" and op.step is not None:
            key = (args[0], op.step)
            if key in seen_rot:
                alias[op.result] = seen_rot[key]
                rots_saved += 1
                continue
            seen_rot[key] = op.result
        elif op.op == "add":
            a, b = args
            ckey = ("add", a, b) if a <= b else ("add", b, a)
            if ckey in seen_comm:
                alias[op.result] = seen_comm[ckey]
                adds_saved += 1
                continue
            seen_comm[ckey] = op.result
        elif op.op in ("neg", "conjugate"):
            ukey = (op.op, args[0])
            if ukey in seen_unary:
                alias[op.result] = seen_unary[ukey]
                adds_saved += 1
                continue
            seen_unary[ukey] = op.result
        new_ops.append(replace(op, args=args) if args != op.args else op)

    output_vids[:] = [resolve(v) for v in output_vids]
    rot_steps = tuple(sorted({op.step for op in new_ops if op.op == "rotate" and op.step is not None}))
    return replace(fn, ops=tuple(new_ops), rot_steps=rot_steps), {
        "enabled": True,
        "hoisted_rotations_saved": rots_saved,
        "hoisted_linear_ops_saved": adds_saved,
    }


def _fold_identities(fn, output_vids, backend, *, lazy, linear_only, cc_levels=1):
    """Fold exact identities only, before Q43 inserts scale repairs or barriers."""
    import numpy as np

    constants = {}
    zeros, ones = set(), set()
    for op in fn.ops:
        if op.op not in ("add_plain", "sub_plain", "mul_plain") or op.pt_scale is not None:
            continue
        name = op.args[1]
        if name not in constants:
            values = np.frombuffer(backend.consts[name].raw_bytes, dtype="<f8")
            constants[name] = 0 if not values.any() else 1 if np.all(values == 1.) else None
        if constants[name] == 0 and op.op != "mul_plain":
            zeros.add(op.result)
        elif constants[name] == 1 and op.op == "mul_plain":
            ones.add(op.result)

    def rewrite(drop):
        alias, ops = {}, []
        depth = {f"x{i}": 0 for i in fn.input_indices}
        for op in fn.ops:
            args = tuple(alias.get(a, a) for a in op.args)
            if op.result in drop:
                alias[op.result] = args[0]
                continue
            ops.append(replace(op, args=args) if args != op.args else op)
            d = max(depth.get(a, 0) for a in args)
            depth[op.result] = 0 if op.op == "bootstrap" else d + (
                cc_levels if op.op in ("mul", "square") else int(op.op == "mul_plain"))
        live = dict.fromkeys(op.args[1] for op in ops if op.op.endswith("_plain"))
        returns = [alias.get(v, v) for v in output_vids]
        return replace(fn, ops=tuple(ops), const_names=tuple(live),
                       max_depth=max(depth[v] for v in returns)), returns

    def leaves(f, outputs):
        protected = set()
        _apply_lazy_rescale(f, list(outputs), linear_only=linear_only, cc_levels=cc_levels,
                            deferred_leaves=protected)
        return protected

    # A zero add can hide a diagonal product from the lazy tree matcher.
    # Remove zeros before deciding which unit multipliers have a structural role.
    protected = set()
    if lazy and ones:
        protected = leaves(*rewrite(zeros)) if zeros else leaves(fn, output_vids)
    ones.difference_update(protected)
    new, returns = rewrite(zeros | ones)
    # A multiply upstream of a leaf may equalize depths in two branches.
    if protected and ones and not protected.issubset(leaves(new, returns)):
        ones.clear()
        new, returns = rewrite(zeros)
    output_vids[:] = returns
    return new, dict(zero_add_sub=len(zeros), unit_mul=len(ones),
                     mul_cp_before=sum(op.op == "mul_plain" for op in fn.ops),
                     mul_cp_after=sum(op.op == "mul_plain" for op in new.ops),
                     const_before=len(fn.const_names), const_after=len(new.const_names))


def _static_memory(functions, ring_degree, const_count, aligned):
    """Explicit application EVKs plus coefficient plaintexts, excluding scratch and boot internals."""
    keys = set().union(*(f.rot_steps for f in functions))
    relinearize = any(op.op in ("square", "mul") for f in functions for op in f.ops)
    conjugate = any(op.op == "conjugate" for f in functions for op in f.ops)
    depth = max(f.max_depth for f in functions)
    # Q43/P11 dual uses four decomposition digits. Otherwise assume one
    # spare single-u64 level and two digits. An EVK digit is a pair of polys.
    q, p, digits, word = (43, 11, 4, 4) if aligned else (depth+2, (depth+3)//2, 2, 8)
    evk = (len(keys) + relinearize + conjugate) * 2 * digits * (q+p) * ring_degree * word
    constants = const_count * ring_degree * 8
    total = evk + constants
    hint = "streaming" if total > 68 * 2**30 else "auto" if total > 48 * 2**30 or aligned else "resident"
    return dict(evk_bytes=evk, constant_bytes=constants, total_bytes=total, residency_hint=hint,
                assumptions=dict(q_limbs=q, p_limbs=p, digits=digits, limb_bytes=word,
                                 constant_form="coeff_u64", excludes=["internal_boot_keys", "scratch", "ciphertexts"]))


def _apply_lazy_rescale(
    fn: ExportedFunction,
    output_vids: list[str],
    *,
    linear_only: bool = False,
    cc_levels: int = 1,
    deferred_leaves: set[str] | None = None,
) -> tuple[ExportedFunction, dict]:
    """Defer closed, same-depth linear reductions and rewrite this function's returns in place.

    When ``linear_only=True``, reduction trees that combine two or more distinct
    ciphertext-ciphertext (``mul`` / ``square``) polynomial power terms are left eager so
    high-degree Chebyshev/Remez activations stay inside Hefra Stage 1's steady scale drift band,
    while linear / conv / QKV BSGS reduction trees retain full lazy-rescale savings.
    """
    linear = {"add", "sub", "neg", "rotate", "conjugate"}
    by_id = {op.result: op for op in fn.ops}
    # Count operand occurrences.  add(t, t) consumes t twice in one instruction.
    uses = defaultdict(list)
    depth = {f"x{i}": 0 for i in fn.input_indices}
    pre = {}
    poly_origin: dict[str, str | None] = {f"x{i}": None for i in fn.input_indices}

    def _strip_rot(vid: str) -> str:
        while vid in by_id and by_id[vid].op in ("rotate", "neg", "conjugate"):
            vid = by_id[vid].args[0]
        return vid

    for op in fn.ops:
        args = op.args[:1] if op.op.endswith("_plain") else op.args
        for arg in args:
            uses[arg].append(op.result)
    for value in output_vids:
        uses[value].append(None)

    for op in fn.ops:
        args = op.args[:1] if op.op.endswith("_plain") else op.args
        d = max(depth[arg] for arg in args)
        depth[op.result] = 0 if op.op == "bootstrap" else d + (cc_levels if op.op in ("mul", "square") else int(op.op == "mul_plain"))
        if op.op in ("mul", "square"):
            poly_origin[op.result] = op.result
        elif op.op in ("rotate", "neg", "conjugate"):
            poly_origin[op.result] = poly_origin.get(args[0])
        else:
            poly_origin[op.result] = None
        if op.op == "mul_plain":
            pre[op.result] = d
        elif (
            op.op in linear
            and args[0] in pre
            and all(pre.get(a) == pre[args[0]] and len(uses[a]) == 1 for a in args)
        ):
            pre[op.result] = pre[args[0]]

    roots = {}
    deferred = 0
    skipped_poly = 0
    for root, d in pre.items():
        # A subsequent mul_plain starts another tree, even though it too is in pre.
        if by_id[root].op == "mul_plain" or all(pre.get(u) == d for u in uses[root]):
            continue
        tree, stack, leaves = set(), [root], 0
        leaf_poly_bases: set[str] = set()
        leaf_plain_bases: set[str] = set()
        while stack:
            vid = stack.pop()
            if vid in tree:
                continue
            tree.add(vid)
            if by_id[vid].op == "mul_plain":
                leaves += 1
                base = _strip_rot(by_id[vid].args[0])
                leaf_plain_bases.add(base)
                if poly_origin.get(base) is not None:
                    leaf_poly_bases.add(base)
            else:
                stack.extend(by_id[vid].args)
        if leaves >= 2 and all(len(uses[v]) == 1 and uses[v][0] in tree for v in tree if v != root):
            if linear_only and (len(leaf_poly_bases) >= 2 or (leaf_poly_bases and len(leaf_plain_bases) >= 2)):
                skipped_poly += 1
                continue
            roots[root] = f"{root}_rs"
            deferred += leaves
            if deferred_leaves is not None:
                deferred_leaves.update(v for v in tree if by_id[v].op == "mul_plain")

    ops = []
    for op in fn.ops:
        args = tuple(roots.get(a, a) for a in op.args)
        ops.append(replace(op, args=args) if args != op.args else op)
        if op.result in roots:
            ops.append(HefraOp(roots[op.result], "rescale_next", (op.result,)))
    output_vids[:] = [roots.get(v, v) for v in output_vids]
    return replace(fn, ops=tuple(ops)), {
        "enabled": True,
        "mode": "linear_only" if linear_only else "all",
        "rescale_roots": len(roots),
        "deferred_mul_plain_count": deferred,
        "skipped_poly_trees": skipped_poly,
    }


def _format_op(op: HefraOp) -> str:
    if op.op == "relin":
        return f"    {op.result} = fhe.relin({op.args[0]})"
    if op.op == "mod_drop":
        return f"    {op.result} = fhe.mod_drop({op.args[0]}, target_level={op.target_level})"
    if op.op == "rescale_next":
        return f"    {op.result} = fhe.rescale_next({op.args[0]})"
    if op.op == "conjugate":
        return f"    {op.result} = fhe.conjugate({op.args[0]})"
    if op.op == "add":
        return f"    {op.result} = fhe.add({op.args[0]}, {op.args[1]})"
    if op.op == "sub":
        return f"    {op.result} = fhe.sub({op.args[0]}, {op.args[1]})"
    if op.op == "neg":
        return f"    {op.result} = fhe.neg({op.args[0]})"
    if op.op == "mul":
        return f"    {op.result} = fhe.mul({op.args[0]}, {op.args[1]})"
    if op.op == "square":
        return f"    {op.result} = fhe.square({op.args[0]})"
    if op.op == "add_plain":
        return f"    {op.result} = fhe.add_plain({op.args[0]}, {op.args[1]})"
    if op.op == "sub_plain":
        return f"    {op.result} = fhe.sub_plain({op.args[0]}, {op.args[1]})"
    if op.op == "mul_plain":
        if op.pt_scale is not None:
            return f"    {op.result} = fhe.mul_plain({op.args[0]}, fhe.encode({op.args[1]}, scale={op.pt_scale:.17e}))"
        return f"    {op.result} = fhe.mul_plain({op.args[0]}, {op.args[1]})"
    if op.op == "rotate":
        return f"    {op.result} = fhe.rotate({op.args[0]}, {op.step})"
    if op.op == "bootstrap":
        if op.real_projection:
            return f"    {op.result} = fhe.bootstrap({op.args[0]}, target_level={op.target_level!r}, real_projection=True)"
        return f"    {op.result} = fhe.bootstrap({op.args[0]}, {op.target_level})"
    raise ValueError(f"Unsupported HefraOp: {op.op!r}")


def _render_python_module(
    *,
    slots: int,
    logN: int,
    functions: list[ExportedFunction],
    consts: dict[str, HefraConst],
    outputs_by_index: list[str],
    contracts: dict,
    inline_const_bytes: bool,
    input_types: list[str] | dict[str, str] | None = None,
    input_types_by_fn: dict[str, list[str] | dict[str, str] | None] | None = None,
) -> str:
    lines = [
        '"""Auto-generated by hefra-arranger-bridge from an arranger lowered program."""',
        "",
        "from pathlib import Path",
        "",
        "from hefra.dsl.native import Ciphertext, fhe, fhe_func",
        "",
        f"SLOTS = {slots}",
        f"LOG_N = {logN}",
        '_WEIGHTS = Path(__file__).resolve().parent / "weights"',
        "",
    ]

    for fn in functions:
        names = [f"x{i}" for i in fn.input_indices]
        params = ", ".join(f"{key}: Ciphertext" for key in names)
        bounds = ", ".join(f'"{key}": {contracts[key]!r}' for key in names)
        fn_types = input_types if input_types_by_fn is None else input_types_by_fn.get(fn.name)
        if fn_types is None:
            lines.append(f'@fhe_func(scheme="ckks", logN=LOG_N, input_bounds={{{bounds}}})')
        elif isinstance(fn_types, dict):
            sub_types = {f"x{i}": fn_types[f"x{i}"] for i in fn.input_indices if f"x{i}" in fn_types}
            lines.append(f'@fhe_func(scheme="ckks", logN=LOG_N, input_types={sub_types!r}, input_bounds={{{bounds}}})')
        else:
            sub_types = [fn_types[i] for i in fn.input_indices]
            lines.append(f'@fhe_func(scheme="ckks", logN=LOG_N, input_types={sub_types!r}, input_bounds={{{bounds}}})')
        lines.append(f"def {fn.name}({params}):")
        for cname in fn.const_names:
            c = consts[cname]
            path = f'_WEIGHTS / "{cname}.f64"'
            source = f"data=({path}).read_bytes()" if inline_const_bytes else f"path={path}"
            lines.append(
                f'    {cname} = fhe.const_raw("{cname}", {source}, '
                f'shape=(SLOTS,), sha256="{c.digest}")'
            )
        for op in fn.ops:
            lines.append(_format_op(op))
        out_vids = [outputs_by_index[i] for i in fn.output_indices]
        if len(out_vids) == 1:
            lines.append(f"    return {out_vids[0]}")
        else:
            lines.append(f"    return ({', '.join(out_vids)})")
        lines.append("")

    fn_names = ", ".join(f'"{fn.name}"' for fn in functions)
    lines.append(f"__all__ = [{fn_names}]")
    lines.append("")
    return "\n".join(lines)


def _export_recorded(
    backend: HefraBackend,
    output_dir: str | Path,
    *,
    name: str,
    input_layouts: list | None = None,
    output_layout=None,
    single_output_split: bool = False,
    lazy_rescale: bool = False,
    lazy_rescale_mode: str = "all",
    hoist_rotations: bool = False,
    fold_identities: bool = True,
    input_bound: float = 2.0,
    input_intervals: dict | list | None = None,
    input_bounds: dict | list | None = None,
    inline_const_bytes: bool | None = None,
    input_types: list[str] | dict[str, str] | None = None,
    bootstrap_q43_align: bool = False,
    q43_scale_mode: str = "ladder32",
    bootstrap_scales: list[float] | tuple[float, ...] | None = None,
    extra_metadata: dict | None = None,
) -> ExportBundle:
    if backend._outputs is None:
        raise BackendError("Backend outputs must be declared before exporting")
    if inline_const_bytes is not None and type(inline_const_bytes) is not bool:
        raise ValueError("inline_const_bytes must be a boolean or None")
    if q43_scale_mode != "ladder32":
        if q43_scale_mode != "high_prec40" or not bootstrap_q43_align:
            raise ValueError("q43_scale_mode must be ladder32 or high_prec40 with bootstrap_q43_align=True")
    resolved_inline = bool(bootstrap_q43_align) if inline_const_bytes is None else inline_const_bytes
    if q43_scale_mode == "high_prec40" and not resolved_inline:
        raise ValueError(
            "q43_scale_mode='high_prec40' requires inline_const_bytes=True (or None) "
            "so Gate 1A can verify unit rescale constants"
        )
    contracts = input_contracts(len(backend._inputs), input_bound, input_intervals=input_intervals,
                                input_bounds=input_bounds)
    # Retain the scalar envelope for v1 consumers. Per-port contracts are authoritative.
    envelope = max((max(map(abs, endpoints(b))) for b in contracts.values()), default=input_bound)
    _validate_ident(name)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    weights_dir = root / "weights"
    weights_dir.mkdir(exist_ok=True)

    n_out = len(backend._outputs)
    if single_output_split and n_out > 1:
        functions = [
            _slice_backend(backend, (i,), f"{name}_out{i}")
            for i in range(n_out)
        ]
    else:
        functions = [_slice_backend(backend, tuple(range(n_out)), name)]

    output_vids = [c.vid for c in backend._outputs]
    caller_input_types = input_types
    fn_input_types: dict[str, list[str] | dict[str, str] | None] = {}
    hoist_stats = {}
    lazy_stats = {}
    q43_stats = {}
    fold_stats = {}
    cc_levels = 2 if q43_scale_mode == "high_prec40" else 1
    for index, fn in enumerate(functions):
        h_stats = {"enabled": False, "hoisted_rotations_saved": 0, "hoisted_linear_ops_saved": 0}
        if hoist_rotations:
            returns = [output_vids[i] for i in fn.output_indices]
            fn, h_stats = _apply_shared_rotation_hoisting(fn, returns)
            functions[index] = fn
            for i, vid in zip(fn.output_indices, returns, strict=True):
                output_vids[i] = vid
        hoist_stats[fn.name] = h_stats
        if fold_identities:
            returns = [output_vids[i] for i in fn.output_indices]
            fn, fold_stats[fn.name] = _fold_identities(
                fn, returns, backend, lazy=lazy_rescale, linear_only=lazy_rescale_mode == "linear_only",
                cc_levels=cc_levels)
            functions[index] = fn
            for i, vid in zip(fn.output_indices, returns, strict=True):
                output_vids[i] = vid
        stats = {"enabled": False, "rescale_roots": 0, "deferred_mul_plain_count": 0}
        if lazy_rescale:
            if lazy_rescale_mode not in ("all", "linear_only"):
                raise ValueError(f"lazy_rescale_mode must be 'all' or 'linear_only', got {lazy_rescale_mode!r}")
            returns = [output_vids[i] for i in fn.output_indices]
            functions[index], stats = _apply_lazy_rescale(
                fn, returns, linear_only=(lazy_rescale_mode == "linear_only"), cc_levels=cc_levels,
            )
            for i, vid in zip(fn.output_indices, returns, strict=True):
                output_vids[i] = vid
        lazy_stats[fn.name] = stats
        if bootstrap_q43_align:
            from .q43_align import apply_q43_bootstrap_alignment

            returns = [output_vids[i] for i in fn.output_indices]
            functions[index], resolved_types, q_info = apply_q43_bootstrap_alignment(
                functions[index], returns, backend,
                boot_scales=bootstrap_scales, input_types=caller_input_types, q43_scale_mode=q43_scale_mode,
            )
            fn_input_types[fn.name] = resolved_types
            q43_stats[fn.name] = q_info
        else:
            fn_input_types[fn.name] = caller_input_types
            q43_stats[fn.name] = {"enabled": False}

    live_const_names: set[str] = set()
    for fn in functions:
        live_const_names.update(fn.const_names)

    total_const_bytes = 0
    for cname in sorted(live_const_names):
        c = backend.consts[cname]
        (weights_dir / f"{cname}.f64").write_bytes(c.raw_bytes)
        total_const_bytes += len(c.raw_bytes)

    module_path = root / f"{name}.py"
    source = _render_python_module(
        slots=backend.slots,
        logN=backend.logN,
        functions=functions,
        consts=backend.consts,
        outputs_by_index=output_vids,
        contracts=contracts,
        inline_const_bytes=resolved_inline,
        input_types_by_fn=fn_input_types,
    )
    module_path.write_text(source, encoding="utf-8")

    fn_records = []
    for fn in functions:
        fn_records.append(
            {
                "name": fn.name,
                "input_indices": list(fn.input_indices),
                "output_indices": list(fn.output_indices),
                "op_count": len(fn.ops),
                "mul_cp_count": sum(op.op == "mul_plain" for op in fn.ops),
                "const_count": len(fn.const_names),
                "rot_steps": list(fn.rot_steps),
                "rot_key_count": len(fn.rot_steps),
                "max_depth": fn.max_depth,
                "bootstrap_count": sum(1 for op in fn.ops if op.op == "bootstrap"),
                "bootstrap_real_projection": any(op.op == "bootstrap" and op.real_projection for op in fn.ops),
                "q43_bootstrap_aligned": bool(q43_stats[fn.name].get("enabled", False)),
                "q43_alignment": q43_stats[fn.name],
                "lazy_rescale": lazy_stats[fn.name],
                "rotation_hoisting": hoist_stats[fn.name],
                "identity_folding": fold_stats.get(fn.name),
                "hvm1_checks": {
                    "single_output": len(fn.output_indices) == 1,
                    "args_within_64": len(fn.input_indices) <= _HVM1_MAX_REGS,
                    "ops_within_8192": len(fn.ops) <= _LEGACY_HVM1_MAX_INSTR,
                },
                "hvm1_limits": {
                    "multi_output": len(fn.output_indices) > 1,
                    "args_within_64": len(fn.input_indices) <= _HVM1_MAX_REGS,
                    "outputs_within_64": len(fn.output_indices) <= _HVM1_MAX_REGS,
                    "source_ops": len(fn.ops),
                    "legacy_ops_within_8192": len(fn.ops) <= _LEGACY_HVM1_MAX_INSTR,
                },
            }
        )

    memory = _static_memory(functions, 1 << backend.logN, len(live_const_names), bootstrap_q43_align)
    manifest = {
        "format": "hefra-arranger-bridge-v1",
        "module_file": module_path.name,
        "weights_dir": "weights",
        "slots": backend.slots,
        "logN": backend.logN,
        "ring_degree": 1 << backend.logN,
        "input_bound": envelope or float(input_bound),
        "input_bounds": contracts,
        "const_source_mode": "data" if resolved_inline else "path",
        "q43_scale_mode": q43_scale_mode if bootstrap_q43_align else None,
        "single_output_split": bool(single_output_split and n_out > 1),
        "total_inputs": len(backend._inputs),
        "total_outputs": n_out,
        "total_const_files": len(live_const_names),
        "total_const_bytes": total_const_bytes,
        "static_memory": memory,
        "residency_hint": memory["residency_hint"],
        "stats": backend.stats(),
        "functions": fn_records,
        "input_layouts": None if input_layouts is None else [layout_record(lay) for lay in input_layouts],
        "output_layout": (
            None if output_layout is None
            else [layout_record(lay) for lay in output_layout] if isinstance(output_layout, (list, tuple))
            else layout_record(output_layout)
        ),
    }
    if bootstrap_q43_align and not resolved_inline:
        manifest["const_source_limitation"] = (
            "inline_const_bytes=False emits path= constants; current Stage 1 Gate 1A derives "
            "constant intervals only from inline data= sources and rejects Q43 bootstrap input domains. "
            "Omit inline_const_bytes (defaults to True when bootstrap_q43_align=True) or pass "
            "inline_const_bytes=True for Stage 1 domain checks."
        )
    if extra_metadata:
        manifest["metadata"] = extra_metadata

    manifest_path = root / "layout_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ExportBundle(
        root=root,
        module_path=module_path,
        weights_dir=weights_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def export_callable(
    fn,
    *,
    slots: int,
    n_inputs: int,
    output_dir: str | Path,
    name: str,
    input_layouts: list | None = None,
    output_layout=None,
    single_output_split: bool = False,
    lazy_rescale: bool = False,
    lazy_rescale_mode: str = "all",
    hoist_rotations: bool = False,
    fold_identities: bool = True,
    allow_bootstrap: bool = False,
    bootstrap_target_level: int | None = None,
    bootstrap_real_projection: bool = False,
    bootstrap_q43_align: bool = False,
    q43_scale_mode: str = "ladder32",
    bootstrap_scales: list[float] | tuple[float, ...] | None = None,
    input_bound: float = 2.0,
    input_intervals: dict | list | None = None,
    input_bounds: dict | list | None = None,
    inline_const_bytes: bool | None = None,
    input_types: list[str] | dict[str, str] | None = None,
    extra_metadata: dict | None = None,
) -> ExportBundle:
    """Trace any arranger Backend callable (backend, *inputs) -> outputs and export to hefra DSL.

    When ``inline_const_bytes`` is ``None`` (the default), constants are emitted inline via
    ``data=`` if ``bootstrap_q43_align=True`` so Stage 1 Gate 1A can propagate intervals across
    Q43 alignment products, and via ``path=`` otherwise. Explicitly passing
    ``inline_const_bytes=False`` with ``bootstrap_q43_align=True`` (``ladder32`` only) keeps
    ``path=`` constants on disk, which current Stage 1 Gate 1A treats as unbounded at bootstrap
    sites; omit ``inline_const_bytes`` or pass ``inline_const_bytes=True`` for Stage 1 domain
    verification.
    """
    backend = HefraBackend(
        slots,
        allow_bootstrap=allow_bootstrap,
        bootstrap_target_level=bootstrap_target_level,
        bootstrap_real_projection=bootstrap_real_projection,
    )
    xs = [backend.input(i) for i in range(n_inputs)]
    outs = fn(backend, *xs)
    outs_list = list(outs) if isinstance(outs, (list, tuple)) else [outs]
    backend.output(outs_list)
    return _export_recorded(
        backend,
        output_dir,
        name=name,
        input_layouts=input_layouts,
        output_layout=output_layout,
        single_output_split=single_output_split,
        lazy_rescale=lazy_rescale,
        lazy_rescale_mode=lazy_rescale_mode,
        hoist_rotations=hoist_rotations,
        fold_identities=fold_identities,
        input_bound=input_bound,
        input_intervals=input_intervals,
        input_bounds=input_bounds,
        inline_const_bytes=inline_const_bytes,
        input_types=input_types,
        bootstrap_q43_align=bootstrap_q43_align,
        q43_scale_mode=q43_scale_mode,
        bootstrap_scales=bootstrap_scales,
        extra_metadata=extra_metadata,
    )


def export_ptdsl_program(
    program_text: str,
    weights: dict,
    *,
    output_dir: str | Path,
    name: str,
    approximations: dict | None = None,
    single_output_split: bool = False,
    lazy_rescale: bool = False,
    lazy_rescale_mode: str = "all",
    hoist_rotations: bool = False,
    fold_identities: bool = True,
    allow_bootstrap: bool = False,
    bootstrap_target_level: int | None = None,
    bootstrap_real_projection: bool = False,
    bootstrap_input_level: int | None = None,
    bootstrap_q43_align: bool = False,
    q43_scale_mode: str = "ladder32",
    bootstrap_scales: list[float] | tuple[float, ...] | None = None,
    refresh_plan: dict | None = None,
    input_bound: float = 2.0,
    input_intervals: dict | list | None = None,
    input_bounds: dict | list | None = None,
    inline_const_bytes: bool | None = None,
    input_types: list[str] | dict[str, str] | None = None,
) -> ExportBundle:
    """Lower PT-DSL, optionally replaying an Arranger plan on the same program.

    Setting bootstrap_input_level requests a strict mod_drop before each refresh.
    Setting bootstrap_q43_align inserts Q43/P11 real-projection scale alignment
    (level 4 -> 3 at exact 2^40 scale, |x| <= 1 via bootstrap_scales) and post-boot
    landing onto Q43_WORK_LEVEL (level 18).

    When ``inline_const_bytes`` is ``None`` (the default), ``bootstrap_q43_align=True`` emits
    inline ``data=`` constants so Stage 1 Gate 1A can derive bootstrap input bounds, while
    non-Q43 exports keep ``path=`` constants. Explicitly passing ``inline_const_bytes=False``
    with ``bootstrap_q43_align=True`` (``ladder32`` only) leaves constants as ``path=`` sources,
    which current Stage 1 Gate 1A treats as unbounded; omit ``inline_const_bytes`` or pass
    ``inline_const_bytes=True`` for Stage 1 domain verification.
    """
    from arranger.dsl.parser import parse
    from arranger.dsl.typecheck import check
    from arranger.lower import _pack_layout, lower

    if bootstrap_q43_align and bootstrap_input_level not in (None, 3):
        raise ValueError("bootstrap_q43_align requires bootstrap_input_level=None or 3")

    program = parse(program_text)
    checked = check(program, {k: v.shape for k, v in weights.items()})
    errors = [d for d in checked.diags if getattr(d, "severity", "error") == "error"]
    if errors:
        raise ValueError(f"ptdsl typecheck failed: {errors}")

    in_lays = []
    for param in program.params:
        packs = [op for op in program.ops if op.kind == "pack" and op.inputs == (param.name,)]
        if len(packs) == 1:
            in_lays.append(_pack_layout(packs[0], param.shape, program.header.slots))
        elif len(packs) > 1:
            raise ValueError(f"parameter {param.name!r} has multiple pack statements")

    backend = HefraBackend(
        program.header.slots,
        allow_bootstrap=allow_bootstrap,
        bootstrap_target_level=bootstrap_target_level,
        bootstrap_real_projection=bootstrap_real_projection,
        bootstrap_input_level=None if bootstrap_q43_align else bootstrap_input_level,
    )
    active = backend
    if refresh_plan is not None:
        from arranger.backends import RefreshBackend

        active = RefreshBackend(backend, policy="plan", plan=refresh_plan, **refresh_plan["levels"])
    _, out_layouts = lower(program, weights, active, frozen_approximations=approximations)
    if refresh_plan is not None and active.stats()["boots"] != refresh_plan["boots"]:
        raise BackendError("Refresh count differs from the Arranger plan")
    out_lay = out_layouts[0] if len(out_layouts) == 1 else out_layouts

    return _export_recorded(
        backend,
        output_dir,
        name=name,
        input_layouts=in_lays or None,
        output_layout=out_lay,
        single_output_split=single_output_split,
        lazy_rescale=lazy_rescale,
        lazy_rescale_mode=lazy_rescale_mode,
        hoist_rotations=hoist_rotations,
        fold_identities=fold_identities,
        input_bound=input_bound,
        input_intervals=input_intervals,
        input_bounds=input_bounds,
        inline_const_bytes=inline_const_bytes,
        input_types=input_types,
        bootstrap_q43_align=bootstrap_q43_align,
        q43_scale_mode=q43_scale_mode,
        bootstrap_scales=bootstrap_scales,
        extra_metadata={
            "ptdsl_name": program.name, "ptdsl_slots": program.header.slots,
            "source_map": [
                {"start": backend.statement_starts[op.id], "line": op.lineno, "op": op.kind,
                 "output": op.outputs[0]}
                for op in program.ops if op.id in backend.statement_starts
            ],
        },
    )
