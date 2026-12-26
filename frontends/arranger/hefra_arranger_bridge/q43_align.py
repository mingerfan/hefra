"""Q43/P11 real-projection bootstrap scale and amplitude alignment for hefra Stage 1."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from arranger.backends.base import BackendError, _Plain

from .backend import HefraBackend, HefraOp

# Exact audited Q43/P11 working prime ladder matching benchmarks/resnet20_native/scale_plan.py
# and benchmarks/ckks_bootstrap/wide.py.
Q43_Q: tuple[int, ...] = (
    4255252481, 4255645697, 4258922497, 4260364289, 4261675009, 4264427521, 4265476097, 4266393601,
    4215144449, 4216455169, 4216717313, 4217241601, 4221566977, 4222222337, 4224188417, 4224581633,
    4230086657, 4231004161, 4233756673, 4237557761, 4238737409, 270794753, 272760833, 4235591681,
    2135162881, 4272291841, 4272685057, 1040056321, 2135818241, 4273340417, 2142502913, 4274126849,
    4276092929, 2144468993, 2146041857, 2146959361, 4277403649, 4279369729, 2147352577, 4280025089,
    4280156161, 4281204737, 1038745601,
)
Q43_PREFIX: tuple[int, ...] = tuple(i for i in range(2, 44) if i not in (3, 40))

Q43_ENTRY_LEVEL = 3       # Q6: S2C-first real-projection bootstrap input level
Q43_ALIGN_LEVEL = 4       # Q7: single-step scale + attenuation entry level
Q43_EXIT_LEVEL = 21       # Q24: S2C-first real-projection bootstrap output level
Q43_WORK_LEVEL = 18       # Q21: top of uniform 32-bit prime block (L18..L4)
Q43_HIGH_INPUT_LEVEL = 36 # Q39: fallback high input level for deep initial segments
Q43_USABLE_DEPTH = Q43_WORK_LEVEL - Q43_ALIGN_LEVEL  # 14 usable multiplicative levels per refresh

Q43_BOOT_SCALE = float(2**40)
Q43_BOTTOM_SCALE = float(2**40)
Q43_POST_SCALE_1 = float(2**26)
Q43_B_MIN = 25.0
Q43_DRIFT_BAND = 12.0
Q43_HIGH_SCALE = float(2**38)
Q43_SCALE_MODES = {"ladder32": Q43_DRIFT_BAND, "high_prec40": 2.0}
Q43_REL_TOL = 8.0 * 2.0**-52


def _build_divisors_and_ladder() -> tuple[tuple[float | None, ...], tuple[float, ...]]:
    divs: list[float | None] = [None]
    for idx in range(1, len(Q43_PREFIX)):
        lo, hi = Q43_PREFIX[idx - 1], Q43_PREFIX[idx]
        divs.append(math.prod(Q43_Q[lo:hi]) / 1.0)
    ladder: list[float] = [Q43_BOTTOM_SCALE]
    for idx in range(1, len(Q43_PREFIX)):
        d = divs[idx]
        assert d is not None
        ladder.append(math.sqrt(d * ladder[-1]))
    return tuple(divs), tuple(ladder)


Q43_DIVISORS, Q43_LADDER = _build_divisors_and_ladder()


def q43_port_type(level: int, scale: float | None = None) -> str:
    """Format an explicit Hefra Stage 1 ciphertext port type on the Q43 ladder."""
    if not (0 <= level < len(Q43_PREFIX)):
        raise ValueError(f"Q43 level {level} outside [0, {len(Q43_PREFIX) - 1}]")
    s = Q43_LADDER[level] if scale is None else float(scale)
    return f"!fhe.ct<ctx=@ctx0, keyset=@ks0, level={int(level)}, ncomp=2, scale={s:.17e}:f64>"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= Q43_REL_TOL * max(a, b)


def _pow2_scale(peak: float, margin: float = 1.5) -> float:
    if not math.isfinite(peak) or peak < 0.0:
        raise ValueError(f"Bootstrap peak must be finite and nonnegative, got {peak!r}")
    if not math.isfinite(margin) or margin < 1.0:
        raise ValueError(f"Bootstrap safety margin must be >= 1.0, got {margin!r}")
    limit = float(peak) * float(margin)
    if limit <= 1.0:
        return 1.0
    return float(1 << math.ceil(math.log2(limit)))


def calibrate_bootstrap_scales(
    program_text: str,
    weights: dict,
    calibration_inputs: Sequence[np.ndarray] | dict[str, np.ndarray],
    *,
    refresh_plan: dict | None = None,
    approximations: dict | None = None,
    margin: float = 1.5,
) -> dict:
    """Measure per-bootstrap max |x| on training-only calibration samples and return power-of-2 scales.

    Each returned scale B_i is an exact power of 2 >= 1.0 so that (x * (1/B_i)) stays inside [-1, 1]
    at real-projection Q43 bootstrap entry and restoring (* B_i) introduces zero floating-point rounding
    error in ideal simulation.
    """
    from arranger.backends import MockBackend, RefreshBackend
    from arranger.dsl.parser import parse
    from arranger.lower import lower, pack_inputs

    program = parse(program_text)
    param_names = [p.name for p in program.params]
    if isinstance(calibration_inputs, dict):
        sample_count = len(calibration_inputs[param_names[0]])
        inputs_list = [np.asarray(calibration_inputs[name], dtype=np.float64) for name in param_names]
    else:
        if len(param_names) != 1:
            raise ValueError("Sequence calibration_inputs requires a single-input program")
        arr = np.asarray(calibration_inputs, dtype=np.float64)
        if arr.ndim == len(program.params[0].shape) - 1:
            arr = arr[None, ...]
        sample_count = int(arr.shape[0])
        inputs_list = [arr]
    if sample_count <= 0:
        raise ValueError("At least one calibration sample is required to calibrate bootstrap scales")

    peaks: list[float] = []

    class _PeakProbeBackend(MockBackend):
        def __init__(self, slots: int, batch: int):
            super().__init__(slots, batch=batch)
            self._boot_idx = 0

        def _apply(self, kind: str, left, right=None, *, step=None):
            if kind == "boot":
                idx = self._boot_idx
                self._boot_idx += 1
                arr = np.asarray(left.value, dtype=np.float64)
                val = float(np.max(np.abs(arr))) if arr.size else 0.0
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite activation reached bootstrap site {idx}")
                if idx == len(peaks):
                    peaks.append(val)
                else:
                    peaks[idx] = max(peaks[idx], val)
            return super()._apply(kind, left, right, step=step)

    packed_per_sample = [
        pack_inputs(program, [arr[i : i + 1] for arr in inputs_list])
        for i in range(sample_count)
    ]
    batched_packed = [
        np.concatenate([sample[j] for sample in packed_per_sample], axis=0)
        for j in range(len(packed_per_sample[0]))
    ]
    mock = _PeakProbeBackend(program.header.slots, batch=sample_count)
    mock.bind(batched_packed)
    active = mock
    if refresh_plan is not None:
        active = RefreshBackend(mock, policy="plan", plan=refresh_plan, **refresh_plan["levels"])
    lower(program, weights, active, frozen_approximations=approximations)
    if refresh_plan is not None and active.stats()["boots"] != refresh_plan["boots"]:
        raise BackendError("Calibration refresh count differs from the Arranger plan")

    scales = [_pow2_scale(p, margin=margin) for p in peaks]
    return {
        "margin": float(margin),
        "sample_count": sample_count,
        "raw_peaks": peaks,
        "scales": scales,
    }


def _find_explicit_and_rescales(ops: tuple[HefraOp, ...], output_vids: list[str]) -> tuple[set[str], set[str]]:
    """Mirror Stage 1 _Plan._application_edges to identify deferred mul_plain ops."""
    linear = {"add", "sub", "neg", "rotate", "conjugate"}
    products = {"mul_plain", "mul", "square"}
    pre: set[str] = set()
    uses: dict[str, list[tuple[str | None, int]]] = {}
    direct: set[tuple[str | None, int]] = set()
    rescales: set[str] = set()

    for op in ops:
        ct_args = op.args[:1] if op.op.endswith("_plain") else op.args
        if op.op in products or (op.op in linear and all(a in pre for a in ct_args)):
            pre.add(op.result)
        if op.op == "rescale_next":
            rescales.add(ct_args[0])
        for idx, arg in enumerate(ct_args):
            uses.setdefault(arg, []).append((op.result, idx))
            if op.op in ("rescale_next", "mod_drop"):
                direct.add((op.result, idx))
    for out_vid in output_vids:
        uses.setdefault(out_vid, []).append((None, 0))

    for op in reversed(ops):
        if op.op in linear and op.result in pre:
            edges = uses.get(op.result, ())
            if edges and all(e in direct for e in edges):
                ct_args = op.args[:1] if op.op.endswith("_plain") else op.args
                for idx in range(len(ct_args)):
                    direct.add((op.result, idx))
                if op.result in rescales:
                    rescales.update(ct_args)

    explicit = {v for v, edges in uses.items() if edges and all(e in direct for e in edges)}
    return explicit, rescales


def _first_segment_depth(fn, output_vids: list[str], cc_levels=1) -> int:
    """Maximum multiplicative depth reachable from function inputs before any bootstrap."""
    depths: dict[str, int] = {f"x{i}": 0 for i in fn.input_indices}
    pre_boot: set[str] = set(depths)
    peak = 0
    for op in fn.ops:
        ct_args = op.args[:1] if op.op.endswith("_plain") else op.args
        if op.op == "bootstrap":
            if ct_args[0] in pre_boot:
                peak = max(peak, depths[ct_args[0]])
            depths[op.result] = 0
            continue
        d = max(depths[a] for a in ct_args) + (
            cc_levels if op.op in ("mul", "square") else int(op.op == "mul_plain"))
        depths[op.result] = d
        if all(a in pre_boot for a in ct_args):
            pre_boot.add(op.result)
            peak = max(peak, d)
    for vid in output_vids:
        if vid in pre_boot:
            peak = max(peak, depths[vid])
    return peak


def _parse_input_type(spec: str) -> tuple[int, float]:
    import re

    m_lvl = re.search(r"level\s*=\s*(\d+)", spec)
    m_sc = re.search(r"scale\s*=\s*([0-9eE.+-]+)", spec)
    if not m_lvl or not m_sc:
        raise ValueError(f"Cannot parse Q43 level/scale from input_type {spec!r}")
    return int(m_lvl.group(1)), float(m_sc.group(1))


def _high_precision_product(op, state, deferred, scalar_const):
    """Emit a steady 2^38 product or a deferred diagonal on the 32-bit prime block."""
    vid = op.result
    plain = op.op == "mul_plain"
    args = op.args[:1] if plain else op.args
    level = min(state[a][0] for a in args)
    drop = 1 if plain else 2
    if level - drop < Q43_ALIGN_LEVEL or level > Q43_WORK_LEVEL:
        raise BackendError(f"high_prec40 {vid} needs {drop} level(s) at L{level}, reserve L4 for refresh")
    if any(not _close(state[a][1], Q43_HIGH_SCALE) for a in args):
        raise BackendError(f"high_prec40 {vid} needs steady operands at 2^38")

    div = Q43_DIVISORS[level]
    if plain:
        if op.pt_scale is not None and op.pt_scale != div:
            raise BackendError(f"high_prec40 {vid} requires plaintext scale divisor({level})")
        scale = state[args[0]][1] * div
        if deferred:
            return [replace(op, pt_scale=div)], (level, scale)
        raw = vid + "_raw"
        return [replace(op, result=raw, pt_scale=div),
                HefraOp(vid, "rescale_next", (raw,))], (level - 1, scale / div)

    # At S=2^40, two ~32-bit primes would leave <25 bits for the unit.
    # S=2^38 fits the tight 2-bit drift band and leaves ~26 bits.
    div2 = Q43_DIVISORS[level - 1]
    raw_scale = state[args[0]][1] * state[args[-1]][1]
    lift = (div * div2) / (raw_scale / Q43_HIGH_SCALE)
    if math.log2(lift) < Q43_B_MIN:
        raise BackendError(f"high_prec40 {vid} unit scale below b_min")
    raw, rel, unit, mid = (vid + suffix for suffix in ("_raw", "_rel", "_unit", "_mid"))
    ops = [replace(op, result=raw), HefraOp(rel, "relin", (raw,)),
           HefraOp(unit, "mul_plain", (rel, scalar_const(1.)), pt_scale=lift),
           HefraOp(mid, "rescale_next", (unit,)), HefraOp(vid, "rescale_next", (mid,))]
    # Mirror the two IEEE binary64 quotients checked by Stage 1.
    steady = ((raw_scale * lift) / div) / div2
    if not _close(steady, Q43_HIGH_SCALE):
        raise BackendError(f"high_prec40 {vid} unit lift failed to recover the working scale")
    return ops, (level - 2, steady)


def apply_q43_bootstrap_alignment(
    fn,
    output_vids: list[str],
    backend: HefraBackend,
    *,
    boot_scales: Sequence[float] | None = None,
    q43_scale_mode: str = "ladder32",
    input_types: list[str] | dict[str, str] | None = None,
) -> tuple[object, list[str] | dict[str, str], dict]:
    """Rewrite bootstrap sites in ``fn`` for Q43/P11 real-projection Stage 1 compatibility.

    ``ladder32`` consumes one level per product. ``high_prec40`` keeps a
    38-bit work scale, with a unit lift and two rescales for each CT product.
    Both use the 40-bit bootstrap interface and reserve L4 for attenuation.

    Pre-bootstrap (l_in -> 4 -> 3):
        Drops to level 4 (when l_in > 4) and multiplies by ``fhe.encode(1/B_i, scale=S_align)``
        so Stage 1 auto-rescales into level 3 (Q6) at exact 2^40 scale and |x| <= 1.0.
    Post-bootstrap (ladder32: 21 -> 20 -> 19 -> 18):
        Restores ``* B_i`` at scale 2^26 (L21 -> L20), aligns onto ``Q43_LADDER[18]`` (L20 -> L19),
        and drops the remaining 28-bit prime Q22 (L19 -> L18), providing 14 uniform 32-bit levels
        (L18..L4) before the next refresh. In high_prec40 the restore directly
        targets 2^38 at L20, followed by mod_drop to L18.
    """
    if q43_scale_mode not in Q43_SCALE_MODES:
        raise ValueError(f"unknown q43_scale_mode={q43_scale_mode!r}")
    high = q43_scale_mode == "high_prec40"
    boot_total = sum(1 for op in fn.ops if op.op == "bootstrap")
    if boot_total == 0:
        raise BackendError("Q43 bootstrap alignment requested on a function with zero bootstrap ops")

    if boot_scales is None:
        scales_list = [1.0] * boot_total
    else:
        scales_list = [float(s) for s in boot_scales]
        if len(scales_list) != boot_total:
            raise ValueError(
                f"bootstrap_scales length {len(scales_list)} != bootstrap_count {boot_total}"
            )
        for idx, s in enumerate(scales_list):
            if not math.isfinite(s) or s < 1.0:
                raise ValueError(f"bootstrap_scales[{idx}] must be finite and >= 1.0, got {s!r}")

    first_depth = _first_segment_depth(fn, output_vids, 2 if high else 1)
    resolved_input_types: list[str] | dict[str, str]
    if input_types is None:
        if first_depth <= Q43_USABLE_DEPTH:
            in_level = Q43_WORK_LEVEL
        elif high:
            raise BackendError(f"high_prec40 initial depth {first_depth} exceeds {Q43_USABLE_DEPTH} levels")
        elif first_depth <= Q43_HIGH_INPUT_LEVEL - Q43_ALIGN_LEVEL:
            in_level = Q43_HIGH_INPUT_LEVEL
        else:
            raise BackendError(
                f"Initial segment depth {first_depth} exceeds Q43 max input depth "
                f"{Q43_HIGH_INPUT_LEVEL - Q43_ALIGN_LEVEL}"
            )
        work_scale = Q43_HIGH_SCALE if high else Q43_LADDER[in_level]
        port_str = q43_port_type(in_level, work_scale)
        resolved_input_types = {f"x{i}": port_str for i in fn.input_indices}
        state: dict[str, tuple[int, float]] = {
            f"x{i}": (in_level, work_scale) for i in fn.input_indices
        }
    else:
        resolved_input_types = input_types
        state = {}
        for i in fn.input_indices:
            spec = input_types[f"x{i}"] if isinstance(input_types, dict) else input_types[i]
            state[f"x{i}"] = _parse_input_type(spec)
        in_level = state[f"x{fn.input_indices[0]}"][0]

    if high and any(lv != Q43_WORK_LEVEL or s != Q43_HIGH_SCALE for lv, s in state.values()):
        raise BackendError("high_prec40 requires L18 inputs at 2^38")
    explicit, rescales = _find_explicit_and_rescales(fn.ops, output_vids)
    # Track SSA values that may carry a raw unrescaled product in Stage 1 (_Plan.products).
    # Passing such a value directly to fhe.mod_drop selects the raw product via _Plan.direct;
    # inserting a zero-cost add_plain(..., 0.0) barrier forces Stage 1 to read the managed CT2.
    raw_product_vids: set[str] = set()
    scalar_consts: dict[float, str] = {}
    new_const_names = list(fn.const_names)
    seen_consts = set(new_const_names)

    def _scalar_const(val: float) -> str:
        val = float(val)
        if val not in scalar_consts:
            cname = backend._register_const(backend.const(np.full(backend.slots, val, dtype=np.float64)))
            scalar_consts[val] = cname
            if cname not in seen_consts:
                seen_consts.add(cname)
                new_const_names.append(cname)
        return scalar_consts[val]

    def _repair(level: int, scale: float, target_scale: float) -> tuple[int, float]:
        div = Q43_DIVISORS[level]
        assert div is not None
        s_pt = (div * target_scale) / scale
        if math.log2(s_pt) < Q43_B_MIN:
            raise BackendError(
                f"Q43 Stage 1 repair at level {level} requires pt scale 2^{math.log2(s_pt):.2f} < b_min ({Q43_B_MIN})"
            )
        return level - 1, (scale * s_pt) / div

    def _align_pair(a: tuple[int, float], b: tuple[int, float]) -> tuple[int, float]:
        (l, s), (k, t) = a, b
        if l < k:
            l, s, k, t = k, t, l, s
        if _close(s, t):
            return k, max(s, t)
        if l > k:
            _, s_rep = _repair(k + 1, s, t)
            return k, max(s_rep, t)
        if l <= 0:
            raise BackendError("Q43 align failed at level 0")
        target = Q43_LADDER[l - 1]
        _, s_x = _repair(l, s, target)
        _, s_y = _repair(l, t, target)
        return l - 1, max(s_x, s_y)

    alias: dict[str, str] = {}
    new_ops: list[HefraOp] = []
    boot_idx = 0
    boot_entry_levels: list[int] = []
    boot_entry_scales_log2: list[float] = []
    boot_pre_levels: list[int] = []
    min_work_level = in_level

    def _res(vid: str) -> str:
        while vid in alias:
            vid = alias[vid]
        return vid

    for op in fn.ops:
        mapped_args = tuple(_res(a) for a in op.args)
        if op.op == "bootstrap":
            src_vid = mapped_args[0]
            l_in, s_in = state[src_vid]
            boot_pre_levels.append(l_in)
            if l_in < Q43_ALIGN_LEVEL:
                raise BackendError(
                    f"Q43 bootstrap site {boot_idx} arrived at level {l_in} < {Q43_ALIGN_LEVEL} "
                    f"(segment consumed more than {Q43_USABLE_DEPTH} multiplicative levels)"
                )
            min_work_level = min(min_work_level, l_in)
            scale_factor = scales_list[boot_idx]
            boot_idx += 1

            cur_vid, cur_l, cur_s = src_vid, l_in, s_in
            div4 = Q43_DIVISORS[Q43_ALIGN_LEVEL]
            assert div4 is not None
            s_align = (div4 * Q43_BOOT_SCALE) / cur_s
            if math.log2(s_align) < Q43_B_MIN + 0.5:
                # Unexpectedly high upstream scale: step down to L4 on the canonical ladder first.
                if cur_l < Q43_ALIGN_LEVEL + 1:
                    raise BackendError(
                        f"Q43 bootstrap site {boot_idx - 1} has scale 2^{math.log2(cur_s):.2f} at level {cur_l} "
                        "without room for a 2-step scale repair"
                    )
                if cur_l > Q43_ALIGN_LEVEL + 1:
                    drop5 = f"{op.result}_q43_d5"
                    new_ops.append(HefraOp(drop5, "mod_drop", (cur_vid,), target_level=Q43_ALIGN_LEVEL + 1))
                    cur_vid, cur_l = drop5, Q43_ALIGN_LEVEL + 1
                    state[cur_vid] = (cur_l, cur_s)
                k_one_pre = _scalar_const(1.0)
                step4 = f"{op.result}_q43_s4"
                new_ops.append(HefraOp(step4, "mul_plain", (cur_vid, k_one_pre)))
                cur_l, cur_s = _repair(cur_l, cur_s, Q43_LADDER[Q43_ALIGN_LEVEL])
                cur_vid = step4
                state[cur_vid] = (cur_l, cur_s)
                s_align = (div4 * Q43_BOOT_SCALE) / cur_s

            if cur_l > Q43_ALIGN_LEVEL:
                if cur_vid in raw_product_vids:
                    k_zero = _scalar_const(0.0)
                    barrier_vid = f"{op.result}_q43_ct2"
                    new_ops.append(HefraOp(barrier_vid, "add_plain", (cur_vid, k_zero)))
                    state[barrier_vid] = (cur_l, cur_s)
                    cur_vid = barrier_vid
                drop4 = f"{op.result}_q43_d4"
                new_ops.append(HefraOp(drop4, "mod_drop", (cur_vid,), target_level=Q43_ALIGN_LEVEL))
                cur_vid, cur_l = drop4, Q43_ALIGN_LEVEL
                state[cur_vid] = (cur_l, cur_s)

            if math.log2(s_align) < Q43_B_MIN:
                raise BackendError(
                    f"Q43 bootstrap site {boot_idx - 1} align pt scale 2^{math.log2(s_align):.2f} < b_min"
                )
            k_atten = _scalar_const(1.0 / scale_factor)
            pre_raw = f"{op.result}_q43_in_raw"
            pre_vid = f"{op.result}_q43_in"
            new_ops.append(HefraOp(pre_raw, "mul_plain", (cur_vid, k_atten), pt_scale=s_align))
            new_ops.append(HefraOp(pre_vid, "rescale_next", (pre_raw,)))
            entry_s = (cur_s * s_align) / div4
            entry_l = Q43_ENTRY_LEVEL
            if abs(math.log2(entry_s) - 40.0) > 1e-6:
                raise BackendError(
                    f"Q43 bootstrap site {boot_idx - 1} entry scale 2^{math.log2(entry_s):.6f} != 2^40"
                )
            state[pre_raw] = (Q43_ALIGN_LEVEL, cur_s * s_align)
            state[pre_vid] = (entry_l, entry_s)
            boot_entry_levels.append(entry_l)
            boot_entry_scales_log2.append(math.log2(entry_s))

            # Emit real-projection Q43 bootstrap (Q6 -> Q24, scale 2^40).
            boot_vid = f"{op.result}_q43_bt"
            new_ops.append(
                HefraOp(boot_vid, "bootstrap", (pre_vid,), target_level=Q43_EXIT_LEVEL, real_projection=True)
            )
            state[boot_vid] = (Q43_EXIT_LEVEL, Q43_BOOT_SCALE)

            # Post-bootstrap 2-step landing + amplitude restore (L21 -> L20 -> L19 -> mod_drop L18).
            div21 = Q43_DIVISORS[Q43_EXIT_LEVEL]
            div20 = Q43_DIVISORS[Q43_EXIT_LEVEL - 1]
            assert div21 is not None and div20 is not None
            k_restore = _scalar_const(scale_factor)
            post1_raw = f"{op.result}_q43_p1_raw"
            post1_vid = f"{op.result}_q43_p1"
            if high:
                pt = div21 * Q43_HIGH_SCALE / Q43_BOOT_SCALE
                new_ops.extend([HefraOp(post1_raw, "mul_plain", (boot_vid, k_restore), pt_scale=pt),
                                HefraOp(post1_vid, "rescale_next", (post1_raw,)),
                                HefraOp(op.result, "mod_drop", (post1_vid,), target_level=Q43_WORK_LEVEL)])
                state[op.result] = (Q43_WORK_LEVEL, (Q43_BOOT_SCALE * pt) / div21)
                continue
            new_ops.append(HefraOp(post1_raw, "mul_plain", (boot_vid, k_restore), pt_scale=Q43_POST_SCALE_1))
            new_ops.append(HefraOp(post1_vid, "rescale_next", (post1_raw,)))
            s_post1 = (Q43_BOOT_SCALE * Q43_POST_SCALE_1) / div21
            state[post1_raw] = (Q43_EXIT_LEVEL, Q43_BOOT_SCALE * Q43_POST_SCALE_1)
            state[post1_vid] = (Q43_EXIT_LEVEL - 1, s_post1)

            s_post2_pt = (div20 * Q43_LADDER[Q43_WORK_LEVEL]) / s_post1
            if math.log2(s_post2_pt) < Q43_B_MIN:
                raise BackendError(
                    f"Q43 post-bootstrap pt scale 2^{math.log2(s_post2_pt):.2f} < b_min"
                )
            k_one = _scalar_const(1.0)
            post2_raw = f"{op.result}_q43_p2_raw"
            post2_vid = f"{op.result}_q43_p2"
            new_ops.append(HefraOp(post2_raw, "mul_plain", (post1_vid, k_one), pt_scale=s_post2_pt))
            new_ops.append(HefraOp(post2_vid, "rescale_next", (post2_raw,)))
            s_post2 = (s_post1 * s_post2_pt) / div20
            state[post2_raw] = (Q43_EXIT_LEVEL - 1, s_post1 * s_post2_pt)
            state[post2_vid] = (Q43_EXIT_LEVEL - 2, s_post2)

            new_ops.append(HefraOp(op.result, "mod_drop", (post2_vid,), target_level=Q43_WORK_LEVEL))
            state[op.result] = (Q43_WORK_LEVEL, s_post2)
            continue

        cur_op = replace(op, args=mapped_args) if mapped_args != op.args else op
        if high and cur_op.op in ("mul_plain", "mul", "square"):
            emitted, dest = _high_precision_product(cur_op, state, cur_op.result in rescales, _scalar_const)
            new_ops.extend(emitted)
            state[cur_op.result] = dest
            min_work_level = min(min_work_level, dest[0])
            continue
        new_ops.append(cur_op)

        if cur_op.op in ("mul", "square", "mul_plain"):
            raw_product_vids.add(cur_op.result)
        elif cur_op.op in ("add", "sub", "neg", "rotate", "conjugate") and all(
            a in raw_product_vids for a in cur_op.args
        ):
            raw_product_vids.add(cur_op.result)
        if cur_op.op in ("rotate", "neg", "conjugate", "add_plain", "sub_plain"):
            state[cur_op.result] = state[cur_op.args[0]]
        elif cur_op.op == "mod_drop":
            l_a, s_a = state[cur_op.args[0]]
            dst = int(cur_op.target_level)
            if not (0 <= dst < l_a):
                raise BackendError(f"Q43 mod_drop target {dst} not strictly below {l_a} at {cur_op.result}")
            state[cur_op.result] = (dst, s_a)
        elif cur_op.op == "rescale_next":
            l_a, s_a = state[cur_op.args[0]]
            div = Q43_DIVISORS[l_a]
            assert div is not None
            state[cur_op.result] = (l_a - 1, s_a / div)
            min_work_level = min(min_work_level, l_a - 1)
        elif cur_op.op == "mul_plain":
            l_a, s_a = state[cur_op.args[0]]
            div = Q43_DIVISORS[l_a]
            assert div is not None
            auto = cur_op.result not in explicit
            if cur_op.pt_scale is not None:
                s_prod = s_a * float(cur_op.pt_scale)
                state[cur_op.result] = (l_a - 1, s_prod / div) if auto else (l_a, s_prod)
            else:
                s_pt = (div * Q43_LADDER[l_a - 1]) / s_a
                if math.log2(s_pt) < Q43_B_MIN:
                    raise BackendError(
                        f"Q43 mul_plain at {cur_op.result} (level {l_a}) requires pt scale "
                        f"2^{math.log2(s_pt):.2f} < b_min ({Q43_B_MIN})"
                    )
                s_prod = s_a * s_pt
                state[cur_op.result] = (l_a - 1, s_prod / div) if auto else (l_a, s_prod)
            min_work_level = min(min_work_level, state[cur_op.result][0])
        elif cur_op.op == "square":
            l_a, s_a = state[cur_op.args[0]]
            div = Q43_DIVISORS[l_a]
            assert div is not None
            state[cur_op.result] = (l_a - 1, (s_a * s_a) / div)
            min_work_level = min(min_work_level, l_a - 1)
        elif cur_op.op == "mul":
            l_a, s_a = state[cur_op.args[0]]
            l_b, s_b = state[cur_op.args[1]]
            l_m = min(l_a, l_b)
            div = Q43_DIVISORS[l_m]
            assert div is not None
            state[cur_op.result] = (l_m - 1, (s_a * s_b) / div)
            min_work_level = min(min_work_level, l_m - 1)
        elif cur_op.op in ("add", "sub"):
            state[cur_op.result] = _align_pair(state[cur_op.args[0]], state[cur_op.args[1]])
            min_work_level = min(min_work_level, state[cur_op.result][0])
        else:
            raise BackendError(f"Unsupported op {cur_op.op!r} during Q43 alignment")

    # Recompute max_depth matching audit.single_pass / _slice_backend exactly.
    depths: dict[str, int] = {f"x{i}": 0 for i in fn.input_indices}
    for op in new_ops:
        if op.op == "bootstrap":
            depths[op.result] = 0
        elif op.op in ("add_plain", "sub_plain", "mul_plain"):
            depths[op.result] = depths[op.args[0]] + (1 if op.op == "mul_plain" else 0)
        elif op.op in ("mul", "square"):
            depths[op.result] = max(depths[a] for a in op.args) + 1
        else:
            depths[op.result] = max(depths[a] for a in op.args)
    new_max_depth = max((depths[vid] for vid in output_vids), default=0)

    updated_fn = replace(
        fn,
        ops=tuple(new_ops),
        const_names=tuple(new_const_names),
        max_depth=new_max_depth,
    )
    info = {
        "enabled": True,
        "input_level": in_level,
        "work_level": Q43_WORK_LEVEL,
        "entry_level": Q43_ENTRY_LEVEL,
        "exit_level": Q43_EXIT_LEVEL,
        "q43_scale_mode": q43_scale_mode,
        "drift_band": Q43_SCALE_MODES[q43_scale_mode],
        "working_scale_log2": math.log2(Q43_HIGH_SCALE if high else Q43_LADDER[Q43_WORK_LEVEL]),
        "min_encode_bits": min(math.log2(op.pt_scale) for op in new_ops if op.pt_scale is not None),
        "first_segment_depth": first_depth,
        "min_work_level": min_work_level,
        "boot_count": boot_total,
        "boot_scales": scales_list,
        "boot_pre_levels": boot_pre_levels,
        "boot_entry_levels": boot_entry_levels,
        "boot_entry_scales_log2": boot_entry_scales_log2,
    }
    return updated_fn, resolved_input_types, info
