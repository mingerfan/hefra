"""O(1) isomorphic layer/block template clustering, deterministic weight rebinding, and margin check.

Groups repeated blocks across deep models (e.g. 12-layer BERT-base, 24-layer Qwen,
ResNet residual stages) by structural signature so expensive LLM rewriting and
tuner sweeps run once per cluster representative instead of O(L) times.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import json
import math
import time
from typing import Callable, Mapping, Sequence

import numpy as np

from .dsl.ir import Op, Program, WeightRef
from .dsl.parser import parse
from .dsl.printer import print_program
from .dsl.typecheck import check


@dataclass(frozen=True)
class BlockSpec:
    """One logical layer/block with its local weight mapping and optional calibration summary."""

    block_id: str
    signature: str
    weight_map: dict[str, str]  # canonical_role -> concrete_weight_name
    weight_shapes: dict[str, tuple[int, ...]]
    calibration: dict[str, dict[str, float]] | None = None


def block_structural_signature(
    ops: Sequence[tuple[str, dict]],
    weight_shapes: Mapping[str, Sequence[int]],
    *,
    input_shapes: Sequence[Sequence[int]] = (),
) -> str:
    """Compute a weight-name-independent structural key for a sequence of ops."""
    normalized_ops = []
    for kind, attrs in ops:
        clean = {}
        for k, v in sorted(attrs.items()):
            if k in ("weight", "bias", "bn", "w", "b", "gamma", "beta", "mean", "var"):
                if isinstance(v, str) and v in weight_shapes:
                    clean[k + "_shape"] = list(weight_shapes[v])
                elif v is not None:
                    clean[k + "_present"] = True
            else:
                clean[k] = v
        normalized_ops.append([kind, clean])
    payload = {
        "in": [list(s) for s in input_shapes],
        "ops": normalized_ops,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def cluster_isomorphic_blocks(blocks: Sequence[BlockSpec]) -> list[dict]:
    """Partition blocks into structural clusters, selecting the first block as representative."""
    grouped: dict[str, list[BlockSpec]] = defaultdict(list)
    order: list[str] = []
    for blk in blocks:
        if blk.signature not in grouped:
            order.append(blk.signature)
        grouped[blk.signature].append(blk)

    clusters = []
    for idx, sig in enumerate(order):
        members = grouped[sig]
        rep = members[0]
        clusters.append(
            dict(
                cluster_id=f"cluster_{idx}",
                signature=sig,
                representative=rep.block_id,
                members=[m.block_id for m in members],
                member_count=len(members),
                rebind_count=len(members) - 1,
                specs=members,
            )
        )
    return clusters


def _build_concrete_weight_map(
    rep_weight_map: Mapping[str, str],
    member_weight_map: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Build concrete rep -> member weight and BN prefix maps, rejecting one-to-many splits."""
    if set(rep_weight_map.keys()) != set(member_weight_map.keys()):
        raise ValueError("Representative and member weight role maps must share identical keys")

    concrete_map: dict[str, str] = {}
    conflicts: dict[str, set[str]] = defaultdict(set)
    for role in sorted(rep_weight_map):
        rep_w = rep_weight_map[role]
        mem_w = member_weight_map[role]
        if rep_w in concrete_map and concrete_map[rep_w] != mem_w:
            conflicts[rep_w].update((concrete_map[rep_w], mem_w))
        else:
            concrete_map[rep_w] = mem_w
    if conflicts:
        detail = ", ".join(f"{src!r} -> {sorted(dsts)!r}" for src, dsts in sorted(conflicts.items()))
        raise ValueError(
            f"Ambiguous weight rebinding (shared representative weight splits across member roles): {detail}"
        )

    bn_prefix_map: dict[str, str] = {}
    bn_conflicts: dict[str, set[str]] = defaultdict(set)
    for rep_w, mem_w in concrete_map.items():
        if rep_w.endswith(".weight") and mem_w.endswith(".weight"):
            rep_prefix = rep_w.removesuffix(".weight")
            mem_prefix = mem_w.removesuffix(".weight")
            if rep_prefix in bn_prefix_map and bn_prefix_map[rep_prefix] != mem_prefix:
                bn_conflicts[rep_prefix].update((bn_prefix_map[rep_prefix], mem_prefix))
            else:
                bn_prefix_map[rep_prefix] = mem_prefix
    if bn_conflicts:
        detail = ", ".join(f"{src!r} -> {sorted(dsts)!r}" for src, dsts in sorted(bn_conflicts.items()))
        raise ValueError(f"Ambiguous fused BN prefix rebinding: {detail}")

    return concrete_map, bn_prefix_map


def rebind_program_weights(
    template_program: Program | str,
    rep_weight_map: Mapping[str, str],
    member_weight_map: Mapping[str, str],
    *,
    new_name: str | None = None,
    domain_overrides: Mapping[int, tuple[float, float]] | None = None,
) -> Program:
    """Deterministically rebind all WeightRef and fused BN prefixes from representative to member."""
    prog = parse(template_program) if isinstance(template_program, str) else template_program
    concrete_map, bn_prefix_map = _build_concrete_weight_map(rep_weight_map, member_weight_map)

    def remap_value(val):
        if isinstance(val, WeightRef):
            if val.name not in concrete_map:
                raise KeyError(f"Weight {val.name!r} missing from representative weight map")
            return WeightRef(concrete_map[val.name])
        if isinstance(val, tuple):
            return tuple(remap_value(x) for x in val)
        if isinstance(val, list):
            return [remap_value(x) for x in val]
        if isinstance(val, dict):
            return {k: remap_value(v) for k, v in val.items()}
        return val

    new_ops: list[Op] = []
    for op in prog.ops:
        new_attrs = {k: remap_value(v) for k, v in op.attrs.items()}
        if op.kind in ("conv2d", "batchnorm") and isinstance(new_attrs.get("bn"), str):
            bn_name = new_attrs["bn"]
            if bn_name in bn_prefix_map:
                new_attrs["bn"] = bn_prefix_map[bn_name]
        if domain_overrides and op.id in domain_overrides and "domain" in new_attrs:
            new_attrs["domain"] = tuple(float(x) for x in domain_overrides[op.id])
        new_ops.append(replace(op, attrs=new_attrs))

    return replace(prog, name=new_name or prog.name, ops=tuple(new_ops))


def check_member_domain_coverage(
    template_program: Program,
    member_calibration: Mapping[str, Mapping[str, float]] | None,
    *,
    margin_factor: float = 1.25,
    max_u_limit: float = 0.90,
) -> dict:
    """Fast O(1) domain & peak envelope verification for a rebound cluster member."""
    if not member_calibration:
        return {"ok": True, "overrides": {}, "violations": [], "max_u_est": 0.0}

    act_ops = [op for op in template_program.ops if op.kind in ("act", "maxpool") and "domain" in op.attrs]
    cal_items = list(member_calibration.items())
    overrides: dict[int, tuple[float, float]] = {}
    violations: list[dict] = []
    worst_u = 0.0

    for idx, op in enumerate(act_ops):
        lo, hi = op.attrs["domain"]
        if idx >= len(cal_items):
            break
        cal_name, stats = cal_items[idx]
        obs_min = float(stats["min"])
        obs_max = float(stats["max"])
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        u_lo = abs(obs_min - mid) / max(half, 1e-12)
        u_hi = abs(obs_max - mid) / max(half, 1e-12)
        u_val = max(u_lo, u_hi)
        worst_u = max(worst_u, u_val)
        if u_val > max_u_limit:
            new_lo = min(lo, obs_min * margin_factor if obs_min < 0 else obs_min / margin_factor)
            new_hi = max(hi, obs_max * margin_factor if obs_max > 0 else obs_max / margin_factor)
            if new_lo >= new_hi:
                new_lo, new_hi = min(obs_min, lo) - 0.5, max(obs_max, hi) + 0.5
            overrides[op.id] = (round(new_lo, 4), round(new_hi, 4))
            violations.append(
                dict(
                    op_id=op.id,
                    point=cal_name,
                    template_domain=[lo, hi],
                    observed=[obs_min, obs_max],
                    u_est=round(u_val, 4),
                    widened_domain=[round(new_lo, 4), round(new_hi, 4)],
                )
            )

    return {
        "ok": len(violations) == 0,
        "overrides": overrides,
        "violations": violations,
        "max_u_est": round(worst_u, 4),
    }


def plan_with_template_clusters(
    blocks: Sequence[BlockSpec],
    synthesize_representative: Callable[[BlockSpec], str],
    *,
    allow_research_crypto: bool = False,
) -> dict:
    """Plan all blocks in O(num_clusters) instead of O(num_blocks) via template rebinding.

    `synthesize_representative(rep_spec)` runs the full LLM/tuner synthesis only once per
    structural cluster. All sibling members are rebound deterministically, domain-checked,
    widened (or split into a sub-cluster) if needed, and strictly TypeChecked.
    """
    started = time.monotonic()
    clusters = cluster_isomorphic_blocks(blocks)
    programs: dict[str, str] = {}
    cluster_reports: list[dict] = []
    synth_calls = 0
    rebind_count = 0
    widened_members = 0

    for cluster in clusters:
        specs: list[BlockSpec] = cluster["specs"]
        rep = specs[0]
        t_rep = time.monotonic()
        rep_source = synthesize_representative(rep)
        rep_s = time.monotonic() - t_rep
        synth_calls += 1
        rep_prog = parse(rep_source)
        rep_chk = check(rep_prog, rep.weight_shapes, allow_research_crypto=allow_research_crypto)
        if not rep_chk.ok:
            raise ValueError(f"Representative {rep.block_id} failed TypeCheck: {rep_chk.diags}")
        programs[rep.block_id] = print_program(rep_prog)

        member_rows = [
            dict(
                block_id=rep.block_id,
                mode="synthesized_representative",
                seconds=round(rep_s, 6),
                domain_widened=False,
                typecheck_ok=True,
            )
        ]

        for member in specs[1:]:
            t_mem = time.monotonic()
            try:
                _build_concrete_weight_map(rep.weight_map, member.weight_map)
            except ValueError:
                # Representative weight sharing splits across distinct roles in this member;
                # refuse template reuse and synthesize this member independently.
                mem_source = synthesize_representative(member)
                synth_calls += 1
                mem_prog = parse(mem_source)
                chk = check(mem_prog, member.weight_shapes, allow_research_crypto=allow_research_crypto)
                if not chk.ok:
                    raise ValueError(f"Synthesized member {member.block_id} failed TypeCheck: {chk.diags}")
                programs[member.block_id] = print_program(mem_prog)
                member_rows.append(
                    dict(
                        block_id=member.block_id,
                        mode="synthesized_sharing_mismatch",
                        seconds=round(time.monotonic() - t_mem, 6),
                        domain_widened=False,
                        typecheck_ok=True,
                    )
                )
                continue

            cov = check_member_domain_coverage(rep_prog, member.calibration)
            rebound = rebind_program_weights(
                rep_prog,
                rep.weight_map,
                member.weight_map,
                new_name=member.block_id,
                domain_overrides=cov["overrides"] if not cov["ok"] else None,
            )
            chk = check(rebound, member.weight_shapes, allow_research_crypto=allow_research_crypto)
            if not chk.ok:
                raise ValueError(f"Rebound member {member.block_id} failed TypeCheck: {chk.diags}")
            programs[member.block_id] = print_program(rebound)
            rebind_count += 1
            if not cov["ok"]:
                widened_members += 1
            member_rows.append(
                dict(
                    block_id=member.block_id,
                    mode="rebound_widened" if not cov["ok"] else "rebound_zero_llm",
                    seconds=round(time.monotonic() - t_mem, 6),
                    domain_widened=not cov["ok"],
                    max_u_est=cov["max_u_est"],
                    widened_ops=len(cov["violations"]),
                    typecheck_ok=True,
                )
            )

        cluster_reports.append(
            dict(
                cluster_id=cluster["cluster_id"],
                representative=rep.block_id,
                member_count=cluster["member_count"],
                rep_seconds=round(rep_s, 6),
                members=member_rows,
            )
        )

    total_s = time.monotonic() - started
    est_naive_s = sum(c["rep_seconds"] * c["member_count"] for c in cluster_reports)
    speedup = (est_naive_s / total_s) if total_s > 0 and est_naive_s > 0 else 1.0
    return dict(
        total_blocks=len(blocks),
        total_clusters=len(clusters),
        representative_syntheses=synth_calls,
        zero_llm_rebinds=rebind_count,
        widened_members=widened_members,
        total_seconds=round(total_s, 6),
        estimated_unclustered_seconds=round(est_naive_s, 6),
        planning_speedup=round(speedup, 2),
        clusters=cluster_reports,
        programs=programs,
    )
