"""Joint search over 128-bit lattice-safe CKKS modulus chains, dnum tiers, and circuit layouts."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable, Mapping, Sequence

from .cost import estimate
from .crypto_params import (
    CRYPTO_CATALOG,
    CryptoParamSpec,
    audit_crypto_profile,
    estimate_crypto_adjusted_cost,
    get_crypto_profile,
    list_crypto_profiles,
)
from .dsl.ir import Program
from .dsl.parser import parse
from .dsl.printer import print_program
from .dsl.typecheck import check
from .lower import LoweringError
from .placement import PlacementError


def adapt_program_header(program: Program, spec: CryptoParamSpec) -> Program:
    """Bind a PT-DSL program header to a target CryptoParamSpec while preserving body semantics."""
    header = program.header
    # Keep header slots at spec.slots so pack/lowering utilizes the ring capacity cleanly.
    new_slots = spec.slots
    new_l_max = header.l_max
    new_boot_out = header.boot_out_level
    if header.refresh == "agent":
        if spec.supports_boot and spec.boot_out_level is not None:
            new_l_max = spec.boot_out_level
            new_boot_out = spec.boot_out_level
        else:
            new_l_max = min(header.l_max or spec.usable_levels, spec.usable_levels)
            new_boot_out = min(header.boot_out_level or new_l_max, new_l_max)
    new_header = replace(
        header,
        slots=new_slots,
        l_max=new_l_max,
        boot_out_level=new_boot_out,
        crypto_profile=spec.name,
    )
    return replace(program, header=new_header)


def search_crypto_params(
    program_or_source: Program | str,
    weights: Mapping,
    *,
    candidates: Sequence[str | CryptoParamSpec] | None = None,
    require_128bit: bool = True,
    max_vram_gib: float | None = None,
    validator: Callable[[Program, CryptoParamSpec], dict] | None = None,
    frontend_normalize: bool | None = None,
    placement_model: str | None = None,
) -> dict:
    """Evaluate a PT-DSL program across discrete 128-bit CKKS parameter tiers and rank Pareto winners.

    Returns a dictionary containing:
      - `selected`: best feasible candidate row (or None if all failed)
      - `selected_source`: canonical PT-DSL text with the winning `crypto_profile` header
      - `candidates`: full list of audited candidate evaluation rows
      - `pareto`: non-dominated (latency_pred_us, total_vram_gib) feasible candidates
    """
    base_program = parse(program_or_source) if isinstance(program_or_source, str) else program_or_source
    weight_shapes = {name: tuple(arr.shape) for name, arr in weights.items()}

    if candidates is None:
        specs = list_crypto_profiles(include_research=not require_128bit)
    else:
        specs = [get_crypto_profile(c) if isinstance(c, str) else c for c in candidates]

    rows: list[dict] = []
    rewritten_by_name: dict[str, str] = {}
    for spec in specs:
        audit = audit_crypto_profile(spec)
        row = dict(
            crypto_profile=spec.name,
            backend=spec.backend,
            poly_degree=spec.poly_degree,
            slots=spec.slots,
            scale_bits=spec.scale_bits,
            q_count=spec.q_count,
            peak_p_count=spec.peak_p_count,
            peak_dnum=audit["peak_dnum"],
            single_digit_max_q=audit["single_digit_max_q"],
            max_log2_pq=audit["max_log2_pq"],
            budget_bits=audit["budget_bits"],
            security_tier=spec.security_tier,
            budget_ok=audit["budget_ok"],
            supports_boot=spec.supports_boot,
            boot_profile_id=spec.boot_profile_id,
            feasible=False,
            reject_reason=None,
            latency_pred_us=None,
            total_vram_gib=None,
            evk_vram_gib=None,
            boots_pred=None,
            max_depth=None,
            effective_dnum=None,
        )
        if require_128bit and not audit["budget_ok"]:
            row["reject_reason"] = (
                f"security_budget_failed: log2(PQ)={audit['max_log2_pq']:.2f} vs "
                f"budget={audit['budget_bits']:.1f} ({audit['security_tier']})"
            )
            rows.append(row)
            continue

        adapted = adapt_program_header(base_program, spec)
        checked = check(adapted, weight_shapes, allow_research_crypto=not require_128bit)
        if not checked.ok:
            msgs = [f"{d.code}: {d.msg}" for d in checked.diags if d.severity == "error"]
            row["reject_reason"] = "; ".join(msgs[:3])
            rows.append(row)
            continue

        try:
            # For non-boot tiers, measure raw DAG depth and op counts cleanly via lazy/depth-dp.
            effective_placement = placement_model
            if effective_placement is None and not spec.supports_boot and adapted.header.refresh == "compiler":
                effective_placement = "lazy"
            base_cost = estimate(
                adapted,
                weights,
                profile=spec.cost_profile,
                placement_model=effective_placement,
                frontend_normalize=frontend_normalize,
                verify_plan=False,
            )
        except (LoweringError, PlacementError, ValueError) as exc:
            row["reject_reason"] = f"lowering_or_placement_error: {exc}"
            rows.append(row)
            continue

        adjusted = estimate_crypto_adjusted_cost(base_cost, spec)
        row["max_depth"] = base_cost["max_depth"]
        row["ops_total"] = base_cost["ops_total"]
        row["rot_keys"] = base_cost["rot_keys"]
        row["distinct_consts"] = base_cost["distinct_consts"]
        if not adjusted["feasible_for_depth"]:
            row["reject_reason"] = adjusted["reason"]
            rows.append(row)
            continue

        row.update(
            latency_pred_us=adjusted["latency_pred_us"],
            op_breakdown_us=adjusted["op_breakdown_us"],
            boots_pred=adjusted["boots_pred"],
            active_q=adjusted["active_q"],
            effective_dnum=adjusted["effective_dnum"],
            evk_vram_gib=adjusted["evk_vram_gib"],
            const_vram_gib=adjusted["const_vram_gib"],
            total_vram_gib=adjusted["total_vram_gib"],
        )
        if max_vram_gib is not None and adjusted["total_vram_gib"] > max_vram_gib:
            row["reject_reason"] = (
                f"vram_exceeded: {adjusted['total_vram_gib']:.3f} GiB > {max_vram_gib:.3f} GiB"
            )
            rows.append(row)
            continue

        if validator is not None:
            v_report = validator(adapted, spec)
            row["validation"] = v_report
            if not v_report.get("feasible", False):
                row["reject_reason"] = v_report.get("reason", "validation_failed")
                rows.append(row)
                continue

        row["feasible"] = True
        rewritten_by_name[spec.name] = print_program(adapted)
        rows.append(row)

    feasible_rows = [r for r in rows if r["feasible"]]
    feasible_rows.sort(
        key=lambda r: (
            r["latency_pred_us"] if r["latency_pred_us"] is not None else math.inf,
            r["total_vram_gib"] if r["total_vram_gib"] is not None else math.inf,
            r["crypto_profile"],
        )
    )
    # Pareto frontier over (latency_pred_us, total_vram_gib)
    pareto: list[dict] = []
    min_vram = math.inf
    for r in feasible_rows:
        if r["total_vram_gib"] < min_vram - 1e-9:
            pareto.append(r)
            min_vram = r["total_vram_gib"]

    selected = feasible_rows[0] if feasible_rows else None
    return dict(
        require_128bit=require_128bit,
        max_vram_gib=max_vram_gib,
        selected=selected,
        selected_source=rewritten_by_name[selected["crypto_profile"]] if selected else None,
        pareto=pareto,
        candidates=rows,
    )
