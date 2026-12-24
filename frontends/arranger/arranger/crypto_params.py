"""128-bit lattice-security parameter catalog, layered dnum=4 audit, and joint cost model.

Implements the exact modulus chains and per-level bounded special-prime schedule from
Poseidon origin/gpu-api@6157b3f6 (q43_p22.h / bounded_keys.h / level_special_primes.h)
together with 128-bit ternary non-bootstrap profiles aligned with Hefra.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .paths import PROFILES_DIR


# 128-bit lattice security upper bounds on log2(Q * P) by ring degree N.
# N=65536 matches poseidon::agent22::pq_budget_bits = 1782.0 exactly.
LATTICE_128BIT_PQ_BUDGET: dict[int, float] = {
    16384: 438.0,
    32768: 881.0,
    65536: 1782.0,
}

# Hefra Stage 1's native ternary table is distinct from the Q43 catalog.
HEFRA_NON_BOOT_PQ_BUDGET = {16384: 438.0, 32768: 881.0, 65536: 1770.0}
HEFRA_EXTRA_DEPTH = 1

# Pinned Q43 prime chain from Poseidon bench/bootstrap_agent22/q43_p22.h.
Q43_PRIMES: tuple[int, ...] = (
    4255252481, 4255645697, 4258922497, 4260364289, 4261675009,
    4264427521, 4265476097, 4266393601, 4215144449, 4216455169,
    4216717313, 4217241601, 4221566977, 4222222337, 4224188417,
    4224581633, 4230086657, 4231004161, 4233756673, 4237557761,
    4238737409, 270794753, 272760833, 4235591681, 2135162881,
    4272291841, 4272685057, 1040056321, 2135818241, 4273340417,
    2142502913, 4274126849, 4276092929, 2144468993, 2146041857,
    2146959361, 4277403649, 4279369729, 2147352577, 4280025089,
    4280156161, 4281204737, 1038745601,
)

# Full 22-prime P pool from q43_p22.h; peak Q43 uses P11 (dnum=4) while lower levels
# borrow up to 22 P primes plus retired Q primes for single-digit key-switching through Q28.
Q43_P_POOL: tuple[int, ...] = (
    4293918721, 4291952641, 4289462273, 4288806913, 4286709761,
    4286054401, 4284874753, 4284088321, 4283301889, 4271505409,
    4271374337, 4269015041, 4253024257, 4252631041, 4252106753,
    4251844609, 4247388161, 4245553153, 4245422081, 4243980289,
    4241883137, 4241620993,
)

Q43_PEAK_P_COUNT = 11
Q43_SINGLE_DIGIT_MAX_Q = 28


def _load_q50_moduli() -> tuple[tuple[int, ...], tuple[int, ...]]:
    path = PROFILES_DIR / "poseidon_gpu32768_s2c_q50p25" / "moduli.json"
    data = json.loads(path.read_text())
    return tuple(data["q_primes"]), tuple(data["p_primes"])


def _synthetic_chain(q_bits: Sequence[int], p_bits: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic prime-scale bit representatives for analytic 128-bit catalog tiers."""
    return tuple((1 << b) - 1 for b in q_bits), tuple((1 << b) - 1 for b in p_bits)


def level_special_primes(
    q_primes: Sequence[int],
    p_pool: Sequence[int],
    active_q: int,
    p_count: int,
) -> tuple[int, ...]:
    """Mirror poseidon::agent22::level_special_primes(global, q, p)."""
    if active_q <= 0 or active_q > len(q_primes):
        raise ValueError(f"active_q={active_q} outside 1..{len(q_primes)}")
    max_p = len(p_pool) + (len(q_primes) - active_q)
    if p_count <= 0 or p_count > max_p:
        raise ValueError(f"p_count={p_count} outside 1..{max_p} at active_q={active_q}")
    chosen = list(p_pool[: min(p_count, len(p_pool))])
    extra = p_count - len(chosen)
    if extra > 0:
        chosen.extend(q_primes[active_q : active_q + extra])
    return tuple(chosen)


def log2_product(primes: Sequence[int]) -> float:
    return sum(math.log2(float(p)) for p in primes)


def min_budgeted_dnum_schedule(
    q_primes: Sequence[int],
    p_pool: Sequence[int],
    budget_bits: float,
    *,
    peak_p_count: int,
    layered_special: bool = True,
) -> list[dict]:
    """Compute per-level minimum dnum and log2(PQ) under the lattice budget."""
    schedule = []
    q_len = len(q_primes)
    for active_q in range(1, q_len + 1):
        q_bits = log2_product(q_primes[:active_q])
        if layered_special:
            max_p = min(active_q, len(p_pool) + (q_len - active_q))
            chosen_p = None
            chosen_bits = None
            for p_count in range(max_p, 0, -1):
                # Enforce peak_p_count at the full chain length when specified.
                if active_q == q_len and p_count > peak_p_count:
                    continue
                special = level_special_primes(q_primes, p_pool, active_q, p_count)
                total = q_bits + log2_product(special)
                if total < budget_bits:
                    chosen_p = p_count
                    chosen_bits = total
                    break
            if chosen_p is None:
                # Record violation using peak_p_count so callers see the exact overshoot.
                p_fallback = min(peak_p_count, len(p_pool))
                special = level_special_primes(q_primes, p_pool, active_q, p_fallback)
                chosen_p = p_fallback
                chosen_bits = q_bits + log2_product(special)
        else:
            chosen_p = min(peak_p_count, len(p_pool))
            special = tuple(p_pool[:chosen_p])
            chosen_bits = q_bits + log2_product(special)
        dnum = math.ceil(active_q / chosen_p)
        schedule.append(
            dict(
                active_q=active_q,
                p_count=chosen_p,
                dnum=dnum,
                log2_q=round(q_bits, 4),
                log2_pq=round(chosen_bits, 4),
                within_budget=chosen_bits < budget_bits,
            )
        )
    return schedule


@dataclass(frozen=True)
class CryptoParamSpec:
    name: str
    backend: str  # "poseidon" | "hefra"
    log_n: int
    scale_bits: int
    q_primes: tuple[int, ...]
    p_pool: tuple[int, ...]
    peak_p_count: int
    layered_special: bool
    supports_boot: bool
    boot_profile_id: str | None
    boot_in_level: int | None
    boot_out_level: int | None
    boot_latency_us: float | None
    boot_range_cap: float | None
    cost_profile: str
    security_tier: str  # "128bit_budget_verified" | "128bit_ternary" | "research_not_met"
    hefra_catalog: str | None = None
    max_mult_depth: int | None = None
    real_only_boot: bool = False
    notes: str = ""

    @property
    def poly_degree(self) -> int:
        return 1 << self.log_n

    @property
    def slots(self) -> int:
        return 1 << (self.log_n - 1)

    @property
    def q_count(self) -> int:
        return len(self.q_primes)

    @property
    def peak_dnum(self) -> int:
        return math.ceil(self.q_count / self.peak_p_count)

    @property
    def budget_bits(self) -> float:
        if self.backend == "hefra" and not self.supports_boot:
            return HEFRA_NON_BOOT_PQ_BUDGET[self.poly_degree]
        return LATTICE_128BIT_PQ_BUDGET[self.poly_degree]

    @property
    def max_total_depth(self) -> int | None:
        """Native non-bootstrap context depth, including Stage 1 repair space."""
        if self.backend != "hefra" or self.supports_boot:
            return None
        return (self.q_count - 3) // 2 if self.hefra_catalog == "dual" else self.q_count - 1

    @property
    def is_128bit_compliant(self) -> bool:
        return self.security_tier in ("128bit_budget_verified", "128bit_ternary")

    @property
    def usable_levels(self) -> int:
        if self.supports_boot and self.boot_out_level is not None and self.boot_in_level is not None:
            return self.boot_out_level - self.boot_in_level
        return self.max_mult_depth if self.max_mult_depth is not None else max(1, self.q_count - 2)


def audit_crypto_profile(spec: CryptoParamSpec) -> dict:
    """Audit a CryptoParamSpec against the 128-bit lattice log2(PQ) budget."""
    budget = spec.budget_bits
    schedule = min_budgeted_dnum_schedule(
        spec.q_primes,
        spec.p_pool,
        budget,
        peak_p_count=spec.peak_p_count,
        layered_special=spec.layered_special,
    )
    worst = max(schedule, key=lambda row: row["log2_pq"])
    violations = [row for row in schedule if not row["within_budget"]]
    single_digit_levels = [row["active_q"] for row in schedule if row["dnum"] == 1 and row["within_budget"]]
    single_digit_max_q = max(single_digit_levels) if single_digit_levels else 0
    peak_row = schedule[-1]
    budget_ok = not violations and spec.is_128bit_compliant
    return dict(
        profile=spec.name,
        backend=spec.backend,
        poly_degree=spec.poly_degree,
        slots=spec.slots,
        scale_bits=spec.scale_bits,
        q_count=spec.q_count,
        peak_p_count=spec.peak_p_count,
        peak_dnum=peak_row["dnum"],
        single_digit_max_q=single_digit_max_q,
        max_log2_pq=worst["log2_pq"],
        worst_active_q=worst["active_q"],
        worst_p_count=worst["p_count"],
        budget_bits=budget,
        headroom_bits=round(budget - worst["log2_pq"], 4),
        security_tier=spec.security_tier,
        budget_ok=budget_ok,
        violation_count=len(violations),
        supports_boot=spec.supports_boot,
        boot_profile_id=spec.boot_profile_id,
        boot_in_level=spec.boot_in_level,
        boot_out_level=spec.boot_out_level,
        usable_levels=spec.usable_levels,
        max_mult_depth=spec.max_mult_depth,
        max_total_depth=spec.max_total_depth,
        layered_summary={
            row["active_q"]: dict(p=row["p_count"], dnum=row["dnum"], log2_pq=row["log2_pq"])
            for row in schedule
            if row["active_q"] in (2, 6, 12, 18, 24, 26, 28, 34, 43, spec.q_count)
        },
    )


def _build_catalog() -> dict[str, CryptoParamSpec]:
    q50_q, q50_p = _load_q50_moduli()
    # Bit-length representatives for benchmarks/_native_dsl_engine.py.
    # Include the reserved level in Q, but expose only usable circuit depth.
    n14_q, n14_p = _synthetic_chain([55] + [45] * 6, [55] * 2)
    n15_q, n15_p = _synthetic_chain([55] + [45] * 15, [55] * 2)
    n16_s_q, n16_s_p = _synthetic_chain([55] + [45] * 35, [55] * 2)
    n16_d_q, n16_d_p = _synthetic_chain([27] * (3 + 2 * 29), [29] * 4)

    specs = (
        CryptoParamSpec(
            name="poseidon_q43_dnum4_real",
            backend="poseidon",
            log_n=16,
            scale_bits=40,
            q_primes=Q43_PRIMES,
            p_pool=Q43_P_POOL,
            peak_p_count=Q43_PEAK_P_COUNT,
            layered_special=True,
            supports_boot=True,
            boot_profile_id="s2c-first-degree22-da3-q43-dnum4-real-only",
            boot_in_level=5,
            boot_out_level=23,
            boot_latency_us=20500.0,
            boot_range_cap=0.48,
            cost_profile="poseidon_gpu32768_s2c_q43dnum4_real",
            security_tier="128bit_budget_verified",
            real_only_boot=True,
            notes="Q43/P11 layered min-dnum (dnum=1 through Q28, dnum=4 at Q43), max log2(PQ)=1777.31 < 1782.",
        ),
        CryptoParamSpec(
            name="poseidon_q43_dnum4_dual",
            backend="poseidon",
            log_n=16,
            scale_bits=40,
            q_primes=Q43_PRIMES,
            p_pool=Q43_P_POOL,
            peak_p_count=Q43_PEAK_P_COUNT,
            layered_special=True,
            supports_boot=True,
            boot_profile_id="s2c-first-degree22-da3-q43-dnum4",
            boot_in_level=5,
            boot_out_level=23,
            boot_latency_us=25500.0,
            boot_range_cap=0.48,
            cost_profile="poseidon_gpu32768_s2c_q43dnum4",
            security_tier="128bit_budget_verified",
            real_only_boot=False,
            notes="Dual-branch EvalMod Q43/P11 layered min-dnum=4, max log2(PQ)=1777.31 < 1782.",
        ),
        CryptoParamSpec(
            name="hefra_n14_single_128bit",
            backend="hefra",
            log_n=14,
            scale_bits=45,
            q_primes=n14_q,
            p_pool=n14_p,
            peak_p_count=2,
            layered_special=False,
            supports_boot=False,
            boot_profile_id=None,
            boot_in_level=None,
            boot_out_level=None,
            boot_latency_us=None,
            boot_range_cap=None,
            cost_profile="poseidon_gpu8192",
            security_tier="128bit_ternary",
            hefra_catalog="single",
            max_mult_depth=6 - HEFRA_EXTRA_DEPTH,
            notes="Compact N=16384 shallow non-bootstrap 128-bit-ternary single u64 tier (depth<=5).",
        ),
        CryptoParamSpec(
            name="hefra_n15_single_128bit",
            backend="hefra",
            log_n=15,
            scale_bits=45,
            q_primes=n15_q,
            p_pool=n15_p,
            peak_p_count=2,
            layered_special=False,
            supports_boot=False,
            boot_profile_id=None,
            boot_in_level=None,
            boot_out_level=None,
            boot_latency_us=None,
            boot_range_cap=None,
            cost_profile="poseidon_gpu32768_s2c_q43dnum4_real",
            security_tier="128bit_ternary",
            hefra_catalog="single",
            max_mult_depth=15 - HEFRA_EXTRA_DEPTH,
            notes="Medium N=32768 non-bootstrap single u64 tier, 14 circuit levels plus one for Stage 1.",
        ),
        CryptoParamSpec(
            name="hefra_n16_single_128bit",
            backend="hefra",
            log_n=16,
            scale_bits=45,
            q_primes=n16_s_q,
            p_pool=n16_s_p,
            peak_p_count=2,
            layered_special=False,
            supports_boot=False,
            boot_profile_id=None,
            boot_in_level=None,
            boot_out_level=None,
            boot_latency_us=None,
            boot_range_cap=None,
            cost_profile="poseidon_gpu32768_s2c_q43dnum4_real",
            security_tier="128bit_ternary",
            hefra_catalog="single",
            max_mult_depth=35 - HEFRA_EXTRA_DEPTH,
            notes="Deep N=65536 non-bootstrap single u64 tier, 34 circuit levels plus one for Stage 1.",
        ),
        CryptoParamSpec(
            name="hefra_n16_dual_128bit",
            backend="hefra",
            log_n=16,
            scale_bits=54,
            q_primes=n16_d_q,
            p_pool=n16_d_p,
            peak_p_count=4,
            layered_special=False,
            supports_boot=False,
            boot_profile_id=None,
            boot_in_level=None,
            boot_out_level=None,
            boot_latency_us=None,
            boot_range_cap=None,
            cost_profile="poseidon_gpu32768_s2c_q43dnum4",
            security_tier="128bit_ternary",
            hefra_catalog="dual",
            max_mult_depth=29 - HEFRA_EXTRA_DEPTH,
            notes="High-precision N=65536 dual u32 tier, 28 circuit levels plus one for Stage 1.",
        ),
        CryptoParamSpec(
            name="hefra_q43_p11_boot_real",
            backend="hefra",
            log_n=16,
            scale_bits=40,
            q_primes=Q43_PRIMES,
            p_pool=Q43_P_POOL[:Q43_PEAK_P_COUNT],
            peak_p_count=Q43_PEAK_P_COUNT,
            layered_special=False,
            supports_boot=True,
            boot_profile_id="bench-ckks-bootstrap-s2c-real{k=17}",
            boot_in_level=6,
            boot_out_level=24,
            boot_latency_us=255000.0,
            boot_range_cap=1.0,
            cost_profile="hefra_a800_q43_p11_boot",
            security_tier="128bit_budget_verified",
            hefra_catalog="dual",
            real_only_boot=True,
            notes="Hefra 8c7c62f native Q43/P11 dnum=4 real-projection GPU bootstrap (Q6->Q24, 18 usable levels, u32 resident coeff, allow_research=True).",
        ),
        CryptoParamSpec(
            name="poseidon_q50_p25_research",
            backend="poseidon",
            log_n=16,
            scale_bits=40,
            q_primes=q50_q,
            p_pool=q50_p,
            peak_p_count=25,
            layered_special=False,
            supports_boot=True,
            boot_profile_id="s2c-first-degree59-da2-q50p25",
            boot_in_level=5,
            boot_out_level=30,
            boot_latency_us=34200.0,
            boot_range_cap=0.24,
            cost_profile="poseidon_gpu32768_s2c_q50p25",
            security_tier="research_not_met",
            notes="Legacy R29 research Q50/P25 profile (log2(PQ) > 2300, rejected by default 128-bit guard).",
        ),
    )
    return {spec.name: spec for spec in specs}


CRYPTO_CATALOG: dict[str, CryptoParamSpec] = _build_catalog()


def get_crypto_profile(name: str) -> CryptoParamSpec:
    if name not in CRYPTO_CATALOG:
        raise KeyError(f"Unknown crypto_profile {name!r}; available: {', '.join(sorted(CRYPTO_CATALOG))}")
    return CRYPTO_CATALOG[name]


def list_crypto_profiles(*, include_research: bool = False) -> list[CryptoParamSpec]:
    return [spec for spec in CRYPTO_CATALOG.values() if include_research or spec.is_128bit_compliant]


def catalog_prompt_summary(*, include_research: bool = False) -> list[dict]:
    """Compact structured summary exposed to the LLM planner in initial_message."""
    rows = []
    for spec in list_crypto_profiles(include_research=include_research):
        audit = audit_crypto_profile(spec)
        rows.append(
            dict(
                crypto_profile=spec.name,
                backend=spec.backend,
                slots=spec.slots,
                scale_bits=spec.scale_bits,
                q_count=spec.q_count,
                peak_dnum=audit["peak_dnum"],
                single_digit_max_q=audit["single_digit_max_q"],
                max_log2_pq=audit["max_log2_pq"],
                budget_bits=audit["budget_bits"],
                security_tier=spec.security_tier,
                supports_boot=spec.supports_boot,
                usable_levels=spec.usable_levels,
                boot_in_level=spec.boot_in_level,
                boot_out_level=spec.boot_out_level,
                boot_latency_us=spec.boot_latency_us,
                hefra_catalog=spec.hefra_catalog,
            )
        )
    return rows


def estimate_crypto_adjusted_cost(base_cost: Mapping, spec: CryptoParamSpec) -> dict:
    """Jointly price NTT ring degree, key-switch dnum digits, EVK memory, and Boot latency.

    Uses the base CostEngine operation counts so every parameter tier is scored on a
    comparable physical A800 scale (microseconds and GiB).
    """
    counts = base_cost.get("counts") or {}
    rot = int(counts.get("rot", 0))
    mul_cc = int(counts.get("mul_cc", 0))
    mul_cp = int(counts.get("mul_cp", 0))
    add = int(counts.get("add", 0)) + int(counts.get("sub", 0)) + int(counts.get("neg", 0))
    boots = int(base_cost.get("boots_pred", 0))
    max_depth = int(base_cost.get("max_depth", 0))
    rot_keys = int(base_cost.get("rot_keys", 0))
    distinct_consts = int(base_cost.get("distinct_consts", 0))

    if not spec.supports_boot and max_depth > spec.usable_levels:
        return dict(
            feasible_for_depth=False,
            reason=f"max_depth={max_depth} exceeds non-boot usable_levels={spec.usable_levels}",
            latency_pred_us=math.inf,
            evk_vram_gib=math.inf,
            const_vram_gib=math.inf,
            total_vram_gib=math.inf,
            effective_dnum=spec.peak_dnum,
        )

    n_scale = spec.poly_degree / 65536.0
    # Compute active average Q prefix and corresponding effective keyswitch digit count.
    if spec.max_total_depth is not None and spec.hefra_catalog == "dual":
        active_q = min(spec.q_count, 3 + 2 * (max_depth + HEFRA_EXTRA_DEPTH))
    else:
        active_q = min(spec.q_count, max(2, max_depth + 2))
    if spec.supports_boot and spec.boot_out_level is not None:
        active_q = min(spec.q_count, max(active_q, spec.boot_out_level + 1))
    audit = audit_crypto_profile(spec)
    if spec.layered_special and active_q <= audit["single_digit_max_q"]:
        effective_dnum = 1
        effective_p = active_q
    else:
        effective_dnum = math.ceil(active_q / spec.peak_p_count)
        effective_p = spec.peak_p_count

    # Empirical A800 per-op baseline at N=65536 scaled by ring degree, active limbs, and dnum.
    # Calibrated separately for Hefra (8c7c62f resident coeff + multi-MAC/hoisted A800 measurements)
    # and Poseidon (GPU S2C eager runner measurements).
    limb_factor = active_q / 24.0
    ks_factor = (0.55 + 0.45 * effective_dnum) * (0.65 + 0.35 * limb_factor)
    if spec.backend == "hefra":
        dual_factor = 1.055 if spec.hefra_catalog == "dual" else 1.0
        # Anchored to A800 P2B/R31 measurements:
        #   bert_l0_qkv4h_unfused->hoisted (-90 rot = -25.39 ms => ~282 us/rot at low depth),
        #   r30_bert_sst2_head (single 2.618 s / dual 2.761 s at depth 13),
        #   hefra@8c7c62f B4.7.3 18-Boot ResNet-20 (5.251 s, 9.82 GiB EVK+PT).
        rot_us = rot * 340.0 * n_scale * ks_factor * dual_factor
        mul_cc_us = mul_cc * 680.0 * n_scale * ks_factor * dual_factor
        mul_cp_us = mul_cp * 135.0 * n_scale * (0.45 + 0.55 * limb_factor) * dual_factor
        add_us = add * 12.0 * n_scale * (0.45 + 0.55 * limb_factor) * dual_factor
        boot_us = boots * (spec.boot_latency_us or 0.0) if spec.supports_boot else 0.0
        total_us = rot_us + mul_cc_us + mul_cp_us + add_us + boot_us

        # Hefra u32 (dual/Q43) uses 4-byte limbs (0.25 MiB at N=65536); u64 (single) uses 8-byte limbs (0.5 MiB).
        # Compact EVK storage mounts each key only up to its highest used Q (~0.52x full Q+P).
        word_mib = (0.25 if spec.hefra_catalog == "dual" else 0.5) * n_scale
        evk_count = rot_keys + (1 if mul_cc > 0 else 0)
        compact_factor = 0.52 if spec.supports_boot else 0.85
        evk_mib = evk_count * 2.0 * effective_dnum * (active_q + effective_p) * word_mib * compact_factor
        if spec.supports_boot:
            # Resident coeff slab format (N * 8B = 0.5 MiB per distinct app PT) + frozen boot PTs (~2.2 GiB).
            const_mib = distinct_consts * (0.5 * n_scale) + 2250.0
            boot_ws_mib = 3200.0 * n_scale  # arena + persistent tables + workspace (B4.7.3: ~3.3 GiB)
        else:
            const_mib = distinct_consts * active_q * word_mib * 0.35
            boot_ws_mib = 384.0 * n_scale
        total_vram_gib = (evk_mib + const_mib + boot_ws_mib) / 1024.0
    else:
        dual_factor = 1.075 if spec.hefra_catalog == "dual" else 1.0
        rot_us = rot * 520.0 * n_scale * ks_factor * dual_factor
        mul_cc_us = mul_cc * 920.0 * n_scale * ks_factor * dual_factor
        mul_cp_us = mul_cp * 95.0 * n_scale * (0.5 + 0.5 * limb_factor) * dual_factor
        add_us = add * 14.0 * n_scale * (0.5 + 0.5 * limb_factor) * dual_factor
        boot_us = boots * (spec.boot_latency_us or 0.0) if spec.supports_boot else 0.0
        total_us = rot_us + mul_cc_us + mul_cp_us + add_us + boot_us

        word_mib = 0.5 * n_scale * (1.05 if spec.hefra_catalog == "dual" else 1.0)
        evk_count = rot_keys + (1 if mul_cc > 0 else 0)
        evk_mib = evk_count * 2.0 * effective_dnum * (active_q + effective_p) * word_mib
        const_mib = distinct_consts * active_q * word_mib * 0.45
        boot_ws_mib = (12000.0 if spec.q_count >= 50 else 6500.0) if (spec.supports_boot and boots > 0) else 512.0 * n_scale
        total_vram_gib = (evk_mib + const_mib + boot_ws_mib) / 1024.0

    return dict(
        feasible_for_depth=True,
        reason=None,
        latency_pred_us=round(total_us, 3),
        op_breakdown_us=dict(
            rot=round(rot_us, 2),
            mul_cc=round(mul_cc_us, 2),
            mul_cp=round(mul_cp_us, 2),
            add=round(add_us, 2),
            boot=round(boot_us, 2),
        ),
        boots_pred=boots if spec.supports_boot else 0,
        active_q=active_q,
        effective_dnum=effective_dnum,
        peak_dnum=audit["peak_dnum"],
        evk_vram_gib=round(evk_mib / 1024.0, 4),
        const_vram_gib=round(const_mib / 1024.0, 4),
        total_vram_gib=round(total_vram_gib, 4),
        max_log2_pq=audit["max_log2_pq"],
        budget_bits=audit["budget_bits"],
        security_tier=spec.security_tier,
    )
