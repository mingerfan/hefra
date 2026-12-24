"""Shape-only planning for the fixed Arranger kernel catalog.

The MCP surface accepts public dimensions and sparse diagonal offsets only.
Planning never loads an input file, user model or Python source.
"""

from collections import Counter
from functools import lru_cache, partial

import numpy as np

from .backends.base import run_program
from .backends.dag import DagBackend
from .crypto_params import HEFRA_EXTRA_DEPTH, audit_crypto_profile, list_crypto_profiles
from .kernels.ling_logits import ling_logits
from .kernels.ling_router import SLOTS, ling_router
from .kernels.moe_routing import _boundary, _schedule
from .kernels.private_forest import _capacity
from .kernels.private_graph import (
    _diagonal_split, private_egonet_2layer_batched8, private_egonet_2layer_single,
)
from .kernels.scan_and_state import kda_decode_step_compact, kda_prefill_wy_compact


def _integer(value, label, minimum=1, maximum=SLOTS):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _cost(kernel, depth, cc, cp, rotations, inputs=1, outputs=1):
    return dict(kernel=kernel, max_depth=depth, cc=cc, cp=cp, rotations=rotations,
                inputs=inputs, outputs=outputs)


def ling_circuit(mode, bias):
    if mode == "ling_diag":
        return partial(ling_logits, bias=bias)
    server = mode == "ling_pack_p"
    return partial(ling_router, packing="server" if server else "compact", strategy="blocks",
                   bits=22, server_bias=bias if server else None)


@lru_cache(maxsize=7)
def _fixed(mode):
    """Count only the graph reachable from the declared outputs, as the exporter does."""
    kernels = {
        "decode": (kda_decode_step_compact, 6),
        "prefill": (kda_prefill_wy_compact, 6),
        "single": (private_egonet_2layer_single, 2),
        "batch8": (private_egonet_2layer_batched8, 2),
    }
    if mode in kernels:
        circuit, inputs = kernels[mode]
        name = circuit.__name__
    else:
        circuit, inputs = ling_circuit(mode, np.zeros(128)), 1
        name = circuit.func.__name__
    dag = DagBackend(SLOTS)
    outputs = run_program(dag, circuit, inputs)
    live = {v.nid for v in outputs}
    depth = max(dag._depth[v] for v in live)
    for i in reversed(range(len(dag.kind))):
        if i in live:
            live.update(dag.args[i])
    ops = Counter(dag.kind[i] for i in live)
    return _cost(name, depth, ops["mul_cc"], ops["mul_cp"], ops["rot"], inputs, len(outputs))


def _map_rotations(period, outputs):
    # All displacements are emitted even for sparse private masks.
    return min(step - 1 + outputs * (period // step - 1)
               for step in (1 << i for i in range(period.bit_length())))


def _tree(slots, *, n_features, depth, n_trees=None, mode="oblivious", bits=8, batch_size=1,
          unique_splits=None, n_leaves=None, missing=False, fused_extract=False):
    _integer(n_features, "n_features")
    _integer(bits, "bits", maximum=63)
    # Compiled paths may have no tree boundaries. A constant forest has one
    # leaf per tree. For other path sets use the minimum number of roots.
    if n_trees is None:
        n_trees = n_leaves if depth == 0 and n_leaves is not None else 1
    _integer(n_trees, "n_trees")
    _integer(batch_size, "batch_size")
    if type(missing) is not bool or type(fused_extract) is not bool:
        raise ValueError("missing and fused_extract must be booleans")
    if mode not in ("oblivious", "gbdt"):
        raise ValueError("tree mode must be oblivious or gbdt")
    batch, nf = _capacity(batch_size), _capacity(n_features)
    if mode == "oblivious":
        _integer(depth, "depth", maximum=15)
        if missing or unique_splits is not None or n_leaves is not None:
            raise ValueError("oblivious mode requires complete trees without missing inputs")
        leaves, period = _capacity(n_trees) << depth, _capacity(depth)
        kernel = "private_oblivious_forest"
    else:
        _integer(depth, "depth", minimum=0)
        if n_leaves is None:
            _integer(depth, "complete tree depth", 0, 15)
            n_leaves = n_trees << depth
        leaves = _integer(n_leaves, "n_leaves")
        unique = _integer(unique_splits, "unique_splits", int(depth > 0), leaves - n_trees)
        if depth > leaves - n_trees or (depth == 0 and (unique or leaves != n_trees)):
            raise ValueError("inconsistent GBDT leaves, depth or split count")
        period = _capacity(max(1, unique))
        kernel = "private_gbdt_forest"
    required = batch * max(nf, leaves, period)
    if not depth:
        return required, mode, _cost(kernel, 1, 0, 1, 0, bits + int(missing))

    # The comparator prunes equality along the path to the least significant bit.
    cc = 2 * (bits - 1) - (bits - 1).bit_count() + depth - 1
    cp = (2 * bits - 1) * nf if fused_extract else bits * (nf + 1)
    rotations = _map_rotations(nf, 1) + (bits - 1) * _map_rotations(nf, 2 if fused_extract else 1)
    cp += depth * period + 1
    rotations += _map_rotations(period, depth) + max(0, (slots // batch).bit_length() - 1)
    if missing:
        cp += depth * nf
        rotations += _map_rotations(nf, depth)
    levels = (3 if fused_extract else 4) + (bits - 1).bit_length() + (depth - 1).bit_length()
    return required, mode, _cost(kernel, levels, cc, cp, rotations, bits + int(missing))


def _ssm(slots, *, length, state_dim):
    _integer(length, "length", 2)
    _integer(state_dim, "state_dim")
    if length & (length - 1):
        raise ValueError("affine scan length must be a power of two")
    levels = length.bit_length() - 1
    count = 2 * levels - 1
    return length * state_dim, "affine", _cost("affine_scan_kogge_stone", levels + 1, count, 1, count, 2)


def _kda(slots, *, length, state_dim=128, heads=2):
    if (_integer(length, "length") not in (1, 32) or _integer(state_dim, "state_dim") != 128
            or _integer(heads, "heads") != 2):
        raise ValueError("compact KDA requires 1 or 32 tokens, two heads and state_dim=128")
    mode = "decode" if length == 1 else "prefill"
    return SLOTS, mode, _fixed(mode)


def _gnn(slots, *, mode="private", n_nodes=64, features=64, batch_graphs=1, offsets=None):
    _integer(n_nodes, "n_nodes")
    _integer(features, "features")
    _integer(batch_graphs, "batch_graphs")
    if mode == "private":
        if offsets is not None or batch_graphs not in (1, 8) or max(n_nodes, features) > 64:
            raise ValueError("private Ego-Net requires 1 or 8 graphs of up to 64 nodes and 64 features")
        entry = "single" if batch_graphs == 1 else "batch8"
        return SLOTS, entry, _fixed(entry)
    if mode != "public" or batch_graphs != 1:
        raise ValueError("expected one public graph or private Ego-Nets")
    # Without public support information, price the full set of diagonals.
    if offsets is None:
        offsets = range(1 - n_nodes, n_nodes)
    elif not isinstance(offsets, (list, tuple)) or len(offsets) > 2 * n_nodes - 1:
        raise ValueError("expected a list of distinct src-dst offsets")
    support = {_integer(i, "offset", 1 - n_nodes, n_nodes - 1) for i in offsets}
    if len(support) != len(offsets):
        raise ValueError("expected distinct src-dst offsets")
    shifts = {i * features % slots for i in support}
    _, rotations = _diagonal_split(shifts, slots)
    return n_nodes * features, mode, _cost("public_graph_aggregate", 1, 0, max(1, len(shifts)), rotations)


def _router(slots, *, num_experts, k, mode="rank_sum", batch_size=None, layout="cyclic",
            gap=0.1, packing=None):
    e = _integer(num_experts, "num_experts", 2)
    _integer(k, "k", 1, e)
    if mode == "ling_3_0_tiny":
        choices = {"compact": "ling_pack_c", "server": "ling_pack_p", "logits": "ling_diag"}
        if packing is None:
            packing = "compact"
        if packing not in choices:
            raise ValueError("select Ling packing compact, server or logits")
        mode = choices[packing]
    elif packing is not None:
        raise ValueError("packing is specific to ling_3_0_tiny")
    if mode in ("ling_pack_c", "ling_pack_p", "ling_diag"):
        if ((e, k) != (128, 8) or (batch_size is not None and _integer(batch_size, "batch_size") != 2)
                or layout != "cyclic" or gap != 0.1):
            raise ValueError("Ling routing uses two tokens and 128 experts with k=8")
        return SLOTS, mode, _fixed(mode)
    if mode != "rank_sum" or e & (e - 1) or layout not in ("cyclic", "panel"):
        raise ValueError("rank_sum requires power-of-two experts and cyclic or panel layout")
    if type(gap) not in (int, float) or not 0 < gap < 2:
        raise ValueError("gap must be in (0,2)")
    tokens = 1 if batch_size is None else _integer(batch_size, "batch_size")
    required = tokens * (e if layout == "cyclic" else e * e)
    kernel = "rank_sum_topk_mask"
    if k == e:
        return required, mode, _cost(kernel, 1, 0, 1, 0)
    _, first, error = _schedule(gap / 2, 6)
    _, shift, second = _boundary(e, k, error, None)
    h = len(second) + int(shift is not None)
    depth = 1 + 2 * (len(first) + h)
    if layout == "cyclic":
        cost = _cost(kernel, depth, e * len(first) + 2 * h, 1, e - 1)
    else:
        step = 1 << ((e.bit_length() - 1) // 2)
        rotations = step - 1 + e // step - 1 + e.bit_length() - 1
        cost = _cost(kernel, depth, depth - 1, e + 1, rotations)
    return required, mode, cost


def _moe_parallel(slots, *, n_experts=128, hidden_dim=1536, ffn_dim=512, split_down=True):
    from .kernels.moe_parallel import MoEShape, moe_cost

    if type(split_down) is not bool:
        raise ValueError("split_down must be boolean")
    shape = MoEShape(n_experts, hidden_dim, ffn_dim)
    return SLOTS, "split" if split_down else "joint", dict(
        kernel="moe_parallel_split_layer", **moe_cost(shape, split_down))


@lru_cache(maxsize=32)
def _mla_cost(shape, compact, balanced, rounds):
    from .kernels.mla_hybrid import rotation_report

    report = rotation_report(shape, compact_rotations=compact, balanced=balanced, rounds=rounds)
    return {k: v for k, v in report.items() if k not in ("sources", "substitutions", "baby")}


def _mla_hybrid(slots, *, t=32, d_model=1536, n_heads=16, d_latent=512, d_rope=64,
                compact_rotations=True, balanced=True, rounds=10):
    from .kernels.mla_hybrid import MLAShape

    if type(compact_rotations) is not bool or type(balanced) is not bool:
        raise ValueError("expected boolean compact_rotations and balanced")
    _integer(rounds, "rounds", 1, 10)
    shape = MLAShape(t, d_model, n_heads, d_latent, d_rope)
    return SLOTS, "compact" if compact_rotations else "direct", dict(
        kernel="mla_hybrid", **_mla_cost(shape, compact_rotations, balanced, rounds))


def _memory_plan(cost, depth):
    # A800 Round 3 observed ~0.46 GiB per full-depth key at d=35. Include
    # the relinearization key. This estimate is not a runtime allocation.
    keys = cost["unique_rot_keys"] + 1
    per_key = 0.46 * (depth + 3) * ((depth + 2) // 2) / (38 * 18)
    evk = round(keys * per_key, 5)
    total = round(evk + cost["estimated_slab_gib"], 5)
    return dict(evk_count=keys, estimated_evk_gib=evk, estimated_parameter_gib=total,
                parameter_residency="resident" if total < 68 else "auto")


_PLANNERS = {"tree": _tree, "ssm": _ssm, "kda": _kda, "gnn": _gnn, "moe_router": _router,
             "mla_hybrid": _mla_hybrid, "moe_parallel": _moe_parallel}


def plan_hetero(kind, *, catalog=None, crypto_profile=None, extra_depth=HEFRA_EXTRA_DEPTH, **config):
    """Choose the smallest admissible native ring. Only non-bootstrap tiers are eligible."""
    if kind not in _PLANNERS:
        raise ValueError("unknown hetero kind")
    _integer(extra_depth, "extra_depth", HEFRA_EXTRA_DEPTH, 35)
    if catalog is None and crypto_profile is None:
        catalog = "single"
    for spec in sorted(list_crypto_profiles(), key=lambda p: p.poly_degree):
        if (spec.backend != "hefra" or spec.supports_boot or spec.security_tier != "128bit_ternary"
                or (crypto_profile is not None and spec.name != crypto_profile)
                or (catalog is not None and spec.hefra_catalog != catalog)):
            continue
        if kind in ("mla_hybrid", "moe_parallel") and (spec.slots != SLOTS or spec.hefra_catalog != "single"):
            continue
        required, mode, cost = _PLANNERS[kind](spec.slots, **config)
        total = cost["max_depth"] + extra_depth
        if required > spec.slots or total > spec.max_total_depth or cost["inputs"] > 64:
            continue
        audit = audit_crypto_profile(spec)
        if not audit["budget_ok"] or audit["max_log2_pq"] >= audit["budget_bits"]:
            continue
        if "unique_rot_keys" in cost:
            cost.update(recommended_profile=spec.name, **_memory_plan(cost, total))
        return dict(kind=kind, mode=mode, **cost, crypto_profile=spec.name, catalog=spec.hefra_catalog,
                    security_profile="128-bit-ternary", encode_route="auto", ring_degree=spec.poly_degree,
                    slots=spec.slots, required_slots=required, extra_depth=extra_depth, depth_with_extra=total,
                    max_mult_depth=spec.max_mult_depth, max_total_depth=spec.max_total_depth, bootstrap_count=0,
                    budget_ok=True, budget_bits=audit["budget_bits"], max_log2_pq=audit["max_log2_pq"])
    raise ValueError("no non-bootstrap 128-bit Hefra profile fits the requested catalog, slots and depth")
