"""Unified, offline-verified export of native Arranger kernels to Hefra."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, NotRequired, TypedDict

import numpy as np

from hefra_arranger_bridge import ExportBundle, export_callable
from hefra_arranger_bridge.audit import replay_export

from .backends.base import run_program
from .backends.mock import MockBackend
from .crypto_params import HEFRA_EXTRA_DEPTH
from .hetero_plan import ling_circuit, plan_hetero
from .kernels.ling_logits import pack_logits
from .kernels.ling_router import pack_scores
from .kernels.moe_routing import rank_sum_topk_mask
from .kernels.private_forest import (
    CompiledForest, _capacity, compile_tree_ensemble, encode_client_feature_bits,
    private_gbdt_forest, private_oblivious_forest,
)
from .kernels.private_graph import (
    _edges, private_egonet_2layer_batched8, private_egonet_2layer_single, public_graph_aggregate,
)
from .kernels.scan_and_state import (
    affine_scan_kogge_stone, kda_decode_step_compact, kda_prefill_wy_compact,
)


class ObliviousTreeSpec(TypedDict):
    """Server-only symmetric tests [tree, level] and values [tree, leaf]."""

    feature_indices: np.ndarray
    thresholds: np.ndarray
    leaf_weights: np.ndarray
    base: NotRequired[float]
    bits: NotRequired[int]


@dataclass
class _Case:
    plan: dict
    circuit: Callable
    inputs: list
    reference: list
    layout: dict
    source: str = "provided"
    decode: Callable | None = None


def _array(value, shape, label):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{label} requires finite values of shape {shape}")
    return a


def _pad(x, slots):
    return np.pad(x.ravel(), (0, slots - x.size))


def _gbdt_reference(forest, x, missing):
    """Unpacked per-sample path evaluation, independent of the periodic slot maps."""
    scores = np.empty(len(x))
    for i, row in enumerate(x):
        active = np.ones(len(forest.leaf_weights), dtype=bool)
        for ids, signs, corrections in zip(forest.path_indices, forest.signs,
                                           forest.missing_correction, strict=True):
            features = forest.features[ids]
            lt = row[features] < forest.thresholds[ids]
            literal = np.where(signs == 0, 1, lt == (signs > 0))
            if missing is not None:
                literal += corrections * missing[i, features]
            active &= literal == 1
        scores[i] = forest.base + forest.leaf_weights[active].sum()
    return scores


def _tree(plan, model, *, X_int, missing_mask=None, fused_extract=False, mode=None, bits=None):
    x = np.asarray(X_int)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or not x.size or x.dtype.kind not in "biuf":
        raise ValueError("tree inputs must be nonempty [sample, feature]")
    batch, nf = x.shape
    public = dict(n_features=nf, batch_size=batch, fused_extract=fused_extract)
    if isinstance(model, dict) and "feature_indices" in model:
        shape = np.shape(model["feature_indices"])
        if len(shape) != 2:
            raise ValueError("expected a matrix of tree features")
        if mode is None and "default_left" not in model and missing_mask is None and 1 <= shape[1] <= 15:
            if np.shape(model["leaf_weights"]) == (shape[0], 1 << shape[1]):
                mode = "oblivious"
    if mode == "oblivious":
        if not isinstance(model, dict) or "feature_indices" not in model or missing_mask is not None:
            raise ValueError("oblivious mode needs a complete symmetric spec and observed features")
        f, cuts = np.asarray(model["feature_indices"]), np.asarray(model["thresholds"])
        weights, base = np.asarray(model["leaf_weights"], dtype=float), float(model.get("base", 0.0))
        bits = model.get("bits", 8) if bits is None else bits
        trees, depth = f.shape
        info = plan(mode=mode, bits=bits, n_trees=trees, depth=depth, **public)
        if (f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= nf or cuts.shape != f.shape
                or weights.shape != (trees, 1 << depth)):
            raise ValueError("invalid symmetric feature indices, tests or leaves")
        kernel = partial(private_oblivious_forest, feature_indices=f, thresholds=cuts,
                         leaf_weights=weights, base=base, fused_extract=fused_extract)
        leaf = np.zeros((batch, trees), dtype=np.int64)
        for d in range(depth):
            leaf = leaf * 2 + (x[:, f[:, d]] >= cuts[:, d])
        scores = weights[np.arange(trees), leaf].sum(axis=1) + base
    else:
        if mode not in (None, "gbdt"):
            raise ValueError("unknown forest mode")
        if isinstance(model, dict) and bits is not None:
            model = dict(model, bits=bits)
        forest = model if isinstance(model, CompiledForest) else compile_tree_ensemble(model)
        if nf < forest.n_features or (bits is not None and bits != forest.bits):
            raise ValueError("input domain incompatible with compiled forest")
        bits = forest.bits
        leaves = len(forest.leaf_weights)
        depth = len(forest.signs)
        info = plan(mode="gbdt", bits=bits, n_leaves=leaves, depth=depth, missing=missing_mask is not None,
                    unique_splits=forest.unique_splits, **public)
        kernel = partial(private_gbdt_forest, compiled_forest=forest, fused_extract=fused_extract)

    slots = info["slots"]
    planes = encode_client_feature_bits(x, slots=slots, bits=bits, missing_mask=missing_mask)
    layout = planes.layout
    if info["mode"] == "gbdt":
        mask = None if missing_mask is None else np.asarray(missing_mask, dtype=bool).reshape(x.shape)
        scores = _gbdt_reference(forest, x if mask is None else np.where(mask, 0, x), mask)
    padded = np.pad(scores, (0, _capacity(batch) - batch), mode="edge")
    ref = np.tile(padded, slots // padded.size)
    return _Case(info, lambda b, *xs: kernel(b, layout.bind(xs)), planes, [ref],
                 dict(**public, bits=bits, missing=missing_mask is not None, output="replicated_scores"))


def _ssm(plan, *, length, state_dim, a=None, u=None):
    info = plan(length=length, state_dim=state_dim)
    shape = (length, state_dim)
    sample = a is None and u is None
    if sample:
        rng = np.random.default_rng(208)
        a, u = rng.uniform(0.2, 1.0, shape), rng.normal(0, 0.2, shape)
    a, u = _array(a, shape, "a"), _array(u, shape, "u")
    y = np.empty_like(u)
    y[0] = u[0]
    for t in range(1, length):
        y[t] = a[t] * y[t - 1] + u[t]
    inputs = [_pad(x.T, info["slots"]) for x in (a, u)]
    return _Case(info, partial(affine_scan_kogge_stone, length=length), inputs, [_pad(y.T, info["slots"])],
                 dict(length=length, state_dim=state_dim, slot_axes=["state", "time"]),
                 "synthetic" if sample else "provided")


def _gnn(plan, *, x=None, adj=None, adj_sparse=None, mode=None, n_nodes=None, features=None, batch_graphs=None):
    if adj_sparse is not None:
        if adj is not None or mode not in (None, "public"):
            raise ValueError("adj_sparse is a public adjacency, supply it only once")
        adj, mode = adj_sparse, "public"
    mode = mode or ("public" if hasattr(adj, "tocoo") or isinstance(adj, tuple) else "private")
    sample = x is None and adj is None
    if sample:
        n_nodes = 64 if n_nodes is None else n_nodes
        features = 64 if features is None else features
        batch_graphs = 1 if batch_graphs is None else batch_graphs
        plan(mode=mode, n_nodes=n_nodes, features=features, batch_graphs=batch_graphs)
        rng = np.random.default_rng(304 + batch_graphs)
        x = rng.normal(0, 0.25, (batch_graphs, n_nodes, features))
        if mode == "public":
            row = np.arange(n_nodes)
            adj = row, (row + 1) % n_nodes, np.ones(n_nodes)
        else:
            edges = rng.random((batch_graphs, n_nodes, n_nodes)) < 0.06
            adj = (edges | edges.transpose(0, 2, 1) | np.eye(n_nodes, dtype=bool)).astype(float)
            degree = adj.sum(axis=2)
            adj /= np.sqrt(degree[:, :, None] * degree[:, None, :])
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or not np.isfinite(x).all() or adj is None:
        raise ValueError("supply adj and finite node features [graph, node, feature]")
    batch, nodes, width = x.shape
    if any(v is not None and (type(v) is not int or v != actual)
           for v, actual in zip((batch_graphs, n_nodes, features), x.shape, strict=True)):
        raise ValueError("graph dimensions disagree with node features")
    dims = dict(n_nodes=nodes, features=width, batch_graphs=batch)
    if mode == "public":
        rows, cols, data = _edges(adj, nodes)
        info = plan(mode=mode, offsets=np.unique(cols - rows).tolist(), **dims)
        circuit = partial(public_graph_aggregate, adj_sparse=(rows, cols, data), n_nodes=nodes, features=width)
        inputs = [_pad(x, info["slots"])]
        y = np.zeros_like(x[0])
        np.add.at(y, rows, data[:, None] * x[0, cols])
        ref = _pad(y, info["slots"])
    else:
        info = plan(mode=mode, **dims)
        a = np.asarray(adj, dtype=float)
        if a.ndim == 2:
            a = a[None]
        a = _array(a, (batch, nodes, nodes), "adj")
        centers = (a @ (a @ x))[:, 0]
        # The two private layouts use fixed 64-node tiles. Padding never
        # changes the center at node 0 or exposes other nodes in the result.
        a = np.pad(a, ((0, 0), (0, 64 - nodes), (0, 64 - nodes)))
        x = np.pad(x, ((0, 0), (0, 64 - nodes), (0, 64 - width)))
        ref = _pad(centers.T, info["slots"])
        if batch == 1:
            if not np.array_equal(a[0], a[0].T):
                raise ValueError("single private Ego-Net requires symmetric adjacency")
            inputs = [np.repeat(a[0].T[:, :, None], 8, axis=2), np.tile(x[0], (1, 8))]
            circuit = private_egonet_2layer_single
        else:
            row = np.arange(64)
            diag = np.empty((64, 64, batch))
            for d in range(64):
                diag[(row + d // 8 * 8) % 64, d] = a[:, row, (row + d) % 64].T
            inputs = [diag, x.transpose(1, 2, 0)]
            circuit = private_egonet_2layer_batched8
    dims["output"] = "all_nodes" if mode == "public" else "center_feature_graph"
    return _Case(info, circuit, inputs, [ref], dims, "synthetic" if sample else "provided")


def _choose(x, k):
    keep = np.zeros_like(x)
    np.put_along_axis(keep, np.argsort(-x, axis=-1, kind="stable")[..., :k], 1, axis=-1)
    return keep


def _ling(info, scores, logits, bias):
    mode = info["mode"]
    diagonal = mode == "ling_diag"
    sample = scores is None and logits is None and bias is None
    if sample:
        path = Path(__file__).resolve().parents[1] / "results/ling_router/slice.npz"
        with np.load(path, allow_pickle=False) as data:
            bias = data["bias"]
            if diagonal:
                logits = data["logits"][:2]
            else:
                scores = data["s"][:2]
    bias = _array(bias, (128,), "bias")
    if diagonal:
        if scores is not None:
            raise ValueError("ling_diag takes logits")
        inputs = pack_logits(logits, diagonal=True)
        scores = 1 / (1 + np.exp(-np.asarray(logits, dtype=float)))
    else:
        if logits is not None:
            raise ValueError("Ling bit-plane modes take sigmoid scores")
        scores = _array(scores, (2, 128), "scores")
        inputs = pack_scores(scores, bias, packing="compact") if mode == "ling_pack_c" else pack_scores(scores)

    # Independent grouped top-two / top-four / top-eight in token order.
    adjusted = (scores + bias).reshape(2, 8, 16)
    groups = _choose((_choose(adjusted, 2) * adjusted).sum(axis=2), 4)
    mask = _choose(np.where(groups[..., None] > 0, adjusted, -np.inf).reshape(2, 128), 8)
    raw = mask * scores
    if np.any(raw.sum(axis=1) <= 0):
        raise ValueError("Ling selected mass must be positive")
    weights = 2.5 * raw / raw.sum(axis=1, keepdims=True)
    refs = [np.tile(t.reshape(2, 8, 16).T.ravel(), 128) for t in (mask, weights)]
    layout = dict(num_experts=128, k=8, batch_size=2, output_axes=["copy", "expert_in_group", "group", "token"])
    if not diagonal:
        layout["bits"] = 22
    return _Case(info, ling_circuit(mode, bias), inputs, refs, layout, "ling_layer1_slice" if sample else "provided")


def _router(plan, *, num_experts, k, mode="rank_sum", logits=None, scores=None, bias=None,
            server_bias=None, batch_size=None, layout="cyclic", gap=0.1, packing=None):
    if server_bias is not None:
        if bias is not None or mode not in ("ling_3_0_tiny", "ling_pack_p", "ling_diag") or packing == "compact":
            raise ValueError("server_bias must be supplied alone and stay on the server")
        bias = server_bias
    if mode == "ling_3_0_tiny" and packing is None:
        packing = "logits" if logits is not None else "server" if server_bias is not None else "compact"
    if mode != "rank_sum":
        info = plan(num_experts=num_experts, k=k, mode=mode, packing=packing,
                    batch_size=batch_size, layout=layout, gap=gap)
        return _ling(info, scores, logits, bias)
    if scores is not None or bias is not None or packing is not None:
        raise ValueError("rank_sum takes only logits")
    sample = logits is None
    if sample:
        batch = 1 if batch_size is None else batch_size
    else:
        logits = np.asarray(logits, dtype=float)
        if logits.ndim == 1:
            logits = logits[None]
        if logits.ndim != 2 or (batch_size is not None and batch_size != len(logits)):
            raise ValueError("expected [token, expert] logits")
        batch = len(logits)
    info = plan(num_experts=num_experts, k=k, batch_size=batch, mode=mode, gap=gap, layout=layout)
    if sample:
        rng = np.random.default_rng(1931 + num_experts + k)
        z = rng.uniform(gap / 2, 1, (batch, num_experts))
        z[:, k:] *= -1
        logits = rng.permuted(z, axis=1)
    z = _array(logits, (batch, num_experts), "logits")
    ranked = np.sort(-z, axis=1)
    if np.max(np.abs(z)) > 1 or (k < num_experts and np.min(ranked[:, k] - ranked[:, k - 1]) < gap):
        raise ValueError("rank_sum scores outside [-1,1] or insufficient top-k gap")
    copies = num_experts if layout == "panel" else 1
    width = info["slots"] // (copies * num_experts)

    def pack(x):
        return np.tile(np.pad(x.T, ((0, 0), (0, width - batch)), mode="edge").ravel(), copies)

    circuit = partial(rank_sum_topk_mask, num_experts=num_experts, k=k, gap=gap, layout=layout)
    return _Case(info, circuit, [pack(z)], [pack(_choose(z, k))],
                 dict(num_experts=num_experts, k=k, batch_size=batch, layout=layout, gap=gap, stride=width),
                 "synthetic" if sample else "provided")


def _kda(plan, *, length, state_dim=128, heads=2, q=None, k=None, alpha=None, v=None, beta=None,
         state_prev=None):
    info = plan(length=length, state_dim=state_dim, heads=heads)
    shape, state_shape = (length, heads, state_dim), (heads, state_dim, state_dim)
    sample = all(x is None for x in (q, k, alpha, v, beta, state_prev))
    if sample:
        rng = np.random.default_rng(426 + length)
        q, k = rng.normal(0, 0.075, (2, *shape))
        v, alpha = rng.normal(0, 0.3, shape), rng.uniform(0.5, 1.0, shape)
        beta = rng.uniform(0, 1, (length, heads, 1))
        state_prev = rng.normal(0, 0.05, state_shape)
    q, k, alpha, v = (_array(t, shape, name) for t, name in ((q, "q"), (k, "k"), (alpha, "alpha"), (v, "v")))
    if np.shape(beta) == (length, heads):
        beta = np.asarray(beta)[..., None]
    beta = _array(beta, (length, heads, 1), "beta")
    state = np.zeros(state_shape) if state_prev is None else _array(state_prev, state_shape, "state_prev")

    def seq(x):
        return np.tile(x, (state_dim // length, 1, 1))

    inputs = [np.tile(x.transpose(2, 1, 0), (1, 1, state_dim // length)) for x in (q, k, alpha)]
    inputs.extend([seq(v), seq(np.broadcast_to(beta, shape)), state.transpose(1, 0, 2)])
    y = np.empty_like(v)
    for t in range(length):
        pred = state * alpha[t, :, :, None]
        delta = beta[t] * (v[t] - np.einsum("hd,hdv->hv", k[t], pred))
        state = pred + k[t, :, :, None] * delta[:, None, :]
        y[t] = np.einsum("hd,hdv->hv", q[t], state)
    kernel = kda_decode_step_compact if length == 1 else kda_prefill_wy_compact
    return _Case(info, kernel, inputs, [seq(y), state.transpose(1, 0, 2)],
                 dict(length=length, heads=heads, state_dim=state_dim,
                      output_axes=[["time", "head", "value"], ["key", "head", "value"]]),
                 "synthetic" if sample else "provided")


def _moe_parallel(plan, *, n_experts=128, hidden_dim=1536, ffn_dim=512,
                  split_down=True, weights=None, x=None):
    from .kernels.moe_parallel import (
        MoEShape, moe_parallel_reference, moe_parallel_split_layer, pack_moe_hidden, synthetic_moe,
    )

    shape = MoEShape(n_experts, hidden_dim, ffn_dim)
    cfg = dict(**vars(shape), split_down=split_down)
    info = plan(**cfg)
    source = "provided"
    if weights is None and x is None:
        weights, x = synthetic_moe(shape)
        source = "synthetic"
    if not isinstance(weights, Mapping) or x is None:
        raise ValueError("supply both MoE weights and hidden inputs")
    circuit = partial(moe_parallel_split_layer, weights=weights, **cfg)
    packed = pack_moe_hidden(x, shape=shape)
    ref = moe_parallel_reference(x, weights, shape=shape, packed=True)
    return _Case(info, circuit, [packed], ref, dict(**cfg, tokens=2, width=shape.width,
                 output_column=0, groups=8 if n_experts == 128 else 1), source)


def _mla_hybrid(plan, *, t=32, d_model=1536, n_heads=16, d_latent=512, d_rope=64,
                compact_rotations=True, scale=None, den_bounds=None, shift=0.5, rounds=10,
                balanced=True, weights=None, x=None):
    from .kernels.mla_hybrid import (
        MODEL_SCALE, TIGHT_DEN, Hybrid, MLAShape, mla_hybrid_reference, pack_mla_inputs,
        synthetic_mla, unpack_mla_outputs,
    )

    shape = MLAShape(t, d_model, n_heads, d_latent, d_rope)
    opts = dict(scale=MODEL_SCALE if scale is None else scale, den_bounds=TIGHT_DEN if den_bounds is None
                else tuple(den_bounds), shift=shift, rounds=rounds, balanced=balanced)
    info = plan(**vars(shape), compact_rotations=compact_rotations, balanced=balanced, rounds=rounds)
    source = "provided"
    if weights is None and x is None:
        weights, x = synthetic_mla(shape)
        source = "synthetic"
    if not isinstance(weights, Mapping) or x is None:
        raise ValueError("supply both MLA weights and input sequence")
    circuit = Hybrid(weights, **vars(shape), compact_rotations=compact_rotations, **opts)
    packed = pack_mla_inputs(x, shape=shape)
    ref = mla_hybrid_reference(x, weights, shape=shape, **opts)
    layout = dict(**vars(shape), **opts, compact_rotations=compact_rotations,
                  tensors=["prefill", "decode", "latent_cache"])
    return _Case(info, circuit, packed, [ref["y"][:-1], ref["y"][-1:], ref["cache"]], layout,
                 source, partial(unpack_mla_outputs, shape=shape))


def _prepare(kind, plan, model, inputs, config):
    def merge(values):
        if config.keys() & values.keys():
            raise ValueError("supply each input or dimension only once")
        config.update(values)

    if kind != "tree" and model is not None:
        if kind == "moe_router" and isinstance(model, tuple) and len(model) == 3:
            model = dict(zip(("num_experts", "k", "mode"), model, strict=True))
        if not isinstance(model, Mapping):
            raise ValueError("expected a configuration mapping or (num_experts, k, mode)")
        if (kind == "mla_hybrid" and "q_a_proj" in model) or (kind == "moe_parallel" and "gate_proj" in model):
            merge({"weights": model})
        else:
            merge(model)
    if inputs is not None:
        if isinstance(inputs, Mapping):
            merge(inputs)
        elif kind == "tree":
            merge({"X_int": inputs})
        elif kind in ("gnn", "moe_parallel", "mla_hybrid"):
            merge({"x": inputs})
        elif kind == "moe_router":
            mode = config.get("mode", "rank_sum")
            logits = mode in ("rank_sum", "ling_diag") or config.get("packing") == "logits"
            merge({"logits" if logits else "scores": inputs})
        else:
            raise ValueError("expected named input arrays")
    if kind == "tree":
        if model is None or "X_int" not in config:
            raise ValueError("supply a numeric tree ensemble and X_int")
        return _tree(plan, model, **config)
    builders = {"ssm": _ssm, "kda": _kda, "gnn": _gnn, "moe_router": _router,
                "moe_parallel": _moe_parallel, "mla_hybrid": _mla_hybrid}
    if kind not in builders:
        raise ValueError("unknown hetero kind")
    return builders[kind](plan, **config)


def _verify(case, bundle, xs):
    """Check the emitted circuit against both its plan and independent numerical references."""
    info = case.plan
    manifest = bundle.manifest
    fn, = manifest["functions"]
    slots = info["slots"]
    # Constant forests use a single input to produce the encrypted constant.
    indices = list(range(info["inputs"]))
    if info["mode"] == "gbdt" and info["max_depth"] == 1:
        indices = [0]
    if (manifest["slots"] != slots or manifest["ring_degree"] != info["ring_degree"]
            or manifest["total_inputs"] != info["inputs"] or manifest["total_outputs"] != info["outputs"]
            or fn["input_indices"] != indices or not fn["hvm1_limits"]["args_within_64"]
            or fn["output_indices"] != list(range(info["outputs"])) or fn["bootstrap_count"]
            or fn["max_depth"] != info["max_depth"]
            or fn["max_depth"] + info["extra_depth"] > info["max_total_depth"]):
        raise ValueError("export disagrees with the non-bootstrap plan")
    if "unique_rot_keys" in info:
        if fn["rot_key_count"] != info["unique_rot_keys"]:
            raise ValueError("exported rotation key set disagrees with plan")
        # Release the exporter constant pool before replaying a large graph.
        gc.collect()
    audit, outputs = replay_export(bundle)
    ops = Counter(audit["ops"])
    counts = (ops["mul"] + ops["square"], ops["mul_plain"], ops["rotate"])
    if counts != (info["cc"], info["cp"], info["rotations"]):
        raise ValueError(f"exported CC, CP and rotation counts {counts} disagree with plan {info}")

    backend = MockBackend(slots)
    try:
        backend.bind(xs)
        mock = [v.value for v in run_program(backend, case.circuit, len(xs))]
    finally:
        backend.release_batch()

    # Keep the export error separate from the kernel's approximation to hard routing.
    mode = info["mode"]
    sim_errors, ref_errors = [], []
    for i, (y, expected) in enumerate(zip(outputs, mock, strict=True)):
        diff = float(np.max(np.abs(y - expected)))
        if not np.isfinite(diff) or diff > 1e-11:
            raise ValueError(f"output {i} sim_hefra vs MockBackend error {diff}")
        sim_errors.append(diff)
    tensors = case.decode(outputs) if case.decode else outputs
    if case.decode:
        manifest["tensor_output_max_abs"] = {
            name: float(np.max(np.abs(value)))
            for name, value in zip(case.layout["tensors"], tensors, strict=True)
        }
    elif info["kind"] == "moe_parallel":
        from .kernels.moe_parallel import MoEShape, unpack_moe_outputs
        shape = MoEShape(*(case.layout[k] for k in ("n_experts", "hidden_dim", "ffn_dim")))
        manifest["tensor_output_max_abs"] = {
            "moe": float(np.max(np.abs(unpack_moe_outputs(outputs, shape=shape))))
        }
    for i, (y, ref) in enumerate(zip(tensors, case.reference, strict=True)):
        ref = ref.reshape(y.shape)
        error = np.abs(y - ref)
        if mode == "ling_diag" and i == 0:
            matches = np.array_equal(y > 0.5, ref > 0)
        elif info["kind"] == "moe_router":
            tol = {"rank_sum": 1e-5, "ling_pack_c": 3e-7, "ling_pack_p": 3e-7, "ling_diag": 1e-3}
            matches = np.all(error <= tol[mode])
        else:
            matches = np.all(error <= 1e-12 + 1e-12 * np.abs(ref))
        if "unique_rot_keys" in info:
            matches = matches and error.max() < 1e-10
        if not np.isfinite(error).all() or not matches:
            raise ValueError(f"output {i} failed {mode} reference check, max error {error.max()}")
        ref_errors.append(float(error.max()))
    return dict(audit=audit, broken=audit["broken"], sim_hefra_max_abs_diff=max(sim_errors),
                per_output_max_abs=sim_errors, reference_max_abs=max(ref_errors),
                per_output_reference_max_abs=ref_errors, verified=True)


def compile_hetero_to_hefra(kind, model=None, inputs=None, *, output_dir, name=None,
                            crypto_profile=None, catalog=None, extra_depth=HEFRA_EXTRA_DEPTH, input_bound=None,
                            **config) -> ExportBundle:
    """Select a native non-bootstrap profile, export, and replay all packed outputs.

    For tree pass a fitted model, CompiledForest or ObliviousTreeSpec and X_int.
    For other families pass dimensions in a mapping or as keywords. The MoE
    router also accepts a (num_experts, k, mode) tuple. For moe_parallel and
    mla_hybrid, pass the weight dictionary as model and a matrix as inputs.
    input_bound may be fixed from a separate calibration partition.
    With dimensions alone the non-tree examples use reproducible fixtures.
    The returned bundle's manifest["metadata"] includes the plan and both checks.
    """
    plan = partial(plan_hetero, kind, crypto_profile=crypto_profile, catalog=catalog, extra_depth=extra_depth)
    case = _prepare(kind, plan, model, inputs, config)
    info = case.plan
    xs = [np.asarray(x, dtype=np.float64).reshape(info["slots"]) for x in case.inputs]
    observed = max(float(np.max(np.abs(x))) for x in xs)
    bound = max(2.0, observed) if input_bound is None else float(input_bound)
    if not np.isfinite(bound) or bound <= 0 or bound < observed:
        raise ValueError("input_bound must cover every packed input")
    name = name or f"hetero_{kind}_{info['mode']}"
    target = Path(output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".hetero-") as tmp:
        bundle = export_callable(
            case.circuit, slots=info["slots"], n_inputs=len(xs), output_dir=tmp, name=name,
            lazy_rescale=True, lazy_rescale_mode="linear_only", input_bound=bound, allow_bootstrap=False,
            extra_metadata=dict(info, name=name, layout=case.layout, input_source=case.source, input_bound=bound),
        )
        np.savez(bundle.root / "inputs.npz", **{f"x{i}": x for i, x in enumerate(xs)})
        bundle.manifest["metadata"].update(_verify(case, bundle, xs))
        bundle.manifest_path.write_text(json.dumps(bundle.manifest, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
        # Publish the manifest last and leave unrelated files in output_dir alone.
        (target / "weights").mkdir(parents=True, exist_ok=True)
        for src in (*bundle.weights_dir.glob("*.f64"), bundle.module_path,
                    bundle.root / "inputs.npz", bundle.manifest_path):
            src.replace(target / src.relative_to(bundle.root))
    return replace(bundle, root=target, module_path=target / bundle.module_path.name,
                   weights_dir=target / "weights", manifest_path=target / bundle.manifest_path.name)
