"""Server-side numeric forests on encrypted, model-independent feature bits."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
import json
import math
from operator import add, mul

import numpy as np

from .slots import sum_slots


def _capacity(n):
    return 1 << (int(n) - 1).bit_length()


def _check_bits(bits):
    if type(bits) is not int or not 1 <= bits <= 63:
        raise ValueError("expected 1 to 63 unsigned bits, reserving one input for missingness")


@dataclass(frozen=True)
class FeatureLayout:
    """Public shape only. Pass layout.bind(encrypted_inputs) to a server kernel."""

    n_features: int
    batch: int
    bits: int

    def bind(self, planes):
        return FeatureBitPlanes(self, planes)


class FeatureBitPlanes(list):
    """MSB-first vectors or ciphertext handles, optionally followed by a missing plane."""

    def __init__(self, layout, planes):
        super().__init__(planes)
        if len(self) not in (layout.bits, layout.bits + 1):
            raise ValueError("wrong number of feature planes")
        self.layout = layout


def encode_client_feature_bits(X_int, *, bits=8, missing_mask=None, slots=32768):
    """Pack [sample, feature] as repeating [feature, sample] bit planes.

    Pad each public axis to a power of two. The first batch scores in the
    result correspond to the input rows. Missing values are filled with
    zero, with their mask appended as one more plane. No model input is used.
    """
    _check_bits(bits)
    x = np.asarray(X_int)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "biuf":
        raise ValueError("expected nonempty numeric [sample, feature] data")
    batch, nf = x.shape
    if type(slots) is not int or slots < 2 or slots & (slots - 1) or _capacity(batch) * _capacity(nf) > slots:
        raise ValueError("padded feature matrix must fit one power-of-two slot vector")
    if missing_mask is not None:
        mask = np.asarray(missing_mask)
        if mask.ndim == 1 and batch == 1:
            mask = mask[None, :]
        if mask.shape != x.shape or not np.all((mask == 0) | (mask == 1)):
            raise ValueError("missing_mask must be binary and match X_int")
        x = np.where(mask, 0, x)
    if (not np.isfinite(x).all() or np.any(x < 0) or np.any(x >= 1 << bits)
            or (x.dtype.kind == "f" and np.any(x != np.floor(x)))):
        raise ValueError("nonmissing features must be unsigned integers in the public domain")

    def pack(a):
        padded = np.pad(a, ((0, _capacity(batch) - batch), (0, _capacity(nf) - nf)), mode="edge")
        return np.tile(padded.T.ravel().astype(np.float64), slots // padded.size)

    values = x.astype(np.int64)
    planes = [pack((values >> i) & 1) for i in reversed(range(bits))]
    if missing_mask is not None:
        planes.append(pack(mask))
    return FeatureLayout(nf, batch, bits).bind(planes)


@dataclass(frozen=True)
class CompiledForest:
    """Server-only split dictionary and signed paths, one column per real leaf."""

    n_features: int
    bits: int
    features: np.ndarray
    thresholds: np.ndarray
    path_indices: np.ndarray
    signs: np.ndarray
    missing_correction: np.ndarray
    leaf_weights: np.ndarray
    base: float

    @property
    def unique_splits(self):
        return len(self.thresholds)


def _walk(node, describe, path=()):
    branch = describe(node)
    if not isinstance(branch, tuple):
        yield path, float(branch)
        return
    feature, op, cut, default, left, right = branch
    test = (feature, op, cut, default)
    yield from _walk(left, describe, path + (test + (True,),))
    yield from _walk(right, describe, path + (test + (False,),))


def _dict_paths(spec):
    if "paths" in spec:
        yield from spec["paths"]
    elif "trees" in spec:
        def describe(n):
            if not isinstance(n, dict):
                return n
            if "leaf" in n:
                return n["leaf"]
            return (n["feature"], n.get("op", "<"), n["threshold"], n.get("default_left", True),
                    n["left"], n["right"])

        for tree in spec["trees"]:
            yield from _walk(tree, describe)
    elif {"feature_indices", "thresholds", "leaf_weights"} <= spec.keys():
        # Complete, potentially asymmetric trees with breadth-first internal nodes.
        f = np.asarray(spec["feature_indices"])
        cuts = np.asarray(spec["thresholds"])
        weights = np.asarray(spec["leaf_weights"])
        if (f.ndim != 2 or f.shape != cuts.shape or weights.shape != (len(f), f.shape[1] + 1)
                or _capacity(weights.shape[1]) != weights.shape[1]):
            raise ValueError("expected [tree, 2**depth - 1] nodes and [tree, 2**depth] leaves")
        defaults = np.broadcast_to(spec.get("default_left", True), f.shape)
        nodes = f.shape[1]

        def describe(i):
            if i >= nodes:
                return weights[t, i - nodes]
            return f[t, i], "<", cuts[t, i], defaults[t, i], 2 * i + 1, 2 * i + 2

        for t in range(len(f)):
            yield from _walk(0, describe)
    else:
        raise ValueError("expected trees, paths, or complete tree arrays")


def _xgb_paths(trees):
    def describe(i):
        left = tree["left_children"][i]
        cut = float(np.float32(tree["split_conditions"][i]))
        if left == -1:
            return cut
        if tree["split_type"][i]:
            raise ValueError("categorical XGBoost splits are unsupported")
        return (tree["split_indices"][i], "<", cut, bool(tree["default_left"][i]),
                left, tree["right_children"][i])

    for tree in trees:
        yield from _walk(0, describe)


def _lgb_paths(trees):
    def describe(n):
        if "leaf_value" in n:
            return n["leaf_value"]
        if n["decision_type"] != "<=" or n["missing_type"] not in ("NaN", "None"):
            raise ValueError("expected numeric LightGBM splits without zero_as_missing")
        cut = n["threshold"]
        default = n["default_left"] if n["missing_type"] == "NaN" else 0 <= cut
        return n["split_feature"], "<=", cut, default, n["left_child"], n["right_child"]

    for tree in trees:
        yield from _walk(tree["tree_structure"], describe)


_RF_MISSING = object()


def _rf_paths(model):
    classes = getattr(model, "n_classes_", None)
    if getattr(model, "n_outputs_", 1) != 1 or (classes is not None and classes != 2):
        raise ValueError("expected a scalar regressor or a binary random forest")

    def describe(i):
        left = tree.children_left[i]
        if left == -1:
            v = tree.value[i, 0]
            score = v[0] if classes is None else v[1] / v.sum()
            return score / len(model.estimators_)
        default = bool(tree.missing_go_to_left[i]) if hasattr(tree, "missing_go_to_left") else False
        if tree.threshold[i] == math.inf:
            # sklearn can split *only* on missingness. Swap the branches
            # and use x < 0 (always false) plus the encrypted missing flag.
            return tree.feature[i], _RF_MISSING, 0, not default, tree.children_right[i], left
        return tree.feature[i], "<=", tree.threshold[i], default, left, tree.children_right[i]

    for estimator in model.estimators_:
        tree = estimator.tree_
        yield from _walk(0, describe)


def _records(model):
    if isinstance(model, dict):
        return _dict_paths(model), model.get("base", 0.0), model.get("n_features"), model.get("bits", 8)
    if hasattr(model, "get_booster") or hasattr(model, "save_raw"):
        booster = model.get_booster() if hasattr(model, "get_booster") else model
        data = json.loads(booster.save_raw(raw_format="json"))["learner"]
        gb = data["gradient_booster"]
        params = data["learner_model_param"]
        objective = data["objective"]["name"]
        if (gb["name"] != "gbtree" or objective not in ("binary:logistic", "reg:squarederror")
                or int(params.get("num_target", 1)) != 1 or not np.isnan(getattr(model, "missing", np.nan))):
            raise ValueError("expected a scalar numeric XGBoost gbtree with NaN missing values")
        base = float(str(params["base_score"]).strip("[]"))
        if objective == "binary:logistic":
            if not 0 < base < 1:
                raise ValueError("binary:logistic requires a base probability in (0, 1)")
            base = math.log(base / (1 - base))
        nf = int(params["num_feature"]) if "num_feature" in params else None
        return _xgb_paths(gb["model"]["trees"]), base, nf, 8
    if hasattr(model, "booster_") or hasattr(model, "dump_model"):
        data = getattr(model, "booster_", model).dump_model()
        if not data["objective"].startswith(("binary", "regression")) or data["average_output"]:
            raise ValueError("expected scalar LightGBM without averaging")
        nf = data["max_feature_idx"] + 1 if "max_feature_idx" in data else None
        return _lgb_paths(data["tree_info"]), 0.0, nf, 8
    if hasattr(model, "estimators_") and all(hasattr(e, "tree_") for e in model.estimators_):
        return _rf_paths(model), 0.0, getattr(model, "n_features_in_", None), 8
    raise ValueError("unsupported tree ensemble")


def compile_tree_ensemble(model_or_spec):
    """Compile scalar scores without importing any optional model packages.

    A dict with optional base, bits and n_features may contain nested trees
    (feature, threshold, left, right, optional op and default_left, scalar or
    {"leaf": value} leaves), complete feature_indices/thresholds/leaf_weights
    arrays in heap order, or (path, weight) records under paths. Each path
    literal is (feature, '<' or '<=', cut, default_left, take_left).
    XGBoost and LightGBM return raw margins. Binary RF returns class-1 mass.
    """
    records, base, nf, bits = _records(model_or_spec)
    _check_bits(bits)
    paths = list(records)
    if not paths or not math.isfinite(base):
        raise ValueError("expected a nonempty forest and finite base")
    depth = max(len(path) for path, _ in paths)
    ids = np.zeros((depth, len(paths)), dtype=np.int64)
    signs = np.zeros_like(ids, dtype=np.int8)
    corrections = np.zeros_like(signs)
    weights = np.empty(len(paths))
    splits = {}
    for j, (path, weight) in enumerate(paths):
        weights[j] = weight
        for i, (feature, op, cut, default, yes) in enumerate(path):
            if (not isinstance(feature, (int, np.integer)) or feature < 0 or op not in ("<", "<=", _RF_MISSING)
                    or not math.isfinite(cut) or default not in (True, False) or yes not in (True, False)):
                raise ValueError("invalid numeric split")
            threshold = math.floor(cut) + 1 if op == "<=" else math.ceil(cut)
            if op is not _RF_MISSING and not 1 <= threshold < 1 << bits:
                raise ValueError("integer split must be strictly inside the unsigned feature domain")
            ids[i, j] = splits.setdefault((int(feature), threshold), len(splits))
            signs[i, j] = 1 if yes else -1
            corrections[i, j] = signs[i, j] * (int(default) - int(threshold > 0))
    features, cuts = np.asarray(list(splits), dtype=np.int64).reshape(-1, 2).T
    required = int(features.max(initial=0)) + 1
    if nf is None:
        nf = required
    if not isinstance(nf, (int, np.integer)) or nf < required or not np.isfinite(weights).all():
        raise ValueError("invalid feature count or nonfinite weights")
    return CompiledForest(int(nf), bits, features, cuts, ids, signs, corrections, weights, float(base))


def _layout(backend, planes, required, bits):
    # Bare sequences describe one sample. Binding the client's public layout
    # also accounts for unused feature columns and batches larger than one.
    layout = getattr(planes, "layout", FeatureLayout(required, 1, bits))
    _check_bits(layout.bits)
    if (layout.batch < 1 or layout.n_features < required or layout.bits != bits
            or len(planes) not in (bits, bits + 1)
            or _capacity(layout.n_features) * _capacity(layout.batch) > backend.slots):
        raise ValueError("incompatible feature planes or insufficient slots")
    return _capacity(layout.n_features), _capacity(layout.batch)


def _static_maps(backend, x, sources, coefficients, period, stride):
    """Periodic gathers with shared baby rotations and all public offsets.

    Keep the low stride lanes unchanged. Even an empty diagonal is emitted,
    so model-dependent sparsity does not select the rotation keys.
    """
    if backend.slots % (period * stride):
        raise ValueError("periodic gather exceeds one ciphertext")
    step = min((1 << i for i in range(period.bit_length())),
               key=lambda w: w - 1 + len(sources) * (period // w - 1))
    babies = [x.rotate(i * stride) for i in range(step)]
    target = np.arange(backend.slots) // stride

    def gather(src, coeff):
        delta = (src - target) % period

        def group(g):
            products = (ct * backend.const(np.roll((delta == g + j) * coeff, g * stride))
                        for j, ct in enumerate(babies))
            return reduce(add, products).rotate(g * stride)

        return reduce(add, map(group, range(0, period, step)))

    return [gather(src, coef) for src, coef in zip(sources, coefficients, strict=True)]


def _balanced(values, combine):
    while len(values) > 1:
        pairs = [combine(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]
        values = pairs + (values[-1:] if len(values) % 2 else [])
    return values[0]


def _compare(backend, planes, features, cuts, nf, batch, fused):
    # A pair holds (less, equal) for a contiguous range of bits, MSB first.
    pairs = []
    for i, x in enumerate(planes):
        shift = len(planes) - 1 - i
        t = (cuts >> shift) & 1
        if fused:
            coefficients = [-t, 2 * t - 1] if shift else [-t]
            parts = _static_maps(backend, x, [features] * len(coefficients), coefficients, nf, batch)
            less = parts[0] + backend.const(t)
            equal = parts[1] + backend.const(1 - t) if shift else None
        else:
            selected, = _static_maps(backend, x, [features], [1], nf, batch)
            inv = 1 - selected
            less = inv * backend.const(t)
            equal = inv + backend.const(t) - (less + less) if shift else None
        pairs.append((less, equal))

    def merge(hi, lo):
        return hi[0] + hi[1] * lo[0], None if lo[1] is None else hi[1] * lo[1]

    return _balanced(pairs, merge)[0]


def _aggregate(backend, paths, signs, weights, base, batch):
    # Right branches take the complement. Zero signs pad short paths with 1.
    literals = [p + backend.const(s <= 0) for p, s in zip(paths, signs, strict=True)]
    votes = _balanced(literals, mul) * backend.const(weights)
    return sum_slots(backend, votes, backend.slots // batch, batch) + float(base)


def private_oblivious_forest(backend, bit_planes, *, feature_indices, thresholds, leaf_weights,
                             base=0.0, fused_extract=False):
    """Evaluate [tree, depth] strict '<' tests with root as the high leaf bit.

    Each right branch adds a one bit. Return only the replicated total score.
    Bind the public FeatureLayout for batches or unused feature columns.
    """
    f = np.asarray(feature_indices)
    cuts = np.asarray(thresholds)
    weights = np.asarray(leaf_weights, dtype=np.float64)
    bits = len(bit_planes)
    _check_bits(bits)
    if (f.ndim != 2 or min(f.shape) < 1 or f.shape != cuts.shape or f.dtype.kind not in "iu"
            or np.any(f < 0) or cuts.dtype.kind not in "iu" or np.any(cuts < 1) or np.any(cuts >= 1 << bits)):
        raise ValueError("expected [tree, depth] integer features and in-domain positive splits")
    trees, depth = f.shape
    if (weights.shape != (trees, 1 << depth) or not np.isfinite(weights).all()
            or not math.isfinite(base)):
        raise ValueError("expected finite base and [tree, 2**depth] leaf weights")
    nf, batch = _layout(backend, bit_planes, int(f.max()) + 1, bits)
    tree_cap, period = _capacity(trees), _capacity(depth)
    stride = tree_cap * batch
    if stride * (1 << depth) > backend.slots:
        raise ValueError("oblivious leaves do not fit one ciphertext")

    slot = np.arange(backend.slots)
    leaf, tree = slot // stride, slot // batch % tree_cap
    level = leaf % period % depth
    ix = (tree % trees, level)
    lt = _compare(backend, bit_planes, f[ix], cuts[ix].astype(np.int64), nf, batch, fused_extract)
    signs = [1 - 2 * ((leaf >> (depth - 1 - i)) & 1) for i in range(depth)]
    paths = _static_maps(backend, lt, range(depth), signs, period, stride)
    valid = (tree < trees) & (leaf < 1 << depth)
    w = np.zeros(backend.slots)
    w[valid] = weights[tree[valid], leaf[valid]]
    return _aggregate(backend, paths, signs, w, base, batch)


def private_gbdt_forest(backend, bit_planes, *, compiled_forest, missing_plane=None, fused_extract=False):
    """Evaluate unique splits once, then distribute them to the signed paths.

    Use planes.layout.bind(ciphertexts) for batched inputs. A bare sequence
    represents one sample of model.n_features. Pass the encrypted missing
    plane separately or last. Missing feature values must be zero-filled.
    """
    model = compiled_forest
    if not isinstance(model, CompiledForest):
        raise ValueError("compile the server model with compile_tree_ensemble first")
    nf, batch = _layout(backend, bit_planes, model.n_features, model.bits)
    if len(bit_planes) == model.bits + 1:
        if missing_plane is not None:
            raise ValueError("pass the missing plane only once")
        missing_plane = bit_planes[-1]
    if not model.unique_splits:
        return bit_planes[0] * 0.0 + float(model.base + model.leaf_weights.sum())
    capacity = backend.slots // batch
    period = _capacity(model.unique_splits)
    if max(period, len(model.leaf_weights)) > capacity:
        raise ValueError("split dictionary and leaf paths must each fit one ciphertext")
    idx = np.arange(backend.slots) // batch % period % model.unique_splits
    lt = _compare(backend, bit_planes[:model.bits], model.features[idx], model.thresholds[idx],
                  nf, batch, fused_extract)

    def expand(a):
        # One row per level and one column per [leaf, sample] position.
        return np.repeat(np.pad(a, ((0, 0), (0, capacity - a.shape[1]))), batch, axis=1)

    src, signs = expand(model.path_indices), expand(model.signs)
    paths = _static_maps(backend, lt, src, signs, period, batch)
    if missing_plane is not None:
        # Correct the zero-filled comparison after fan-out, since two nodes
        # can share a split but disagree on the missing direction.
        fixes = _static_maps(backend, missing_plane, model.features[src],
                             expand(model.missing_correction), nf, batch)
        paths = [p + fix for p, fix in zip(paths, fixes, strict=True)]
    weights = np.repeat(np.pad(model.leaf_weights, (0, capacity - len(model.leaf_weights))), batch)
    return _aggregate(backend, paths, signs, weights, model.base, batch)
