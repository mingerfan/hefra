"""Generate and check the five deterministic, unsplit P2A BERT Layer 0 bundles."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.kernels.approx import fitted_coefficients
from arranger.kernels.layout import layout_from_record, pack_sequence
from arranger.kernels.poly import EXACT, cheb_fit
from arranger.lower import lower, pack_inputs
from hefra_arranger_bridge import evaluate_exported_module, export_ptdsl_program
from hefra_arranger_bridge.runner import _unpack_tensor


SLOTS, TOKENS, FEATURES = 32768, 128, 768
HEADER = f'@fhe.program(slots={SLOTS}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)'
CIPHER = f"Cipher[1, {TOKENS}, {FEATURES}]"
LINEAR = "bert_base_l0_linear768_multiout"
RES_LN = "bert_base_l0_res_ln2_multiout"
DENSE_LINEAR = "bert_base_l0_linear768_dense3"
DENSE_RES_LN = "bert_base_l0_res_ln2_dense3"
FFN = "bert_base_l0_ffn1024_deg15_dense3"
# Inputs, outputs, source operations, constants, distinct rotations, depth.
COUNTS = {
    LINEAR: (6, 6, 9348, 4614, 22, 1),
    RES_LN: (12, 6, 122, 32, 7, 8),
    DENSE_LINEAR: (3, 3, 4698, 2307, 30, 1),
    DENSE_RES_LN: (6, 3, 102, 26, 8, 8),
    FFN: (3, 3, 12670, 6169, 30, 8),
}


# Whole-function counts include every block's affine constants and all fitted terms.
SPEC_CONSTANTS = {LINEAR: 4614, RES_LN: 22, DENSE_LINEAR: 2307, DENSE_RES_LN: 21, FFN: 6163}


def _linear(gap):
    rng = np.random.default_rng(2701)
    weight = rng.normal(0, 0.02, (FEATURES, FEATURES))
    bias = rng.normal(0, 0.01, FEATURES)
    x = rng.uniform(-0.5, 0.5, (TOKENS, FEATURES))
    body = f"""def linear768(x: {CIPHER}):
    v0 = pack(x, layout="multi_feature", gap={gap})
    v1 = linear(v0, w=W["q.w"], b=W["q.b"])
    return v1
"""
    y = x @ weight.T + bias
    return body, {"q.w": weight, "q.b": bias}, [x], 1.0, y, y, None, {"seed": 2701}


def _res_ln(gap):
    rng = np.random.default_rng(2702)
    gamma = 1 + 0.1 * rng.standard_normal(FEATURES)
    beta = 0.05 * rng.standard_normal(FEATURES)
    a, b = (rng.uniform(-1.2, 1.2, (TOKENS, FEATURES)) for _ in range(2))
    summed = a + b
    centered = summed - summed.mean(axis=1, keepdims=True)
    variance = (centered ** 2).mean(axis=1, keepdims=True)
    if not np.all((variance >= 0.7) & (variance <= 1.3)):
        raise ValueError("LayerNorm variance outside P1B range")
    exact = centered / np.sqrt(variance + 1e-12) * gamma + beta
    fit = {"fn": "rsqrt", "method": "remez", "deg": 15, "domain": [0.2, 4.0]}
    coeffs = fitted_coefficients(fit)
    frozen = {"v3::rsqrt": dict(fit, coefficients=coeffs.tolist())}
    unit = (2 * (variance + 1e-12) - 4.2) / 3.8
    approx = centered * np.polynomial.chebyshev.chebval(unit, coeffs) * gamma + beta
    body = f"""def res_ln2(a: {CIPHER}, b: {CIPHER}):
    v0 = pack(a, layout="multi_feature", gap={gap})
    v1 = pack(b, layout="multi_feature", gap={gap})
    v2 = add(v0, v1)
    v3 = layernorm(v2, w=W["ln.w"], b=W["ln.b"], eps=1e-12, rsqrt_method="remez", rsqrt_deg=15, rsqrt_domain=(0.2, 4.0))
    return v3
"""
    stats = {"seed": 2702, "variance_min": float(variance.min()), "variance_max": float(variance.max())}
    return body, {"ln.w": gamma, "ln.b": beta}, [a, b], 2.0, exact, approx, frozen, stats


def _ffn():
    rng = np.random.default_rng(2703)
    x = rng.uniform(-0.8, 0.8, (TOKENS, FEATURES))
    w1 = rng.normal(0, 0.02, (1024, FEATURES))
    b1 = rng.normal(0, 0.01, 1024)
    w2 = rng.normal(0, 0.02, (FEATURES, 1024))
    b2 = rng.normal(0, 0.01, FEATURES)
    z = x @ w1.T + b1
    if not np.all((-12 < z) & (z < 12)):
        raise ValueError("FFN activation outside the GELU approximation domain")
    exact = EXACT["gelu"](z) @ w2.T + b2
    coeffs = cheb_fit("gelu", 15, -12.0, 12.0)
    approx = np.polynomial.chebyshev.chebval(z / 12.0, coeffs) @ w2.T + b2
    body = f"""def ffn1024(x: {CIPHER}):
    v0 = pack(x, layout="multi_feature", gap=256)
    v1 = linear(v0, w=W["w1"], b=W["b1"])
    v2 = act(v1, fn="gelu", method="cheb", deg=15, domain=(-12.0, 12.0))
    v3 = linear(v2, w=W["w2"], b=W["b2"])
    return v3
"""
    stats = {"seed": 2703, "activation_min": float(z.min()), "activation_max": float(z.max())}
    weights = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
    return body, weights, [x], 1.0, exact, approx, None, stats


def _max_error(actual, expected):
    err = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if not err <= 1e-12:
        raise ValueError(f"Tier 0 maximum error {err} exceeds 1e-12")
    return err


def export_fixture(root, name):
    gap = 128 if name in (LINEAR, RES_LN) else 256
    if name == FFN:
        case = _ffn()
    elif name in (LINEAR, DENSE_LINEAR):
        case = _linear(gap)
    else:
        case = _res_ln(gap)
    body, weights, arrays, bound, exact, approx, frozen, stats = case
    text = f"{HEADER}\n{body}"
    program = parse(text)
    inputs = [packed[0] for packed in pack_inputs(program, [x[None] for x in arrays])]
    bundle = export_ptdsl_program(
        text, weights, output_dir=Path(root) / name, name=name, approximations=frozen,
        single_output_split=False, input_bound=bound,
    )
    record, = bundle.manifest["functions"]
    counts = (len(record["input_indices"]), len(record["output_indices"]), record["op_count"],
              record["const_count"], record["rot_key_count"], record["max_depth"])
    if counts != COUNTS[name] or len(inputs) != counts[0] or bundle.manifest["single_output_split"]:
        raise ValueError(f"{name}: counts {counts}, expected {COUNTS[name]} in one function")
    # The recording backend owns cyclic references to the full weight vectors.
    gc.collect()
    mock = MockBackend(SLOTS)
    mock.bind(inputs)
    expressions, _ = lower(program, weights, mock, frozen_approximations=frozen)
    mock_outputs = [expr.value for expr in expressions]
    sim, _ = evaluate_exported_module(bundle.root, inputs)
    layout = layout_from_record(bundle.manifest["output_layout"])
    blocks = range(len(layout.blocks))
    metadata = {
        "slot_indices": np.stack([layout.slot_indices(i) for i in blocks]),
        "token_starts": np.array([i // layout.feature_chunks * layout.tokens_per_ct for i in blocks]),
        "feature_starts": np.array([i % layout.feature_chunks * layout.stride for i in blocks]),
        "tensor_shape": np.array(exact.shape),
    }
    # Preserve P1B's exact reference arrays while checking an independent NumPy polynomial.
    mock_tensor = _unpack_tensor(mock_outputs, metadata)
    y_approx = mock_tensor if frozen is not None else approx
    stats.update(
        inputs=counts[0], outputs=counts[1], source_ops=counts[2], constants=counts[3],
        rotations=counts[4], depth=counts[5], gap=gap, spec_constants=SPEC_CONSTANTS[name],
        slot_max_abs_diff_vs_mock=_max_error(sim, mock_outputs),
        slot_max_abs_diff_vs_numpy=_max_error(sim, pack_sequence(approx, layout)),
        mock_tensor_max_abs_diff_vs_numpy=_max_error(mock_tensor, approx),
        tensor_max_abs_diff_vs_approx=_max_error(_unpack_tensor(sim, metadata), y_approx),
        approx_rel_l2_vs_exact=float(np.linalg.norm(y_approx - exact) / np.linalg.norm(exact)),
    )
    np.savez(bundle.root / "inputs.npz", **{f"x{i}": vec for i, vec in enumerate(inputs)})
    np.savez(bundle.root / "reference_tensor.npz", **metadata, y_exact=exact, y_approx=y_approx)
    return stats


def export_fixtures(root):
    return {name: export_fixture(root, name) for name in COUNTS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export_fixtures(args.output_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
