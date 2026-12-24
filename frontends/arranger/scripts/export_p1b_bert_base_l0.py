"""Export and validate the two deterministic P1B BERT-base Layer 0 fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.kernels.approx import fitted_coefficients
from arranger.kernels.layout import layout_from_record
from arranger.lower import lower, pack_inputs
from hefra_arranger_bridge import evaluate_exported_module, export_ptdsl_program
from hefra_arranger_bridge.runner import _unpack_tensor


SLOTS = 32768
TOKENS = 128
FEATURES = 768
HEADER = f'@fhe.program(slots={SLOTS}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)'
CIPHER = f"Cipher[1, {TOKENS}, {FEATURES}]"
LINEAR = "bert_base_l0_linear768_128bit"
RES_LN = "bert_base_l0_res_ln2_128bit"
COUNTS = {LINEAR: (1633, 769, 22, 1), RES_LN: (102, 22, 7, 8)}


def _export(root, name, body, weights, arrays, exact, bound, approximations=None):
    text = f"{HEADER}\n{body}"
    program = parse(text)
    inputs = [packed[0] for packed in pack_inputs(program, [a[None] for a in arrays])]
    bundle = export_ptdsl_program(
        text, weights, output_dir=root / name, name=name, approximations=approximations,
        single_output_split=True, input_bound=bound,
    )
    manifest = bundle.manifest
    if len(manifest["functions"]) != 6 or manifest["total_inputs"] != len(inputs):
        raise ValueError(f"{name}: unexpected input or output count")
    for record in manifest["functions"]:
        counts = tuple(record[key] for key in ("op_count", "const_count", "rot_key_count", "max_depth"))
        if counts != COUNTS[name] or not all(record["hvm1_checks"].values()):
            raise ValueError(f'{record["name"]}: counts {counts}, expected {COUNTS[name]} and HVM1 3/3')

    layout = layout_from_record(manifest["output_layout"])
    blocks = range(len(layout.blocks))
    metadata = {
        "slot_indices": np.stack([layout.slot_indices(block) for block in blocks]),
        "token_starts": np.array([block // layout.feature_chunks * layout.tokens_per_ct for block in blocks]),
        "feature_starts": np.array([block % layout.feature_chunks * layout.stride for block in blocks]),
        "tensor_shape": np.array(exact.shape),
    }
    mock = MockBackend(SLOTS)
    mock.bind(inputs)
    mock_outputs, _ = lower(program, weights, mock, frozen_approximations=approximations)
    sim_outputs, _ = evaluate_exported_module(bundle.root, inputs)
    max_slot_diff = max(float(np.abs(expr.value - sim).max())
                        for expr, sim in zip(mock_outputs, sim_outputs, strict=True))
    if max_slot_diff > 1e-12:
        raise ValueError(f"{name}: simulated hefra vs Mock slot error {max_slot_diff:.6g}")
    approx = exact if approximations is None else _unpack_tensor([expr.value for expr in mock_outputs], metadata)
    max_tensor_diff = float(np.abs(_unpack_tensor(sim_outputs, metadata) - approx).max())
    if max_tensor_diff > 1e-12:
        raise ValueError(f"{name}: unpacked tensor error {max_tensor_diff:.6g}")

    np.savez(bundle.root / "inputs.npz", **{f"x{i}": vec for i, vec in enumerate(inputs)})
    np.savez(bundle.root / "reference_tensor.npz", **metadata, y_exact=exact, y_approx=approx)
    return {
        "functions": len(manifest["functions"]),
        "inputs": len(inputs),
        "slot_max_abs_diff_vs_mock": max_slot_diff,
        "tensor_max_abs_diff_vs_approx": max_tensor_diff,
        "approx_rel_l2_vs_exact": float(np.linalg.norm(approx - exact) / np.linalg.norm(exact)),
    }


def export_fixtures(root):
    rng = np.random.default_rng(2701)
    weight = rng.normal(0, 0.02, (FEATURES, FEATURES))
    bias = rng.normal(0, 0.01, FEATURES)
    x = rng.uniform(-0.5, 0.5, (TOKENS, FEATURES))
    linear = _export(root, LINEAR, f"""def linear768(x: {CIPHER}):
    v0 = pack(x, layout="multi_feature", gap=128)
    v1 = linear(v0, w=W["q.w"], b=W["q.b"])
    return v1
""", {"q.w": weight, "q.b": bias}, [x], x @ weight.T + bias, 1.0)

    rng = np.random.default_rng(2702)
    gamma = 1 + 0.1 * rng.standard_normal(FEATURES)
    beta = 0.05 * rng.standard_normal(FEATURES)
    a, b = (rng.uniform(-1.2, 1.2, (TOKENS, FEATURES)) for _ in range(2))
    summed = a + b
    centered = summed - summed.mean(axis=1, keepdims=True)
    variance = (centered ** 2).mean(axis=1, keepdims=True)
    if not np.all((variance >= 0.7) & (variance <= 1.3)):
        raise ValueError(f"Unexpected LayerNorm variance range: {variance.min()}, {variance.max()}")
    exact = centered / np.sqrt(variance + 1e-12) * gamma + beta
    fit = {"fn": "rsqrt", "method": "remez", "deg": 15, "domain": [0.2, 4.0]}
    approximations = {"v3::rsqrt": dict(fit, coefficients=fitted_coefficients(fit).tolist())}
    res_ln = _export(root, RES_LN, f"""def res_ln2(a: {CIPHER}, b: {CIPHER}):
    v0 = pack(a, layout="multi_feature", gap=128)
    v1 = pack(b, layout="multi_feature", gap=128)
    v2 = add(v0, v1)
    v3 = layernorm(v2, w=W["ln.w"], b=W["ln.b"], eps=1e-12, rsqrt_method="remez", rsqrt_deg=15, rsqrt_domain=(0.2, 4.0))
    return v3
""", {"ln.w": gamma, "ln.b": beta}, [a, b], exact, 2.0, approximations)
    res_ln.update(variance_min=float(variance.min()), variance_max=float(variance.max()))
    return {LINEAR: linear, RES_LN: res_ln}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "examples")
    args = parser.parse_args(argv)
    print(json.dumps(export_fixtures(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
