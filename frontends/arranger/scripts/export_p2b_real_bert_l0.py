"""Export real BERT-base SST-2 Layer 0 bundles using only two authorized train slices."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.kernels.approx import fitted_coefficients
from arranger.kernels.layout import layout_from_record, pack_sequence
from arranger.kernels.poly import cheb_fit
from arranger.lower import lower, pack_inputs
from hefra_arranger_bridge import evaluate_exported_module, export_ptdsl_program
from hefra_arranger_bridge.runner import _unpack_tensor

CACHE = Path.home() / ".cache/pt_agent_models/bert-base-sst2"
SLOTS, TOKENS, FEATURES = 32768, 128, 768
HEADER = f'@fhe.program(slots={SLOTS}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)'
CIPHER = f"Cipher[1, {TOKENS}, {FEATURES}]"
Q_EAGER = "real_l0_q_dense3_eager"
Q_LAZY = "real_l0_q_dense3_lazy"
TOKEN = "real_l0_q_to_token_lazy"
RES_LN = "real_l0_res_ln2_dense3_lazy"
FFN_EAGER = "real_l0_ffn1024_cal_d63_eager"
FFN_LAZY = "real_l0_ffn1024_cal_d63_lazy"
DEPTHS = {Q_EAGER: 1, Q_LAZY: 1, TOKEN: 3, RES_LN: 8, FFN_EAGER: 10, FFN_LAZY: 10}


def _read_cache():
    audit = json.loads((CACHE / "split_manifest.json").read_text())
    required = {
        "model_id": "textattack/bert-base-uncased-SST-2", "dataset": "nyu-mll/glue:sst2",
        "calibration_split": "train[0:256]", "heldout_split": "train[256:512]",
        "confirm_sample_reads": 0, "report_sample_reads": 0,
    }
    for key, expected in required.items():
        if type(audit.get(key)) is not type(expected) or audit[key] != expected:
            raise ValueError(f"Unauthorized model or sample manifest field {key}")
    with np.load(CACHE / "pt_agent/bert_base_layer0_weights.npz", allow_pickle=False) as archive:
        w = {k[3:]: archive[k].astype(np.float64) for k in archive.files if k.startswith("l0_")}
    samples = []
    for split in ("calibration", "heldout"):
        with np.load(CACHE / "samples" / f"{split}.npz", allow_pickle=False) as archive:
            x, mask = archive["inputs_embeds"], archive["attention_mask"]
        if x.shape != (256, TOKENS, FEATURES) or mask.shape != (256, TOKENS):
            raise ValueError(f"Unexpected {split} shape")
        samples.append((x, mask))
    return required, w, samples


def _center(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered, np.mean(centered ** 2, axis=-1, keepdims=True) + 1e-12


def _attention(x, mask, w):
    def project(key):
        z = x @ w["w" + key].T + w["b" + key]
        return z.reshape(len(x), TOKENS, 12, 64).transpose(0, 2, 1, 3)

    scores = project("q") @ project("k").swapaxes(-1, -2) / 8
    scores = np.where(mask[:, None, None, :], scores, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    ctx = (probs / probs.sum(axis=-1, keepdims=True)) @ project("v")
    out = ctx.transpose(0, 2, 1, 3).reshape(x.shape) @ w["wo"].T + w["bo"]
    centered, var = _center(x + out)
    return centered / np.sqrt(var) * w["ln1_w"] + w["ln1_b"]


def _ffn_sum(z, w):
    return (z * ndtr(z)) @ w["w2"].T


def calibrate():
    audit, w, ((cal_x, cal_mask), (held_x, held_mask)) = _read_cache()
    lo, hi, vmin, vmax = math.inf, -math.inf, math.inf, -math.inf
    for i in range(0, len(cal_x), 8):
        h = _attention(cal_x[i:i+8].astype(np.float64), cal_mask[i:i+8], w)
        z = h @ w["w1"].T + w["b1"]
        shard = z[..., :1024]
        lo, hi = min(lo, float(shard.min())), max(hi, float(shard.max()))
        _, var = _center(h + _ffn_sum(z, w) + w["b2"])
        vmin, vmax = min(vmin, float(var.min())), max(vmax, float(var.max()))
    pad = 0.15 * (hi - lo)
    domain = (lo - pad, hi + pad)
    # R27a relative Remez fit. Freeze both domains before evaluating any held-out input.
    norm_domain = (0.90 * vmin, 1.15 * vmax)
    lengths = held_mask.sum(axis=1).astype(int)
    length = np.sort(lengths)[math.ceil(0.1 * len(lengths)) - 1]
    pos = int(np.flatnonzero(lengths == length)[0])
    violations = 0
    for i in range(0, len(held_x), 8):
        h = _attention(held_x[i:i+8].astype(np.float64), held_mask[i:i+8], w)
        z = h @ w["w1"][:1024].T + w["b1"][:1024]
        violations += int(np.count_nonzero(~((domain[0] <= z) & (z <= domain[1]))))
        if i <= pos < i + len(h):
            residual = h[pos - i].copy()
    if violations:
        raise ValueError(f"{violations} held-out activations outside frozen GELU domain")
    audit.update(p10_heldout_index=pos, p10_tokens=int(length), gelu_range=[lo, hi],
                 gelu_domain=domain, ln2_variance_range=[vmin, vmax], rsqrt_domain=norm_domain,
                 heldout_samples=len(held_x), heldout_activations=len(held_x) * TOKENS * 1024,
                 gelu_out_of_domain=violations)
    return audit, w, held_x[pos].astype(np.float64), residual


def _polynomial(x, domain, coeffs):
    lo, hi = domain
    return np.polynomial.chebyshev.chebval((2 * x - lo - hi) / (hi - lo), coeffs)


def _case(name, audit, w, x, h):
    if name in (Q_EAGER, Q_LAZY, TOKEN):
        body = f"""def q_projection(x: {CIPHER}):
    h = pack(x, layout="multi_feature", gap=256)
    q = linear(h, w=W["wq"], b=W["bq"], algo="bsgs")
"""
        if name == TOKEN:
            body += '    y = relayout(q, layout="multi_token", gap=256)\n    return y\n'
        else:
            body += "    return q\n"
        y = x @ w["wq"].T + w["bq"]
        return body, w, [x], y, y, None
    if name == RES_LN:
        domain = audit["rsqrt_domain"]
        body = f"""def residual_ln2(res: {CIPHER}, ffn_sum: {CIPHER}):
    h = pack(res, layout="multi_feature", gap=256)
    d = pack(ffn_sum, layout="multi_feature", gap=256)
    p = bias(d, b=W["b2"], axis=2)
    r = add(p, h)
    y = layernorm(r, w=W["ln2_w"], b=W["ln2_b"], eps=1e-12, rsqrt_method="remez", rsqrt_domain={domain}, rsqrt_deg=15, rsqrt_fit="relative")
    return y
"""
        out = _ffn_sum(h @ w["w1"].T + w["b1"], w)
        centered, var = _center(h + (out + w["b2"]))
        fit = dict(fn="rsqrt", method="remez", deg=15, domain=domain, fit="relative")
        coeffs = fitted_coefficients(fit)
        exact = centered / np.sqrt(var) * w["ln2_w"] + w["ln2_b"]
        approx = centered * _polynomial(var, domain, coeffs) * w["ln2_w"] + w["ln2_b"]
        return body, w, [h, out], exact, approx, {"y::rsqrt": dict(fit, coefficients=coeffs.tolist())}

    domain = audit["gelu_domain"]
    body = f"""def ffn_shard0(x: {CIPHER}):
    h = pack(x, layout="multi_feature", gap=256)
    i = linear(h, w=W["w1"], b=W["b1"], algo="bsgs")
    g = act(i, fn="gelu", method="cheb", deg=63, domain={domain})
    y = linear(g, w=W["w2"], algo="bsgs")
    return y
"""
    shard = {"w1": w["w1"][:1024], "b1": w["b1"][:1024], "w2": w["w2"][:, :1024]}
    z = h @ shard["w1"].T + shard["b1"]
    coeffs = cheb_fit("gelu", 63, *domain)
    approx = _polynomial(z, domain, coeffs) @ shard["w2"].T
    frozen = {"g": dict(fn="gelu", method="cheb", deg=63, domain=domain, coefficients=coeffs.tolist())}
    return body, shard, [h], _ffn_sum(z, shard), approx, frozen


def _error(actual, reference):
    maximum = float(np.max(np.abs(np.asarray(actual) - np.asarray(reference))))
    if not maximum <= 1e-12:
        raise ValueError(f"Tier 0 max error {maximum} exceeds 1e-12")
    return maximum


def export_fixture(root, name, data):
    body, weights, arrays, exact, approx, frozen = _case(name, *data)
    text = f"{HEADER}\n{body}"
    program = parse(text)
    inputs = [packed[0] for packed in pack_inputs(program, [x[None] for x in arrays])]
    bundle = export_ptdsl_program(
        text, weights, output_dir=Path(root) / name, name=name, approximations=frozen,
        single_output_split=False, lazy_rescale=name.endswith("_lazy"),
        input_bound=float(math.ceil(max(np.max(np.abs(x)) for x in arrays))),
    )
    manifest = bundle.manifest
    fn, = manifest["functions"]
    if (fn["max_depth"] != DEPTHS[name] or len(fn["output_indices"]) != 3
            or len(fn["input_indices"]) != len(inputs) or len(inputs) != 3 * len(arrays)):
        raise ValueError(f"Unexpected function geometry for {name}: {fn}")
    gc.collect()
    mock = MockBackend(SLOTS)
    mock.bind(inputs)
    expressions, _ = lower(program, weights, mock, frozen_approximations=frozen)
    sim, _ = evaluate_exported_module(bundle.root, inputs)
    layout = layout_from_record(manifest["output_layout"])
    blocks = range(len(layout.blocks))
    metadata = {
        "slot_indices": np.stack([layout.slot_indices(i) for i in blocks]),
        "token_starts": np.array([i // layout.feature_chunks * layout.tokens_per_ct for i in blocks]),
        "feature_starts": np.array([i % layout.feature_chunks * layout.stride for i in blocks]),
        "tensor_shape": np.array(exact.shape),
    }
    reconstructed = _unpack_tensor(sim, metadata)
    l2 = float(np.linalg.norm(reconstructed - exact) / np.linalg.norm(exact))
    if not l2 <= 1e-3:
        raise ValueError(f"{name} relative L2 {l2} exceeds 1e-3")
    stats = dict(
        inputs=len(inputs), outputs=len(sim), depth=fn["max_depth"], counts=manifest["stats"]["counts"],
        constants=fn["const_count"], rotation_keys=fn["rot_key_count"], lazy_rescale=fn["lazy_rescale"],
        slot_max_abs_diff_vs_mock=_error(sim, [e.value for e in expressions]),
        slot_max_abs_diff_vs_numpy=_error(sim, pack_sequence(approx, layout)),
        tensor_max_abs_diff_vs_numpy=_error(reconstructed, approx), approx_rel_l2_vs_exact=l2,
    )
    np.savez(bundle.root / "inputs.npz", **{f"x{i}": vec for i, vec in enumerate(inputs)})
    np.savez(bundle.root / "reference_tensor.npz", **metadata, y_exact=exact, y_approx=approx)
    return stats, sim


def export_fixtures(root):
    data = calibrate()
    fixtures, outputs = {}, {}
    for name in DEPTHS:
        fixtures[name], outputs[name] = export_fixture(root, name, data)
        gc.collect()
    for lazy, eager, roots, leaves in ((Q_LAZY, Q_EAGER, 3, 2304), (FFN_LAZY, FFN_EAGER, 7, 6144)):
        stats = fixtures[lazy]
        stats["slot_max_abs_diff_vs_eager"] = _error(outputs[lazy], outputs[eager])
        expected_lazy = dict(
            enabled=True,
            mode="all",
            rescale_roots=roots,
            deferred_mul_plain_count=leaves,
            skipped_poly_trees=0,
        )
        if stats["lazy_rescale"] != expected_lazy:
            raise ValueError(f"Unexpected lazy reduction for {lazy}: {stats}")
    return {"calibration": data[0], "fixtures": fixtures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export_fixtures(args.output_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
