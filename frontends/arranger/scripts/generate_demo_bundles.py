#!/usr/bin/env python3
"""Deterministically generate the 4 Tier-1 demo bundles (small + 128-bit-ternary) for hefra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.kernels.layout import (
    MuxLayout,
    layout_from_record,
    multi_token_layout,
    pack_mux,
    pack_sequence,
    unpack_sequence,
)
from arranger.lower import lower
from hefra_arranger_bridge import evaluate_exported_module, export_ptdsl_program


def _export_resnet(out_dir: Path, name: str, slots: int) -> dict:
    rng = np.random.default_rng(404)
    C, H, W_dim = 4, 8, 8
    x_img = rng.uniform(-0.5, 0.5, size=(C, H, W_dim)).astype(np.float64)
    k_w = rng.uniform(-0.15, 0.15, size=(C, C, 3, 3)).astype(np.float64)
    b_v = rng.uniform(-0.05, 0.05, size=(C,)).astype(np.float64)
    prog_txt = f"""
@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)
def {name}(x: Cipher[1, {C}, {H}, {W_dim}]):
    v0 = pack(x, layout="mux", gap=1)
    v1 = conv2d(v0, w=W["c.w"], b=W["c.b"], stride=1, pad=1)
    v2 = act(v1, fn="relu", method="cheb", deg=7, domain=(-3.0, 3.0))
    return v2
"""
    weights = {"c.w": k_w, "c.b": b_v}
    in_lay = MuxLayout(slots, C, H, W_dim, 1)
    packed = [pack_mux(x_img, in_lay)]
    mock = MockBackend(slots)
    mock.bind(packed)
    m_out = lower(parse(prog_txt), weights, mock)[0][0].value
    bundle = export_ptdsl_program(prog_txt, weights, output_dir=out_dir, name=name, single_output_split=False)
    sim, _ = evaluate_exported_module(bundle.root, packed)
    err = float(np.max(np.abs(sim[0] - m_out)))
    assert err <= 1e-12, f"{name} mismatch: {err}"
    fn = bundle.manifest["functions"][0]
    return {"slots": slots, "N": 2 * slots, "ops": fn["op_count"], "max_depth": fn["max_depth"], "err_vs_mock": err}


def _export_transformer_linear(out_dir: Path, name: str, slots: int) -> dict:
    rng = np.random.default_rng(2026)
    L, I, O, stride = 16, 64, 96, 32
    x_tok = rng.uniform(-0.4, 0.4, size=(L, I)).astype(np.float64)
    W = rng.uniform(-0.1, 0.1, size=(O, I)).astype(np.float64)
    bias = rng.uniform(-0.05, 0.05, size=(O,)).astype(np.float64)
    prog_txt = f"""
@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)
def {name}(x: Cipher[1, {L}, {I}]):
    v0 = pack(x, layout="multi_token", gap={stride})
    v1 = linear(v0, w=W["lin.w"], b=W["lin.b"])
    return v1
"""
    weights = {"lin.w": W, "lin.b": bias}
    in_lay = multi_token_layout(slots, L, I, stride=stride)
    packed = pack_sequence(x_tok, in_lay)
    mock = MockBackend(slots)
    mock.bind(packed)
    m_outs = [v.value for v in lower(parse(prog_txt), weights, mock)[0]]
    bundle = export_ptdsl_program(prog_txt, weights, output_dir=out_dir, name=name, single_output_split=True)
    sim, _ = evaluate_exported_module(bundle.root, packed)
    err = max(float(np.max(np.abs(s - m))) for s, m in zip(sim, m_outs, strict=True))
    out_lay = layout_from_record(bundle.manifest["output_layout"])
    err_np = float(np.max(np.abs(unpack_sequence(sim, out_lay) - (x_tok @ W.T + bias))))
    assert err <= 1e-12 and err_np <= 1e-12, f"{name} mismatch: {err}, {err_np}"
    fn = bundle.manifest["functions"][0]
    return {
        "slots": slots,
        "N": 2 * slots,
        "split_fns": len(bundle.manifest["functions"]),
        "ops_each": fn["op_count"],
        "max_depth": fn["max_depth"],
        "err_vs_mock": err,
        "err_vs_numpy": err_np,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the 4 Tier-1 demo bundles under frontends/arranger/examples")
    parser.add_argument("--out-root", type=Path, default=ROOT / "examples")
    args = parser.parse_args(argv)
    summary = {
        "resnet_stage1_demo": _export_resnet(args.out_root / "resnet_stage1_demo", "resnet_stage1_conv_relu", 2048),
        "transformer_linear_split_demo": _export_transformer_linear(
            args.out_root / "transformer_linear_split_demo", "transformer_linear_split", 1024
        ),
        "transformer_linear_128bit_demo": _export_transformer_linear(
            args.out_root / "transformer_linear_128bit_demo", "transformer_linear_128bit", 8192
        ),
        "resnet_stage1_128bit_demo": _export_resnet(
            args.out_root / "resnet_stage1_128bit_demo", "resnet_stage1_128bit", 16384
        ),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
