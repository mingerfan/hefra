"""Tier-0 parity and export tests for hefra-arranger-bridge (zero LLVM/MLIR build required)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from arranger.backends.base import BackendError
from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.kernels import approx
from arranger.kernels.layout import (
    MuxLayout,
    layout_from_record,
    pack_mux,
    pack_sequence,
    unpack_mux,
    unpack_sequence,
)
from arranger.lower import lower

from hefra_arranger_bridge import (
    HefraBackend,
    evaluate_exported_module,
    export_callable,
    export_ptdsl_program,
    normalize_rotation_step,
)


class TestPhase1LoweringParity(unittest.TestCase):
    def test_t1_primitives_rotation_dedup_and_boot_guard(self):
        slots = 64
        self.assertEqual(normalize_rotation_step(0, slots), 0)
        self.assertEqual(normalize_rotation_step(1, slots), 1)
        self.assertEqual(normalize_rotation_step(63, slots), -1)
        self.assertEqual(normalize_rotation_step(32, slots), -32)
        self.assertEqual(normalize_rotation_step(31, slots), 31)

        rng = np.random.default_rng(101)
        x0 = rng.standard_normal(slots)
        x1 = rng.standard_normal(slots)
        c_vec = rng.standard_normal(slots)

        def fn(b, a, d):
            # Covers add, sub, left-plain sub, neg, mul, square, mul_cp, rot (pos & neg wrap), const dedup
            p = b.const(c_vec)
            p_dup = b.const(c_vec.copy())
            t0 = a * a  # -> fhe.square
            t1 = (a + d) * (p - d)  # left-plain sub + mul
            t2 = (t0 - p_dup) + (-d)
            t3 = t1.rotate(1) + t2.rotate(slots - 3)
            return [t3 * p + 0.25]

        mock = MockBackend(slots)
        mock.bind([x0, x1])
        m_outs = fn(mock, mock.input(0), mock.input(1))
        mock.output(m_outs)
        ref = m_outs[0].value

        with tempfile.TemporaryDirectory() as td:
            bundle = export_callable(fn, slots=slots, n_inputs=2, output_dir=td, name="prim_check")
            sim_outs, traces = evaluate_exported_module(bundle.root, [x0, x1])
            self.assertEqual(len(sim_outs), 1)
            self.assertLessEqual(float(np.max(np.abs(sim_outs[0] - ref))), 1e-12)
            # Duplicate c_vec must be deduplicated into a single const_raw entry
            self.assertEqual(bundle.manifest["total_const_files"], 2)  # c_vec + 0.25
            self.assertEqual(traces["prim_check"]["ops"].get("square"), 1)
            self.assertEqual(traces["prim_check"]["rot_steps"], [-3, 1])

        # Fail-closed bootstrap guard
        hb = HefraBackend(slots, allow_bootstrap=False)
        x = hb.input(0)
        with self.assertRaises(BackendError):
            x.bootstrap()

        hb_boot = HefraBackend(slots, allow_bootstrap=True, bootstrap_target_level=10)
        y = hb_boot.input(0).bootstrap()
        hb_boot.output([y])
        self.assertEqual(hb_boot.ops[-1].op, "bootstrap")
        self.assertEqual(hb_boot.ops[-1].target_level, 10)

    def test_t2_ptdsl_linear_single_and_split_outputs(self):
        rng = np.random.default_rng(202)
        slots, L, I, O, stride = 1024, 16, 64, 96, 32
        W = rng.standard_normal((O, I)) * 0.1
        b_vec = rng.standard_normal(O) * 0.05
        x_raw = rng.standard_normal((L, I))

        program_text = f"""
@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)
def lin_block(x: Cipher[1, {L}, {I}]):
    v0 = pack(x, layout="multi_token", gap={stride})
    v1 = linear(v0, w=W["lin.w"], b=W["lin.b"], algo="bsgs")
    return v1
"""
        weights = {"lin.w": W, "lin.b": b_vec}

        # Reference via arranger MockBackend
        prog = parse(program_text)
        mock = MockBackend(slots)
        in_lay = None
        # Compute packed inputs using layout_from_record after export
        with tempfile.TemporaryDirectory() as td:
            bundle_multi = export_ptdsl_program(
                program_text, weights, output_dir=Path(td) / "multi", name="lin_multi", single_output_split=False
            )
            bundle_split = export_ptdsl_program(
                program_text, weights, output_dir=Path(td) / "split", name="lin_split", single_output_split=True
            )

            self.assertEqual(bundle_multi.manifest["total_outputs"], 3)  # ceil(96/32) = 3 chunks
            self.assertEqual(len(bundle_multi.manifest["functions"]), 1)
            self.assertFalse(bundle_multi.manifest["functions"][0]["hvm1_checks"]["single_output"])

            # Single-output split creates 3 independent single-output @fhe_func entries
            self.assertEqual(len(bundle_split.manifest["functions"]), 3)
            for fn_rec in bundle_split.manifest["functions"]:
                self.assertTrue(fn_rec["hvm1_checks"]["single_output"])
                self.assertTrue(fn_rec["hvm1_checks"]["args_within_64"])
                self.assertTrue(fn_rec["hvm1_checks"]["ops_within_8192"])
                # Dead-code slicing must strictly trim ops compared to full 3-output graph
                self.assertLess(fn_rec["op_count"], bundle_multi.manifest["functions"][0]["op_count"])

            out_lay = layout_from_record(bundle_split.manifest["output_layout"])
            # Pack input with matching MultiTokenLayout
            from arranger.kernels.layout import multi_token_layout

            in_lay = multi_token_layout(slots, L, I, stride=stride)
            packed_in = pack_sequence(x_raw, in_lay)

            mock.bind(packed_in)
            mock_exprs, _ = lower(prog, weights, mock)
            mock_outs = [v.value for v in mock_exprs]

            sim_multi, _ = evaluate_exported_module(bundle_multi.root, packed_in)
            sim_split, _ = evaluate_exported_module(bundle_split.root, packed_in)

            for m_arr, s_m, s_s in zip(mock_outs, sim_multi, sim_split, strict=True):
                self.assertLessEqual(float(np.max(np.abs(s_m - m_arr))), 1e-12)
                self.assertLessEqual(float(np.max(np.abs(s_s - m_arr))), 1e-12)

            y_unpacked = unpack_sequence(sim_split, out_lay)
            y_ref = x_raw @ W.T + b_vec
            self.assertLessEqual(float(np.max(np.abs(y_unpacked - y_ref))), 1e-12)

    def test_t3_ptdsl_res_layernorm_split_parity(self):
        rng = np.random.default_rng(303)
        slots, L, D, stride = 1024, 16, 64, 32
        x0 = rng.standard_normal((L, D)) * 0.7
        x1 = rng.standard_normal((L, D)) * 0.7
        gamma = rng.standard_normal(D) * 0.5 + 1.0
        beta = rng.standard_normal(D) * 0.1

        a_rsqrt = dict(fn="rsqrt", method="remez", deg=15, domain=[0.2, 4.0])
        coeffs = approx.fitted_coefficients(a_rsqrt).tolist()

        program_text = f"""
@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)
def res_ln_block(a: Cipher[1, {L}, {D}], b: Cipher[1, {L}, {D}]):
    v0 = pack(a, layout="multi_token", gap={stride})
    v1 = pack(b, layout="multi_token", gap={stride})
    v2 = add(v0, v1)
    v3 = layernorm(v2, w=W["ln.w"], b=W["ln.b"], eps=1e-5, rsqrt_method="remez", rsqrt_deg=15, rsqrt_domain=(0.2, 4.0))
    return v3
"""
        weights = {"ln.w": gamma, "ln.b": beta}
        approxs = {"v3::rsqrt": dict(a_rsqrt, coefficients=coeffs)}

        from arranger.kernels.layout import multi_token_layout

        in_lay = multi_token_layout(slots, L, D, stride=stride)
        packed_in = pack_sequence(x0, in_lay) + pack_sequence(x1, in_lay)

        prog = parse(program_text)
        mock = MockBackend(slots)
        mock.bind(packed_in)
        mock_exprs, _ = lower(prog, weights, mock, frozen_approximations=approxs)
        mock_outs = [v.value for v in mock_exprs]

        with tempfile.TemporaryDirectory() as td:
            bundle = export_ptdsl_program(
                program_text,
                weights,
                approximations=approxs,
                output_dir=td,
                name="res_ln",
                single_output_split=True,
            )
            self.assertEqual(len(bundle.manifest["functions"]), 2)  # D=64, stride=32 -> 2 chunks
            for fn_rec in bundle.manifest["functions"]:
                self.assertTrue(fn_rec["hvm1_checks"]["single_output"])
                self.assertTrue(fn_rec["hvm1_checks"]["ops_within_8192"])

            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            for m_arr, s_arr in zip(mock_outs, sim_outs, strict=True):
                self.assertLessEqual(float(np.max(np.abs(s_arr - m_arr))), 1e-12)

            out_lay = layout_from_record(bundle.manifest["output_layout"])
            self.assertEqual(out_lay, in_lay)
            y_sim = unpack_sequence(sim_outs, out_lay)
            y_mock = unpack_sequence(mock_outs, out_lay)
            self.assertLessEqual(float(np.max(np.abs(y_sim - y_mock))), 1e-12)

    def test_t4_resnet20_style_mux_conv_poly_single_output(self):
        rng = np.random.default_rng(404)
        slots = 1024
        C, H, W_dim = 4, 8, 8
        x_img = rng.standard_normal((C, H, W_dim)) * 0.5
        k_w = rng.standard_normal((C, C, 3, 3)) * 0.1
        b_v = rng.standard_normal(C) * 0.05

        program_text = f"""
@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=11, boot_out_level=10)
def conv_relu_block(x: Cipher[1, {C}, {H}, {W_dim}]):
    v0 = pack(x, layout="mux", gap=1)
    v1 = conv2d(v0, w=W["c.w"], b=W["c.b"], stride=1, pad=1)
    v2 = act(v1, fn="relu", method="cheb", deg=7, domain=(-3.0, 3.0))
    return v2
"""
        weights = {"c.w": k_w, "c.b": b_v}
        in_lay = MuxLayout(slots, C, H, W_dim, 1)
        packed_in = [pack_mux(x_img, in_lay)]

        prog = parse(program_text)
        mock = MockBackend(slots)
        mock.bind(packed_in)
        mock_exprs, _ = lower(prog, weights, mock)
        mock_out = mock_exprs[0].value

        with tempfile.TemporaryDirectory() as td:
            bundle = export_ptdsl_program(
                program_text,
                weights,
                output_dir=td,
                name="resnet_stage1_block",
                single_output_split=False,
            )
            self.assertEqual(bundle.manifest["total_outputs"], 1)
            fn_rec = bundle.manifest["functions"][0]
            self.assertTrue(fn_rec["hvm1_checks"]["single_output"])
            self.assertTrue(fn_rec["hvm1_checks"]["args_within_64"])
            self.assertTrue(fn_rec["hvm1_checks"]["ops_within_8192"])

            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            self.assertEqual(len(sim_outs), 1)
            self.assertLessEqual(float(np.max(np.abs(sim_outs[0] - mock_out))), 1e-12)

            out_lay = layout_from_record(bundle.manifest["output_layout"])
            self.assertLessEqual(
                float(np.max(np.abs(unpack_mux(sim_outs[0], out_lay) - unpack_mux(mock_out, out_lay)))),
                1e-12,
            )

    def test_t5_const_tamper_detection_and_runner_guard(self):
        slots = 32
        x = np.linspace(-1.0, 1.0, slots)

        def fn(b, a):
            return [a * b.const(np.full(slots, 2.5)) + 1.0]

        with tempfile.TemporaryDirectory() as td:
            bundle = export_callable(fn, slots=slots, n_inputs=1, output_dir=td, name="tamper_test")
            # Tamper with k0.f64 -> sim_hefra must reject digest mismatch
            k0_path = bundle.weights_dir / "k0.f64"
            raw = bytearray(k0_path.read_bytes())
            raw[0] ^= 0xFF
            k0_path.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                evaluate_exported_module(bundle.root, [x])

        if sys.platform != "linux":
            from hefra_arranger_bridge.runner import compile_exported_stage1

            with self.assertRaisesRegex(RuntimeError, "Linux"):
                compile_exported_stage1("/nonexistent", "/nonexistent")


if __name__ == "__main__":
    unittest.main()
