"""End-to-end tests for P0-1..P1-B: Qwen2.5 Softmax, Qwen3 grouped RMSNorm, Nemotron GQA & Mamba-2."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from arranger import analyzer, transformer_tensor
from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.typecheck import check as typecheck_dsl
from arranger.intake import coverage
from arranger.intake.aten_frontend import CONTROL_FLOW_REASON, import_module_aten
from arranger.intake.graph import Graph, Node, TensorInfo
from arranger.intake.graph_exec import forward as graph_forward
from arranger.intake.torch_frontend import IntakeError
from arranger.intake.transformer import normalize as normalize_transformer
from arranger.kernels.layout import MultiScoreLayout, MultiTokenLayout, ScoreLayout, TokenLayout, multi_score_layout, pack_sequence, unpack_sequence
from arranger.kernels.mamba_ops import causal_depthwise_conv1d, clamp_or_elide, prefix_cumsum, softplus_poly
from arranger.kernels import transformer as tr
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.planners.transformer_rule import (
    centered_softmax_adjustments,
    plan as rule_plan,
    select_approximation,
    squared_softmax_adjustments,
)
from hefra_arranger_bridge import evaluate_exported_module, export_callable, export_ptdsl_program
from hefra_arranger_bridge.audit import single_pass


def _run_slot_program(prog, weights, arrays):
    packed = [arr[0] for arr in pack_inputs(prog, arrays)]
    b = MockBackend(prog.header.slots)
    b.bind(packed)
    outs, out_lays = lower(prog, weights, b)
    decoded = decode_outputs([c.value for c in outs], out_lays)
    return decoded[0][None], packed, out_lays


def _as_numpy(val):
    return val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestP01SoftmaxCenteringAndTightRange(unittest.TestCase):
    def test_qwen25_wide_offset_softmax_plans_and_matches_slots_and_hefra(self):
        # Reproduce Qwen2.5-0.5B Layer 0 failure: scores span [35.9, 1604.5] across rows
        # while within-row spread is modest (~5).
        rng = np.random.default_rng(2026)
        L = 16
        H = 4
        graph = Graph(
            "qwen25_softmax_probe",
            [Node("n0", "softmax", ["x", "mask"], ["y"], dict(axis=-1, keep="causal", mask="mask"), "test")],
            {
                "x": TensorInfo("x", (1, H, L, L), "input"),
                "mask": TensorInfo("mask", (1, L), "mask"),
                "y": TensorInfo("y", (1, H, L, L), "act"),
            },
            {},
            ["x", "mask"],
            ["y"],
        )
        graph.intake_stats = dict(transformer_normalized=True)

        # Build 8 calibration samples with huge per-row offsets (36..1604) and tight intra-row range.
        samples_x = []
        samples_m = []
        for s in range(8):
            offsets = rng.uniform(36.0, 1600.0, size=(1, H, L, 1))
            local = rng.uniform(-2.0, 2.5, size=(1, H, L, L))
            arr = offsets + local
            if s == 0:
                arr[0, 0, 0, 0] = 35.898129
                arr[0, 1, 15, 15] = 1604.546686
            samples_x.append(arr)
            valid = L if s % 2 == 0 else 10
            m = np.zeros((1, L), dtype=np.float64)
            m[0, :valid] = 1.0
            samples_m.append(m)
        cal_inputs = {
            "x": np.concatenate(samples_x, axis=0),
            "mask": np.concatenate(samples_m, axis=0),
        }
        cal = analyzer.calibrate(graph, cal_inputs, batch=4)
        self.assertIn("y::exp_centered", cal)
        self.assertIn("y::inv_centered", cal)

        # Confirm the uncentered formula still exhibits the huge ~157k ratio, while centered collapses it.
        uncentered = squared_softmax_adjustments(cal["y::exp"], L)
        centered = centered_softmax_adjustments(cal["y::exp_centered"], cal["y::inv_centered"], L)
        self.assertGreater(uncentered["inv_domain"][1] / uncentered["inv_domain"][0], 1e4)
        self.assertLess(centered["inv_domain"][1] / centered["inv_domain"][0], 500.0)

        # Plan succeeds automatically via row_mean centering + calibrated denominator bounds!
        source = rule_plan(graph, cal, slots=16384)
        self.assertIn('center="row_mean"', source)
        prog = parse(source)
        chk = typecheck_dsl(prog, {})
        self.assertTrue(chk.ok, chk.diags)

        # Compare exact vs approx tensor output AND slot-level MockBackend parity on both ScoreLayout & MultiScoreLayout.
        test_x = samples_x[1]
        test_m = samples_m[1]
        y_exact = transformer_tensor.run(prog, {}, {"x": test_x, "mask": test_m}, act_mode="exact")
        y_approx = transformer_tensor.run(prog, {}, {"x": test_x, "mask": test_m}, act_mode="program")
        valid_mask = (np.arange(L)[None, :] <= np.arange(L)[:, None]) & (test_m[0].astype(bool)[None, :])
        # Check valid query rows (rows 0..9 when valid=10)
        rel_err = float(np.max(np.abs(y_approx[0, :, :10, :] - y_exact[0, :, :10, :])))
        self.assertLess(rel_err, 5e-3)

        # Slot-level parity on ScoreLayout (lowered directly from PT-DSL)
        # Note: pack x with layout="score" for ScoreLayout lowering.
        score_src = source.replace('layout="flat"', 'layout="score"', 1)
        score_prog = parse(score_src)
        self.assertTrue(typecheck_dsl(score_prog, {}).ok)
        slot_y, packed_in, out_lays = _run_slot_program(score_prog, {}, [test_x, test_m])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-12)

        # MultiScoreLayout parity with center="row_mean"
        ms_lay = multi_score_layout(16384, L, H, L)
        ms_inputs = list(pack_sequence(test_x[0], ms_lay)) + [np.pad(test_m[0], (0, 16384 - L))]
        b2 = MockBackend(16384)
        b2.bind(ms_inputs)
        xs_ct = [b2.input(i) for i in range(len(ms_inputs) - 1)]
        mask_ct = [b2.input(len(ms_inputs) - 1)]
        sm_op = next(op for op in score_prog.ops if op.kind == "softmax")
        a = sm_op.attrs
        ms_outs, _ = tr.softmax(
            b2, xs_ct, ms_lay, tr.approximation(a, "exp", "exp"), tr.approximation(a, "inv", "inv"),
            keep=a["keep"], mask=mask_ct, mask_layout=tr.FlatLayout(16384, L),
            center="row_mean", shift=a["shift"], inv_scale=a["inv_scale"], steps=a["steps"],
            step_inv=tr.approximation(a, "step_inv", "inv") if a.get("steps") else None,
        )
        ms_y = unpack_sequence([c.value for c in ms_outs], ms_lay)[None]
        np.testing.assert_allclose(ms_y, y_approx, rtol=0, atol=1e-12)

        # Hefra export + single-pass audit + sim_hefra parity
        with TemporaryDirectory() as tmp:
            bundle = export_ptdsl_program(score_src, {}, output_dir=Path(tmp) / "sm", name="qwen25_sm",
                                          lazy_rescale=True, lazy_rescale_mode="linear_only")
            audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["broken"], 0)
            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            sim_y = decode_outputs(sim_outs, out_lays)[0][None]
            np.testing.assert_allclose(sim_y, y_approx, rtol=0, atol=1e-12)

    def test_extended_newton_recovers_wide_domain_without_changing_small_domains(self):
        # Small domain uses <=5 iterations (extended_newton=False)
        small = select_approximation("inv", (0.05, 1.0))
        self.assertIsNotNone(small["selected"])
        self.assertFalse(small["extended_newton"])
        # Very wide domain (ratio 1e5) exceeds 5 iters but converges within 6..10 iters
        wide = select_approximation("inv", (1e-5, 1.0))
        self.assertIsNotNone(wide["selected"])
        self.assertTrue(wide["extended_newton"])
        self.assertGreater(wide["selected"]["iters"], 5)
        self.assertLessEqual(wide["selected"]["iters"], 10)


class TestP02GroupedRMSNorm(unittest.TestCase):
    def test_handworked_two_head_example_across_all_layouts(self):
        # Head 0: [1, 1] (rms=1), Head 1: [7, 7] (rms=7), shared weight [1, 1] -> [1, 1, 1, 1].
        x = np.array([[[1.0, 1.0, 7.0, 7.0]]], dtype=np.float64)
        w = np.array([1.0, 1.0], dtype=np.float64)
        expected = np.array([[[1.0, 1.0, 1.0, 1.0]]], dtype=np.float64)
        attrs = dict(fn="rsqrt", method="cheb", deg=15, domain=(0.5, 60.0))

        # 1. TokenLayout
        b = MockBackend(16)
        b.bind([np.pad(x[0, 0], (0, 12))])
        tl = TokenLayout(16, 1, 4)
        ct = [b.input(0)]
        outs, _ = tr.normalize(b, ct, tl, w, None, 1e-12, attrs, rms=True, group_size=2, exact=True)
        np.testing.assert_allclose(outs[0].value[:4], expected[0, 0], rtol=0, atol=1e-11)

        # 2. MultiTokenLayout (token-major)
        mt = MultiTokenLayout(16, 1, 4, stride=4)
        mt_in = list(pack_sequence(x[0], mt))
        b2 = MockBackend(16)
        b2.bind(mt_in)
        ct2 = [b2.input(i) for i in range(len(mt_in))]
        outs2, _ = tr.normalize(b2, ct2, mt, w, None, 1e-12, attrs, rms=True, group_size=2, exact=True)
        np.testing.assert_allclose(unpack_sequence([c.value for c in outs2], mt), expected[0], rtol=0, atol=1e-11)

        # 3. MultiTokenLayout (feature-major)
        fm = MultiTokenLayout(16, 2, 4, stride=4, feature_major=True)
        x2 = np.array([[1.0, 1.0, 7.0, 7.0], [2.0, 2.0, 4.0, 4.0]], dtype=np.float64)
        fm_in = list(pack_sequence(x2, fm))
        b3 = MockBackend(16)
        b3.bind(fm_in)
        ct3 = [b3.input(i) for i in range(len(fm_in))]
        outs3, _ = tr.normalize(b3, ct3, fm, w, None, 1e-12, attrs, rms=True, group_size=2, exact=True)
        np.testing.assert_allclose(unpack_sequence([c.value for c in outs3], fm), np.ones_like(x2), rtol=0, atol=1e-11)

    def test_coverage_rejects_mismatched_rmsnorm_weight_width_before_calibration(self):
        graph = Graph(
            "bad_qnorm",
            [Node("n0", "rmsnorm", ["x"], ["y"], dict(weight="q_norm.weight", eps=1e-6), "test")],
            {"x": TensorInfo("x", (1, 4, 2048), "input"), "y": TensorInfo("y", (1, 4, 2048), "act"),
             "q_norm.weight": TensorInfo("q_norm.weight", (128,), "weight")},
            {"q_norm.weight": np.ones(128, dtype=np.float64)},
            ["x"],
            ["y"],
        )
        res = coverage.check(graph)
        self.assertFalse(res["ok"])
        self.assertTrue(any("q_norm.weight" in d["reason"] and "2048" in d["reason"] for d in res["diags"]))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_qwen3_style_block_with_qnorm_knorm_end_to_end(self):
        class RMSNorm(nn.Module):
            def __init__(self, dim, eps=1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

        class Qwen3MiniBlock(nn.Module):
            def __init__(self, d_model=64, h_q=4, h_kv=2, head_dim=32):
                super().__init__()
                self.h_q, self.h_kv, self.head_dim = h_q, h_kv, head_dim
                self.in_norm = RMSNorm(d_model)
                self.q_proj = nn.Linear(d_model, h_q * head_dim, bias=False)
                self.k_proj = nn.Linear(d_model, h_kv * head_dim, bias=False)
                self.v_proj = nn.Linear(d_model, h_kv * head_dim, bias=False)
                self.q_norm = RMSNorm(head_dim)
                self.k_norm = RMSNorm(head_dim)
                self.o_proj = nn.Linear(h_q * head_dim, d_model, bias=False)
                self.post_norm = RMSNorm(d_model)
                self.up = nn.Linear(d_model, d_model, bias=False)

            def forward(self, x):
                h = self.in_norm(x)
                b, l, _ = h.shape
                q = self.q_norm(self.q_proj(h).view(b, l, self.h_q, self.head_dim)).transpose(1, 2)
                k = self.k_norm(self.k_proj(h).view(b, l, self.h_kv, self.head_dim)).transpose(1, 2)
                v = self.v_proj(h).view(b, l, self.h_kv, self.head_dim).transpose(1, 2)
                rep = self.h_q // self.h_kv
                k_rep = k.repeat_interleave(rep, dim=1)
                v_rep = v.repeat_interleave(rep, dim=1)
                scores = (q @ k_rep.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
                causal = torch.triu(torch.full((l, l), float("-inf"), dtype=scores.dtype), diagonal=1)
                probs = torch.softmax(scores + causal, dim=-1)
                ctx = (probs @ v_rep).transpose(1, 2).reshape(b, l, self.h_q * self.head_dim)
                out = x + self.o_proj(ctx)
                return out + self.up(self.post_norm(out))

        torch.manual_seed(7)
        mod = Qwen3MiniBlock().double().eval()
        xs = [torch.randn(1, 4, 64, dtype=torch.float64) * 0.5 for _ in range(4)]
        raw = import_module_aten(mod, (xs[0],), "qwen3_mini", validation_inputs=[(t,) for t in xs[1:]])
        norm = normalize_transformer(raw)

        # Static coverage check must pass and distinguish 2 grouped (head_dim=32) vs 2 full (d_model=64) RMSNorms.
        cov = coverage.check(norm)
        self.assertTrue(cov["ok"], cov["diags"])
        rms_nodes = [n for n in norm.nodes if n.op == "rmsnorm"]
        self.assertEqual(len(rms_nodes), 4)
        grouped = [n for n in rms_nodes if n.attrs.get("group_size") == 32]
        full = [n for n in rms_nodes if n.attrs.get("group_size") is None]
        self.assertEqual((len(grouped), len(full)), (2, 2))

        # Float64 graph_exec matches PyTorch exactly.
        pt_y = mod(xs[0]).detach().numpy()
        gr_y = _as_numpy(graph_forward(norm, {norm.inputs[0]: xs[0].numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(gr_y, pt_y, rtol=0, atol=1e-12)

        # Calibrate, plan PT-DSL, typecheck, run tensor + MockBackend + Hefra export!
        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([t.numpy() for t in xs], axis=0)}, batch=2)
        src = rule_plan(norm, cal, slots=16384)
        self.assertIn("group_size=32", src)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_exact = transformer_tensor.run(prog, norm.weights, xs[0].numpy(), act_mode="exact")
        np.testing.assert_allclose(y_exact, pt_y, rtol=0, atol=1e-12)
        y_approx = transformer_tensor.run(prog, norm.weights, xs[0].numpy(), act_mode="program")
        self.assertLess(float(np.max(np.abs(y_approx - pt_y))), 5e-3)

        slot_y, packed_in, out_lays = _run_slot_program(prog, norm.weights, [xs[0].numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-12)

        with TemporaryDirectory() as tmp:
            bundle = export_ptdsl_program(src, norm.weights, output_dir=Path(tmp) / "q3", name="qwen3_mini",
                                          lazy_rescale=True, lazy_rescale_mode="linear_only")
            audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["broken"], 0)
            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            sim_y = decode_outputs(sim_outs, out_lays)[0][None]
            np.testing.assert_allclose(sim_y, y_approx, rtol=0, atol=1e-12)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestP03DiagnosticsTF527AndNemotronGQA(unittest.TestCase):
    def test_first_trace_failure_preserves_stage_and_original_error(self):
        class ScalarBranch(nn.Module):
            def forward(self, x):
                if bool(torch.all(x > 0)):
                    return x + 1.0
                return x - 1.0

        with self.assertRaises(IntakeError) as ctx:
            import_module_aten(ScalarBranch(), (torch.ones(1, 4, dtype=torch.float64),), "scalar_branch")
        rec = ctx.exception.entries[0]
        self.assertEqual(rec.get("stage"), "intake.make_fx")
        self.assertNotIn(CONTROL_FLOW_REASON, rec["reason"])

    def test_tf527_bitwise_and_static_index_and_relu2(self):
        class OpsProbe(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("idx", torch.tensor([0, 2, 3], dtype=torch.long))
                self.fc = nn.Linear(3, 3, bias=False)

            def forward(self, x, m1, m2):
                comb = torch.bitwise_and(m1 > 0, m2 > 0).to(x.dtype)
                selected = x[:, self.idx] * comb
                return F.relu(self.fc(selected)).pow(2)

        torch.manual_seed(11)
        mod = OpsProbe().double().eval()
        x = torch.randn(1, 4, dtype=torch.float64)
        m1 = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64)
        m2 = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
        g = import_module_aten(mod, (x, m1, m2), "tf527_ops", validation_inputs=[(x * 0.5, m1, m2)])
        ref = mod(x, m1, m2).detach().numpy()
        got = _as_numpy(graph_forward(g, {g.inputs[0]: x.numpy(), g.inputs[1]: m1.numpy(), g.inputs[2]: m2.numpy()})[g.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)

        # Data-dependent indexing must be rejected cleanly.
        class DynamicIndex(nn.Module):
            def forward(self, x, idx):
                return x[:, idx.long()]

        with self.assertRaises(IntakeError):
            import_module_aten(DynamicIndex(), (torch.randn(1, 4), torch.tensor([0, 1])), "dyn_idx")

    def test_nemotron_layer12_gqa_and_relu2_end_to_end(self):
        # Nemotron-3-Nano-4B proportions: 5 Q-heads per KV-head, head_dim*H_Q != D_model, relu2 MLP.
        class NemotronGqaLayer(nn.Module):
            def __init__(self, d_model=48, h_q=5, h_kv=1, head_dim=16):
                super().__init__()
                self.h_q, self.h_kv, self.head_dim = h_q, h_kv, head_dim
                self.w_norm = nn.Parameter(torch.ones(d_model))
                self.q_proj = nn.Linear(d_model, h_q * head_dim, bias=False)
                self.k_proj = nn.Linear(d_model, h_kv * head_dim, bias=False)
                self.v_proj = nn.Linear(d_model, h_kv * head_dim, bias=False)
                self.o_proj = nn.Linear(h_q * head_dim, d_model, bias=False)
                self.mlp_up = nn.Linear(d_model, d_model, bias=False)
                self.mlp_down = nn.Linear(d_model, d_model, bias=False)

            def forward(self, x):
                h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w_norm
                b, l, _ = h.shape
                q = self.q_proj(h).view(b, l, self.h_q, self.head_dim).transpose(1, 2)
                k = self.k_proj(h).view(b, l, self.h_kv, self.head_dim).transpose(1, 2).repeat_interleave(self.h_q // self.h_kv, dim=1)
                v = self.v_proj(h).view(b, l, self.h_kv, self.head_dim).transpose(1, 2).repeat_interleave(self.h_q // self.h_kv, dim=1)
                scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
                causal = torch.triu(torch.full((l, l), float("-inf"), dtype=scores.dtype), diagonal=1)
                probs = torch.softmax(scores + causal, dim=-1)
                ctx = (probs @ v).transpose(1, 2).reshape(b, l, self.h_q * self.head_dim)
                out = x + self.o_proj(ctx)
                return out + self.mlp_down(F.relu(self.mlp_up(out)).pow(2))

        torch.manual_seed(12)
        mod = NemotronGqaLayer().double().eval()
        xs = [torch.randn(1, 4, 48, dtype=torch.float64) * 0.4 for _ in range(3)]
        raw = import_module_aten(mod, (xs[0],), "nemotron_l12_gqa", validation_inputs=[(t,) for t in xs[1:]])
        norm = normalize_transformer(raw)
        cov = coverage.check(norm)
        self.assertTrue(cov["ok"], cov["diags"])
        # Confirm pow(2) was lowered to mul so coverage passed without pow filter rejection.
        self.assertFalse(any(n.op == "act" and n.attrs.get("fn") == "pow" for n in norm.nodes))

        pt_y = mod(xs[0]).detach().numpy()
        gr_y = _as_numpy(graph_forward(norm, {norm.inputs[0]: xs[0].numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(gr_y, pt_y, rtol=0, atol=1e-12)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([t.numpy() for t in xs], axis=0)}, batch=2)
        src = rule_plan(norm, cal, slots=16384)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_approx = transformer_tensor.run(prog, norm.weights, xs[0].numpy(), act_mode="program")
        slot_y, _, _ = _run_slot_program(prog, norm.weights, [xs[0].numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-12)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestP1RecurrentMaskAndMamba2(unittest.TestCase):
    def test_p1a_recurrent_mask_tracing_guard_handles_all_ones_and_padded(self):
        fake_mod = ModuleType("transformers.masking_utils")
        fake_mod.is_tracing = lambda mask: False

        def create_recurrent_attention_mask(inputs_embeds, attention_mask):
            if inputs_embeds.shape[1] == 1:
                return None
            if not fake_mod.is_tracing(attention_mask) and torch.all(attention_mask == 1):
                return None
            return attention_mask[:, -inputs_embeds.shape[1]:].contiguous()

        class RecurrentMaskModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 4, bias=False)

            def forward(self, inputs_embeds, attention_mask):
                rm = create_recurrent_attention_mask(inputs_embeds, attention_mask)
                h = inputs_embeds if rm is None else inputs_embeds * rm.unsqueeze(-1)
                return self.proj(h)

        torch.manual_seed(3)
        mod = RecurrentMaskModel().double().eval()
        x1 = torch.randn(1, 4, 4, dtype=torch.float64)
        x2 = torch.randn(1, 4, 4, dtype=torch.float64)
        m_all = torch.ones(1, 4, dtype=torch.float64)
        m_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)

        with patch.dict(sys.modules, {"transformers.masking_utils": fake_mod}):
            g = import_module_aten(
                mod,
                (x1, m_all),
                "recurrent_mask_model",
                validation_inputs=[(x2, m_pad), (x2, m_all)],
            )
            # Guard must restore original is_tracing immediately after tracing.
            self.assertFalse(fake_mod.is_tracing(m_all))

        for x, m in ((x1, m_all), (x2, m_pad)):
            ref = mod(x, m).detach().numpy()
            got = _as_numpy(graph_forward(g, {g.inputs[0]: x.numpy(), g.inputs[1]: m.numpy()})[g.outputs[0]])
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)

    def test_p1b_mamba2_five_op_classes_import_and_slot_primitives(self):
        # 1) PyTorch ATen import of all 5 Mamba-2 op classes (conv1d with derived weight, softplus, clamp, 3x cumsum, zeros_like).
        class MiniMamba2Mixer(nn.Module):
            def __init__(self, c=8, k=4):
                super().__init__()
                self.conv_w = nn.Parameter(torch.randn(c, 1, k) * 0.2)
                self.conv_b = nn.Parameter(torch.randn(c) * 0.1)
                self.dt_bias = nn.Parameter(torch.zeros(c, 1))

            def forward(self, x):
                # x: [1, C, L]
                _, c, l = x.shape
                w_derived = self.conv_w.clone().view(c, 1, 4)
                conv_out = F.conv1d(x, w_derived, self.conv_b, stride=1, padding=3, groups=c)[:, :, :l]
                act_out = F.silu(conv_out)
                dt = torch.clamp(F.softplus(x + self.dt_bias), min=0.0)
                c1 = torch.cumsum(dt, dim=2)
                c2 = torch.cumsum(act_out, dim=2)
                c3 = torch.cumsum(c1 + c2, dim=2)
                init_state = torch.zeros_like(c3)
                return c3 + init_state

        torch.manual_seed(21)
        mod = MiniMamba2Mixer().double().eval()
        x1 = torch.randn(1, 8, 4, dtype=torch.float64) * 0.5
        x2 = torch.randn(1, 8, 4, dtype=torch.float64) * 0.5
        g = import_module_aten(mod, (x1,), "mini_mamba2", validation_inputs=[(x2,)])
        cov = coverage.check(g)
        self.assertTrue(cov["ok"], cov["diags"])
        ops = [n.op for n in g.nodes]
        self.assertIn("conv1d", ops)
        self.assertIn("clamp", ops)
        self.assertEqual(ops.count("cumsum"), 3)
        self.assertTrue(any(n.op == "act" and n.attrs.get("fn") == "softplus" for n in g.nodes))

        ref = mod(x1).detach().numpy()
        got_torch = _as_numpy(graph_forward(g, {g.inputs[0]: x1.numpy()})[g.outputs[0]])
        got_np = analyzer.reference_forward(g, {g.inputs[0]: x1.numpy()})[g.outputs[0]]
        np.testing.assert_allclose(got_torch, ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got_np, ref, rtol=0, atol=1e-12)

        # 2) CKKS slot-level primitives & Hefra export audit (broken == 0, parity <= 1e-12).
        rng = np.random.default_rng(99)
        L, C, K = 8, 4, 4
        slots = 64
        x_mat = rng.uniform(-0.8, 0.8, size=(L, C))
        w_conv = rng.uniform(-0.3, 0.3, size=(C, 1, K))
        b_conv = rng.uniform(-0.1, 0.1, size=(C,))
        packed = np.zeros(slots, dtype=np.float64)
        for t in range(L):
            packed[t * C:(t + 1) * C] = x_mat[t]

        # Expected causal depthwise conv1d + group-isolated cumsum + softplus + elided clamp(min=0)
        conv_ref = F.conv1d(
            torch.from_numpy(x_mat.T[None]), torch.from_numpy(w_conv), torch.from_numpy(b_conv),
            stride=1, padding=K - 1, groups=C,
        )[0, :, :L].T.numpy()
        # Multi-group cumsum across 2 groups of length 4 along time axis (with elem_stride=C)
        cs_ref = np.concatenate([np.cumsum(conv_ref[:4], axis=0), np.cumsum(conv_ref[4:], axis=0)], axis=0)

        def trace_mamba_ops(backend, ct):
            c_out = causal_depthwise_conv1d(backend, ct, w_conv, b_conv, length=L, channels=C)
            # Cumsum each channel independently across 2 groups of length 4
            cs_out = prefix_cumsum(backend, c_out, length=4, groups=2, elem_stride=C, lane_width=C, group_stride=4 * C)
            sp = softplus_poly(backend, ct, deg=15, domain=(-2.0, 2.0))
            sp_clamped, elided = clamp_or_elide(backend, sp, min_val=0.0, certified_bounds=(0.1, 2.5))
            assert elided is True
            clamped_active, elided2 = clamp_or_elide(backend, ct, min_val=-0.4, max_val=0.4, deg=15, domain=(-1.0, 1.0))
            assert elided2 is False
            return c_out, cs_out, sp_clamped, clamped_active

        with TemporaryDirectory() as tmp:
            bundle = export_callable(trace_mamba_ops, slots=slots, n_inputs=1,
                                     output_dir=Path(tmp) / "mamba_ops", name="mamba_ops", lazy_rescale=True)
            audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["broken"], 0)
            outs, _ = evaluate_exported_module(bundle.root, [packed])
            c_got = outs[0][:L * C].reshape(L, C)
            cs_got = outs[1][:L * C].reshape(L, C)
            sp_got = outs[2][:L * C].reshape(L, C)
            cl_got = outs[3][:L * C].reshape(L, C)
            np.testing.assert_allclose(c_got, conv_ref, rtol=0, atol=1e-12)
            np.testing.assert_allclose(cs_got, cs_ref, rtol=0, atol=1e-12)
            np.testing.assert_allclose(sp_got, np.logaddexp(0.0, x_mat), rtol=0, atol=1e-5)
            self.assertLess(float(np.max(np.abs(cl_got - np.clip(x_mat, -0.4, 0.4)))), 0.03)


class TestP4BExtendedPlaintextIntake(unittest.TestCase):
    def test_pytorch_mha_and_transformer_encoder_layer_sdpa_end_to_end(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        layer = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32,
                                           dropout=0.0, batch_first=True, norm_first=True).eval().double()
        x1 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.4
        x2 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.4
        x3 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.4

        raw = import_module_aten(layer, (x1,), "torch_enc", validation_inputs=[(x2,), (x3,)])
        norm = normalize_transformer(raw, strict=True)
        chk = coverage.check(norm, slots=16384)
        self.assertTrue(chk["ok"], chk["diags"])

        # Fused in_proj was split into per-role linear projections with no dead fused node left behind.
        in_shapes = [norm.tensors[n.outputs[0]].shape for n in norm.nodes if n.op == "linear"]
        self.assertNotIn((1, 4, 48), in_shapes)

        ref = layer(x1).detach().numpy()
        got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([t.numpy() for t in (x1, x2, x3)], axis=0)})
        src = rule_plan(norm, cal, slots=16384)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_approx = transformer_tensor.run(prog, norm.weights, {norm.inputs[0]: x1.numpy()}, act_mode="program")
        slot_y, packed_in, out_lays = _run_slot_program(prog, norm.weights, [x1.numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-11)

        with TemporaryDirectory() as tmp:
            bundle = export_ptdsl_program(src, norm.weights, output_dir=Path(tmp) / "enc",
                                          name="torch_enc", lazy_rescale=True, lazy_rescale_mode="linear_only")
            audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["broken"], 0)
            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            sim_y = decode_outputs(sim_outs, out_lays)[0][None]
            np.testing.assert_allclose(sim_y, y_approx, rtol=0, atol=1e-11)

    def test_fused_gqa_qkv_sdpa_causal_and_fused_gate_up_swiglu(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class PhiStyleBlock(nn.Module):
            def __init__(self, d=16, h=4, hkv=2, d_ff=24):
                super().__init__()
                self.h, self.hkv, self.dh = h, hkv, d // h
                self.qkv = nn.Linear(d, (h + 2 * hkv) * self.dh, bias=False)
                self.o = nn.Linear(d, d, bias=False)
                self.gate_up = nn.Linear(d, 2 * d_ff, bias=False)
                self.down = nn.Linear(d_ff, d, bias=False)

            def forward(self, x):
                b, l, _ = x.shape
                qkv = self.qkv(x)
                q, k, v = torch.split(qkv, [self.h * self.dh, self.hkv * self.dh, self.hkv * self.dh], dim=-1)
                q = q.view(b, l, self.h, self.dh).transpose(1, 2)
                k = k.view(b, l, self.hkv, self.dh).transpose(1, 2).repeat_interleave(self.h // self.hkv, dim=1)
                v = v.view(b, l, self.hkv, self.dh).transpose(1, 2).repeat_interleave(self.h // self.hkv, dim=1)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn = attn.transpose(1, 2).contiguous().view(b, l, self.h * self.dh)
                x = x + self.o(attn)
                gate, up = self.gate_up(x).chunk(2, dim=-1)
                return x + self.down(F.silu(gate) * up)

        torch.manual_seed(43)
        mod = PhiStyleBlock().eval().double()
        x1 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.4
        x2 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.4

        raw = import_module_aten(mod, (x1,), "phi_fused", validation_inputs=[(x2,)])
        norm = normalize_transformer(raw, strict=True)
        chk = coverage.check(norm, slots=16384)
        self.assertTrue(chk["ok"], chk["diags"])
        sm = next(n for n in norm.nodes if n.op == "softmax")
        self.assertEqual(sm.attrs["keep"], "causal")
        mm = next(n for n in norm.nodes if n.op == "matmul" and n.attrs["transpose_b"])
        self.assertEqual(mm.attrs["heads"], 4)
        self.assertIn(mm.attrs["kv_heads"], (2, 4))

        ref = mod(x1).detach().numpy()
        got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-11)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([x1.numpy(), x2.numpy()], axis=0)})
        src = rule_plan(norm, cal, slots=16384)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_approx = transformer_tensor.run(prog, norm.weights, {norm.inputs[0]: x1.numpy()}, act_mode="program")
        slot_y, _, _ = _run_slot_program(prog, norm.weights, [x1.numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-11)

        # Also verify eager fused GQA QKV preserves kv_heads=2 without duplicating KV projections.
        class EagerFusedGQA(nn.Module):
            def __init__(self, d=16, h=4, hkv=2):
                super().__init__()
                self.h, self.hkv, self.dh = h, hkv, d // h
                self.qkv = nn.Linear(d, (h + 2 * hkv) * self.dh, bias=False)
                self.o = nn.Linear(d, d, bias=False)

            def forward(self, x):
                b, l, _ = x.shape
                q, k, v = torch.split(self.qkv(x), [self.h * self.dh, self.hkv * self.dh, self.hkv * self.dh], dim=-1)
                q = q.view(b, l, self.h, self.dh).transpose(1, 2)
                k = k.view(b, l, self.hkv, self.dh).transpose(1, 2).repeat_interleave(self.h // self.hkv, dim=1)
                v = v.view(b, l, self.hkv, self.dh).transpose(1, 2).repeat_interleave(self.h // self.hkv, dim=1)
                scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
                probs = torch.softmax(scores, dim=-1)
                return self.o(torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, l, self.h * self.dh))

        eager_mod = EagerFusedGQA().eval().double()
        eager_norm = normalize_transformer(import_module_aten(eager_mod, (x1,), "eager_gqa", validation_inputs=[(x2,)]), strict=True)
        eager_mm = next(n for n in eager_norm.nodes if n.op == "matmul" and n.attrs["transpose_b"])
        self.assertEqual((eager_mm.attrs["heads"], eager_mm.attrs["kv_heads"]), (4, 2))
        np.testing.assert_allclose(
            _as_numpy(graph_forward(eager_norm, {eager_norm.inputs[0]: x1.numpy()})[eager_norm.outputs[0]]),
            eager_mod(x1).detach().numpy(), rtol=0, atol=1e-11,
        )

    def test_transformers527_create_causal_mask_index_and_bitwise_in_masks_algebra(self):
        import torch
        import torch.nn as nn

        class TF527MaskedAttn(nn.Module):
            def __init__(self, d=16, h=4):
                super().__init__()
                self.h, self.dh = h, d // h
                self.q = nn.Linear(d, d, bias=False)
                self.k = nn.Linear(d, d, bias=False)
                self.v = nn.Linear(d, d, bias=False)
                self.o = nn.Linear(d, d, bias=False)

            def forward(self, x, attention_mask):
                b, l, d = x.shape
                q = self.q(x).view(b, l, self.h, self.dh).transpose(1, 2)
                k = self.k(x).view(b, l, self.h, self.dh).transpose(1, 2)
                v = self.v(x).view(b, l, self.h, self.dh).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
                # Transformers 5.27.1 create_causal_mask style: index.Tensor + bitwise_and + bitwise_not + where
                batch_idx = torch.zeros((1, 1, 1, 1), dtype=torch.long)
                kv_idx = torch.arange(l, dtype=torch.long).view(1, 1, 1, l)
                q_idx = torch.arange(l, dtype=torch.long).view(1, 1, l, 1)
                causal_bool = kv_idx <= q_idx
                pad_bool = attention_mask.to(dtype=torch.bool)[batch_idx, kv_idx]
                keep_bool = causal_bool & pad_bool
                zero = torch.zeros_like(scores[:, :1])
                add_mask = torch.where(~keep_bool, torch.full_like(zero, -1e9), zero)
                probs = torch.softmax(scores + add_mask, dim=-1)
                out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, l, d)
                return self.o(out)

        torch.manual_seed(44)
        mod = TF527MaskedAttn().eval().double()
        x1 = torch.randn(1, 6, 16, dtype=torch.float64) * 0.4
        m1 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        x2 = torch.randn(1, 6, 16, dtype=torch.float64) * 0.4
        m2 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)

        raw = import_module_aten(mod, (x1, m1), "tf527_mask", validation_inputs=[(x2, m2)])
        norm = normalize_transformer(raw, strict=True)
        chk = coverage.check(norm, slots=16384)
        self.assertTrue(chk["ok"], chk["diags"])
        sm = next(n for n in norm.nodes if n.op == "softmax")
        self.assertEqual(sm.attrs["keep"], "causal")
        self.assertEqual(sm.attrs["mask"], norm.inputs[1])

        ref = mod(x1, m1).detach().numpy()
        got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy(), norm.inputs[1]: m1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-11)

    def test_rmsnorm_variants_and_fp16_bf16_casts(self):
        import torch
        import torch.nn as nn

        class RMSVariants(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.w1 = nn.Parameter(torch.ones(d) * 1.1)
                self.w2 = nn.Parameter(torch.ones(d) * 0.9)
                self.no_affine = nn.RMSNorm(d, eps=1e-6, elementwise_affine=False)
                self.proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                # 1) x * x manual RMSNorm with float32/bfloat16 cast pattern
                x_f = x.to(torch.float32)
                var1 = (x_f * x_f).mean(-1, keepdim=True)
                y1 = (x_f * torch.rsqrt(var1 + 1e-6)).to(x.dtype) * self.w1
                # 2) x / sqrt(mean(x**2) + eps) RMSNorm
                var2 = y1.pow(2).mean(-1, keepdim=True)
                y2 = (y1 / torch.sqrt(var2 + 1e-6)) * self.w2
                # 3) Weightless nn.RMSNorm(elementwise_affine=False)
                y3 = self.no_affine(y2)
                return self.proj(y3)

        torch.manual_seed(45)
        mod = RMSVariants().eval().double()
        x1 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.6 + 0.1
        x2 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.6 - 0.1

        raw = import_module_aten(mod, (x1,), "rms_variants", validation_inputs=[(x2,)])
        norm = normalize_transformer(raw, strict=True)
        chk = coverage.check(norm, slots=16384)
        self.assertTrue(chk["ok"], chk["diags"])
        rms_nodes = [n for n in norm.nodes if n.op == "rmsnorm"]
        self.assertEqual(len(rms_nodes), 3)
        self.assertIsNone(rms_nodes[2].attrs["weight"])

        ref = mod(x1).detach().numpy()
        got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([x1.numpy(), x2.numpy()], axis=0)})
        src = rule_plan(norm, cal, slots=16384)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_approx = transformer_tensor.run(prog, norm.weights, {norm.inputs[0]: x1.numpy()}, act_mode="program")
        slot_y, _, _ = _run_slot_program(prog, norm.weights, [x1.numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-11)

    def test_rsub_hardsigmoid_leaky_relu_unbind_repeat_and_positive_act_domain(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class GatedMiscBlock(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.proj = nn.Linear(d, 2 * d, bias=True)
                self.out = nn.Linear(d, d, bias=False)

            def forward(self, x):
                # unbind + hardsigmoid + 1.0 - gate (rsub) + leaky_relu + ones_like/full_like
                a, b = self.proj(x).view(1, x.shape[1], 2, x.shape[2]).unbind(dim=2)
                gate = F.hardsigmoid(a)
                mixed = gate * F.leaky_relu(b, negative_slope=0.1) + (1.0 - gate) * x
                # Positive-only shift before silu to verify outward domain expansion in transformer_rule
                pos = mixed * 0.05 + torch.ones_like(mixed) + torch.full_like(mixed, 0.25)
                return self.out(F.silu(pos))

        torch.manual_seed(46)
        mod = GatedMiscBlock().eval().double()
        x1 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.5
        x2 = torch.randn(1, 4, 16, dtype=torch.float64) * 0.5

        raw = import_module_aten(mod, (x1,), "gated_misc", validation_inputs=[(x2,)])
        norm = normalize_transformer(raw, strict=True)
        chk = coverage.check(norm, slots=16384)
        self.assertTrue(chk["ok"], chk["diags"])

        ref = mod(x1).detach().numpy()
        got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-11)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([x1.numpy(), x2.numpy()], axis=0)})
        src = rule_plan(norm, cal, slots=16384)
        self.assertIn('fn="hardsigmoid"', src)
        self.assertIn('reverse=True', src)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        y_approx = transformer_tensor.run(prog, norm.weights, {norm.inputs[0]: x1.numpy()}, act_mode="program")
        slot_y, packed_in, out_lays = _run_slot_program(prog, norm.weights, [x1.numpy()])
        np.testing.assert_allclose(slot_y, y_approx, rtol=0, atol=1e-11)

        with TemporaryDirectory() as tmp:
            bundle = export_ptdsl_program(src, norm.weights, output_dir=Path(tmp) / "gated",
                                          name="gated_misc", lazy_rescale=True, lazy_rescale_mode="linear_only")
            audit = single_pass(bundle.module_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["broken"], 0)
            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            sim_y = decode_outputs(sim_outs, out_lays)[0][None]
            np.testing.assert_allclose(sim_y, y_approx, rtol=0, atol=1e-11)

    def test_real_transformers_qwen25_qwen3_nemotron_and_cached_bert(self):
        try:
            import torch
            import transformers
            from transformers import (
                NemotronHConfig,
                NemotronHForCausalLM,
                Qwen2Config,
                Qwen2ForCausalLM,
                Qwen3Config,
                Qwen3ForCausalLM,
            )
        except Exception as exc:
            self.skipTest(f"transformers 5.x models unavailable: {exc}")

        class CausalWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, inputs_embeds, attention_mask):
                return self.m(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                              use_cache=False, return_dict=False)[0]

        torch.manual_seed(101)
        L, D = 8, 32
        x1 = torch.randn(1, L, D, dtype=torch.float64) * 0.3
        m1 = torch.tensor([[1.0] * 6 + [0.0, 0.0]], dtype=torch.float64)
        x2 = torch.randn(1, L, D, dtype=torch.float64) * 0.3
        m2 = torch.tensor([[1.0] * L], dtype=torch.float64)
        sel1 = np.zeros((1, L)); sel1[0, 5] = 1.0
        sel2 = np.zeros((1, L)); sel2[0, 7] = 1.0

        # Qwen2.5 (eager & sdpa) and Qwen3 (eager & sdpa)
        for attn in ("eager", "sdpa"):
            c2 = Qwen2Config(vocab_size=64, hidden_size=D, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
            c2._attn_implementation = attn
            w2 = CausalWrap(Qwen2ForCausalLM(c2)).eval().double()
            norm2 = normalize_transformer(
                import_module_aten(w2, (x1, m1), f"q2_{attn}", validation_inputs=[(x2, m2)]),
                last_position=True, strict=True,
            )
            self.assertTrue(coverage.check(norm2, slots=16384)["ok"])
            mm2 = next(n for n in norm2.nodes if n.op == "matmul" and n.attrs["transpose_b"])
            self.assertEqual((mm2.attrs["heads"], mm2.attrs["kv_heads"]), (4, 2))
            got2 = _as_numpy(graph_forward(norm2, {norm2.inputs[0]: x1.numpy(), norm2.inputs[1]: m1.numpy(), "sel": sel1})[norm2.outputs[0]])
            np.testing.assert_allclose(got2, w2(x1, m1).detach().numpy()[:, 5:6, :], rtol=0, atol=1e-6)

            c3 = Qwen3Config(vocab_size=64, hidden_size=D, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
            c3._attn_implementation = attn
            w3 = CausalWrap(Qwen3ForCausalLM(c3)).eval().double()
            norm3 = normalize_transformer(
                import_module_aten(w3, (x1, m1), f"q3_{attn}", validation_inputs=[(x2, m2)]),
                last_position=True, strict=True,
            )
            self.assertTrue(coverage.check(norm3, slots=16384)["ok"])
            got3 = _as_numpy(graph_forward(norm3, {norm3.inputs[0]: x1.numpy(), norm3.inputs[1]: m1.numpy(), "sel": sel1})[norm3.outputs[0]])
            np.testing.assert_allclose(got3, w3(x1, m1).detach().numpy()[:, 5:6, :], rtol=0, atol=1e-6)

        # Nemotron-H full hybrid ('M-*': Mamba-2 + MLP + Attention + create_recurrent_attention_mask)
        c_full = NemotronHConfig(
            vocab_size=64, hidden_size=D, intermediate_size=64, num_hidden_layers=3,
            hybrid_override_pattern="M-*", num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            mamba_num_heads=4, mamba_head_dim=8, ssm_state_size=8, n_groups=2,
            conv_kernel=4, chunk_size=4, use_cache=False,
        )
        c_full._attn_implementation = "eager"
        w_full = CausalWrap(NemotronHForCausalLM(c_full)).eval().double()
        raw_full = import_module_aten(w_full, (x1, m1), "nem_full", validation_inputs=[(x2, m2)])
        got_full = _as_numpy(graph_forward(raw_full, {raw_full.inputs[0]: x1.numpy(), raw_full.inputs[1]: m1.numpy()})[raw_full.outputs[0]])
        np.testing.assert_allclose(got_full, w_full(x1, m1).detach().numpy(), rtol=0, atol=1e-10)


class TestPR4ReviewRegressions(unittest.TestCase):
    def test_pr4_p1_02_fused_linear_binary_slices_do_not_overwrite(self):
        import torch
        import torch.nn as nn

        class SplitMul(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(1, 2, bias=False)
                with torch.no_grad():
                    self.fc.weight.copy_(torch.tensor([[1.0], [2.0]]))

            def forward(self, x):
                a, b = self.fc(x).chunk(2, dim=-1)
                return a * b

        mod = SplitMul().eval().double()
        x1 = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
        x2 = torch.tensor([[[3.0], [-1.0]]], dtype=torch.float64)
        ref = mod(x1).detach().numpy()
        np.testing.assert_allclose(ref.reshape(-1), [2.0, 8.0], rtol=0, atol=1e-12)

        raw = import_module_aten(mod, (x1,), "split_mul", validation_inputs=[(x2,)])
        got_raw = _as_numpy(graph_forward(raw, {raw.inputs[0]: x1.numpy()})[raw.outputs[0]])
        np.testing.assert_allclose(got_raw, ref, rtol=0, atol=1e-12)

        norm = normalize_transformer(raw, strict=True)
        self.assertTrue(coverage.check(norm, slots=1024)["ok"])
        got_norm = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got_norm, ref, rtol=0, atol=1e-12)

        cal = analyzer.calibrate(norm, {norm.inputs[0]: np.concatenate([x1.numpy(), x2.numpy()], axis=0)})
        src = rule_plan(norm, cal, slots=1024)
        prog = parse(src)
        self.assertTrue(typecheck_dsl(prog, {k: v.shape for k, v in norm.weights.items()}).ok)
        slot_y, packed_in, out_lays = _run_slot_program(prog, norm.weights, [x1.numpy()])
        np.testing.assert_allclose(slot_y, ref, rtol=0, atol=1e-12)
        with TemporaryDirectory() as tmp:
            bundle = export_ptdsl_program(src, norm.weights, output_dir=Path(tmp) / "sm",
                                          name="split_mul", lazy_rescale=True, lazy_rescale_mode="linear_only")
            sim_outs, _ = evaluate_exported_module(bundle.root, packed_in)
            sim_y = decode_outputs(sim_outs, out_lays)[0][None]
            np.testing.assert_allclose(sim_y, ref, rtol=0, atol=1e-12)

    def test_pr4_p1_03_attention_scale_fold_preserves_shared_branch_and_outputs(self):
        import torch
        import torch.nn as nn

        class SharedScoreScale(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                s = q @ q.transpose(-2, -1)
                a = torch.softmax(s, dim=-1) @ q
                b = torch.softmax(s * 0.5, dim=-1) @ q
                return (a + b).transpose(1, 2).reshape(x.shape)

        mod = SharedScoreScale().eval().double()
        x1 = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
        x2 = torch.tensor([[[0.5], [-1.0]]], dtype=torch.float64)
        ref = mod(x1).detach().numpy()

        raw = import_module_aten(mod, (x1,), "shared_scale", validation_inputs=[(x2,)])
        got_raw = _as_numpy(graph_forward(raw, {raw.inputs[0]: x1.numpy()})[raw.outputs[0]])
        np.testing.assert_allclose(got_raw, ref, rtol=0, atol=1e-12)

        norm = normalize_transformer(raw, strict=True)
        self.assertTrue(coverage.check(norm, slots=1024)["ok"])
        got_norm = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
        np.testing.assert_allclose(got_norm, ref, rtol=0, atol=1e-12)

        # Also verify direct scaled-score output updates graph.outputs cleanly when folded.
        class DirectScaledScore(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                return (q @ q.transpose(-2, -1)) * 0.5

        mod_dir = DirectScaledScore().eval().double()
        raw_dir = import_module_aten(mod_dir, (x1,), "direct_scale", validation_inputs=[(x2,)])
        norm_dir = normalize_transformer(raw_dir, strict=True)
        got_dir = _as_numpy(graph_forward(norm_dir, {norm_dir.inputs[0]: x1.numpy()})[norm_dir.outputs[0]])
        np.testing.assert_allclose(got_dir, mod_dir(x1).detach().numpy(), rtol=0, atol=1e-12)

    def test_pr4_p1_04_softmax_rejects_non_last_axis_and_all_masked_safe_rows(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        x1 = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
        x2 = torch.tensor([[[0.5], [-1.0]]], dtype=torch.float64)

        # 1) Non-last-axis softmax (dim=-2) must keep axis=2 in raw graph and be rejected by normalizer.
        class NonLastAxisSoftmax(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                return (torch.softmax(q @ q.transpose(-2, -1), dim=-2) @ q).transpose(1, 2).reshape(x.shape)

        mod_ax = NonLastAxisSoftmax().eval().double()
        raw_ax = import_module_aten(mod_ax, (x1,), "non_last_axis", validation_inputs=[(x2,)])
        got_raw_ax = _as_numpy(graph_forward(raw_ax, {raw_ax.inputs[0]: x1.numpy()})[raw_ax.outputs[0]])
        np.testing.assert_allclose(got_raw_ax, mod_ax(x1).detach().numpy(), rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            normalize_transformer(raw_ax, strict=True)
        non_strict_ax = normalize_transformer(raw_ax, strict=False)
        self.assertFalse(coverage.check(non_strict_ax, slots=1024)["ok"])

        # 2) All-masked safe softmax (all -inf bias in SDPA): raw PT-Graph matches PyTorch [0, 0],
        #    and normalizer rejects instead of silently dropping safe semantics into NaN.
        class AllMaskedSDPA(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                bias = torch.full((1, 1, x.shape[1], x.shape[1]), float("-inf"), dtype=x.dtype)
                return F.scaled_dot_product_attention(q, q, q, attn_mask=bias).transpose(1, 2).reshape(x.shape)

        mod_safe = AllMaskedSDPA().eval().double()
        ref_safe = mod_safe(x1).detach().numpy()
        np.testing.assert_allclose(ref_safe.reshape(-1), [0.0, 0.0], rtol=0, atol=1e-12)
        raw_safe = import_module_aten(mod_safe, (x1,), "all_masked_sdpa", validation_inputs=[(x2,)])
        got_raw_safe = _as_numpy(graph_forward(raw_safe, {raw_safe.inputs[0]: x1.numpy()})[raw_safe.outputs[0]])
        np.testing.assert_allclose(got_raw_safe, ref_safe, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            analyzer.reference_forward(raw_safe, {raw_safe.inputs[0]: x1.numpy()})[raw_safe.outputs[0]],
            ref_safe, rtol=0, atol=1e-12,
        )
        with self.assertRaises(ValueError):
            normalize_transformer(raw_safe, strict=True)
        non_strict_safe = normalize_transformer(raw_safe, strict=False)
        self.assertFalse(coverage.check(non_strict_safe, slots=1024)["ok"])

    def test_pr4_p2_03_mask_recognition_rejects_reopening_upper_triangle(self):
        import torch
        import torch.nn as nn

        class XnorMaskAttn(nn.Module):
            def forward(self, x, m):
                q = x.unsqueeze(1)
                s = q @ q.transpose(-2, -1)
                c = torch.tril(torch.ones((2, 2), dtype=torch.bool))
                keep = (m.bool().view(1, 1, 1, 2) == c.view(1, 1, 2, 2))
                bias = torch.where(keep, torch.zeros_like(s), torch.full_like(s, -1e9))
                return (torch.softmax(s + bias, dim=-1) @ q).transpose(1, 2).reshape(x.shape)

        mod = XnorMaskAttn().eval().double()
        x1 = torch.tensor([[[0.0], [2.0]]], dtype=torch.float64)
        m1 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        x2 = torch.tensor([[[1.0], [3.0]]], dtype=torch.float64)
        m2 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        ref = mod(x1, m1).detach().numpy()
        np.testing.assert_allclose(ref.reshape(-1), [1.0, 0.0], rtol=0, atol=1e-12)

        raw = import_module_aten(mod, (x1, m1), "xnor_mask", validation_inputs=[(x2, m2)])
        got_raw = _as_numpy(graph_forward(raw, {raw.inputs[0]: x1.numpy(), raw.inputs[1]: m1.numpy()})[raw.outputs[0]])
        np.testing.assert_allclose(got_raw, ref, rtol=0, atol=1e-12)

        with self.assertRaises(ValueError):
            normalize_transformer(raw, strict=True)
        non_strict = normalize_transformer(raw, strict=False)
        self.assertFalse(coverage.check(non_strict, slots=1024)["ok"])

    def test_pr4_r3_p1_01_score_view_transpose_and_negation(self):
        import torch
        import torch.nn as nn

        x1 = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
        x2 = torch.tensor([[[0.5], [-1.0]]], dtype=torch.float64)

        # 1) Transposed scores before softmax, transposed softmax before V, and transposed direct score output MUST be rejected.
        class TransposedPreSoftmax(nn.Module):
            def __init__(self):
                super().__init__()
                self.k = nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.k.weight.fill_(1.5)

            def forward(self, x):
                q = x.unsqueeze(1)
                k = self.k(x).unsqueeze(1)
                s = (q @ k.transpose(-2, -1)).transpose(-2, -1)
                return (torch.softmax(s, dim=-1) @ q).transpose(1, 2).reshape(x.shape)

        class TransposedPostSoftmax(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                p = torch.softmax(q @ q.transpose(-2, -1), dim=-1).transpose(-2, -1)
                return (p @ q).transpose(1, 2).reshape(x.shape)

        class TransposedDirectScore(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                return (q @ q.transpose(-2, -1)).transpose(-2, -1)

        for tag, mod_cls in (
            ("transposed_pre_sm", TransposedPreSoftmax),
            ("transposed_post_sm", TransposedPostSoftmax),
            ("transposed_direct", TransposedDirectScore),
        ):
            with self.subTest(case=tag):
                mod = mod_cls().eval().double()
                raw = import_module_aten(mod, (x1,), tag, validation_inputs=[(x2,)])
                np.testing.assert_allclose(
                    _as_numpy(graph_forward(raw, {raw.inputs[0]: x1.numpy()})[raw.outputs[0]]),
                    mod(x1).detach().numpy(), rtol=0, atol=1e-12,
                )
                with self.assertRaises(ValueError):
                    normalize_transformer(raw, strict=True)
                self.assertFalse(coverage.check(normalize_transformer(raw, strict=False), slots=1024)["ok"])

        # 2) Negated scores & negated softmax MUST preserve exact minus sign (not silently drop sign).
        class NegPreSoftmax(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                s = q @ q.transpose(-2, -1)
                return (torch.softmax(-s, dim=-1) @ q).transpose(1, 2).reshape(x.shape)

        class NegPostSoftmax(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                s = q @ q.transpose(-2, -1)
                return ((-torch.softmax(s, dim=-1)) @ q).transpose(1, 2).reshape(x.shape)

        class NegDirectScore(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                return -(q @ q.transpose(-2, -1))

        class NegScorePlusOne(nn.Module):
            def forward(self, x):
                q = x.unsqueeze(1)
                return (-(q @ q.transpose(-2, -1))) + 1.0

        for tag, mod_cls in (
            ("neg_pre_sm", NegPreSoftmax),
            ("neg_post_sm", NegPostSoftmax),
            ("neg_direct", NegDirectScore),
            ("neg_plus_one", NegScorePlusOne),
        ):
            with self.subTest(case=tag):
                mod = mod_cls().eval().double()
                ref = mod(x1).detach().numpy()
                raw = import_module_aten(mod, (x1,), tag, validation_inputs=[(x2,)])
                norm = normalize_transformer(raw, strict=True)
                self.assertTrue(coverage.check(norm, slots=1024)["ok"])
                got = _as_numpy(graph_forward(norm, {norm.inputs[0]: x1.numpy()})[norm.outputs[0]])
                np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)

    def test_pr4_r3_p2_01_gqa_scalar_mul_fast_path_rejects_nonfinite(self):
        import torch
        import torch.nn as nn

        for bad_val, tag in ((float("inf"), "gqa_inf"), (float("nan"), "gqa_nan")):
            with self.subTest(scalar=tag):
                class GqaBadScalar(nn.Module):
                    def __init__(self, scale):
                        super().__init__()
                        self.scale = scale
                        self.q = nn.Linear(16, 16, bias=False)
                        self.k = nn.Linear(16, 8, bias=False)
                        self.v = nn.Linear(16, 8, bias=False)

                    def forward(self, x):
                        b, l, _ = x.shape
                        q = self.q(x).view(b, l, 4, 4).transpose(1, 2)
                        k = self.k(x).view(b, l, 2, 4).transpose(1, 2).repeat_interleave(2, dim=1)
                        k = k * self.scale
                        v = self.v(x).view(b, l, 2, 4).transpose(1, 2).repeat_interleave(2, dim=1)
                        s = torch.matmul(q, k.transpose(-1, -2))
                        return (torch.softmax(s, dim=-1) @ v).transpose(1, 2).contiguous().view(b, l, 16)

                mod = GqaBadScalar(bad_val).eval().double()
                x1 = torch.randn(1, 4, 16, dtype=torch.float64)
                raw = import_module_aten(mod, (x1,), tag, validation_inputs=[(x1,)])
                with self.assertRaises(ValueError):
                    normalize_transformer(raw, strict=True)
                self.assertFalse(coverage.check(normalize_transformer(raw, strict=False), slots=16384)["ok"])


if __name__ == "__main__":
    unittest.main()
