"""Offline coverage through graph import, planning, lowering and full-slot replay."""
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from arranger import transformer_tensor
from arranger.analyzer import calibrate
from arranger.backends import MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.typecheck import check
from arranger.intake import coverage, graph_exec
from arranger.intake.aten_frontend import import_module_aten
from arranger.intake.graph import Graph, Node, TensorInfo
from arranger.intake.torch_frontend import IntakeError
from arranger.intake.transformer import normalize
from arranger.kernels import approx, poly
from arranger.kernels.layout import unpack_sequence
from arranger.lower import lower, pack_inputs
from arranger.planners import rule, transformer_rule as tr
from hefra_arranger_bridge.audit import audit_linear_only
from hefra_arranger_bridge.exporter import export_ptdsl_program
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, kernel_size=(4, 2), stride=(4, 2))
        self.cls = nn.Parameter(torch.randn(1, 1, 8))
        self.positions = nn.Parameter(torch.randn(1, 9, 8))
        self.norm = nn.LayerNorm(8, bias=False)

    def forward(self, x):
        tokens = self.projection(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        return self.norm(torch.cat((cls, tokens), dim=1) + self.positions)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def _attention(length, width, heads=1, keep="causal", masked=False):
    shape = (1, length, width)
    dims = (1, heads, length, length)
    tensors = {v: TensorInfo(v, shape if v in ("x", "y") else dims, "input" if v == "x" else "act")
               for v in ("x", "scores", "p", "y")}
    params = ["x"]
    if masked:
        tensors["mask"] = TensorInfo("mask", (1, length), "mask")
        params.append("mask")
    nodes = [
        Node("n0", "matmul", ["x", "x"], ["scores"],
             dict(transpose_b=True, heads=heads, kv_heads=heads, scale=.125), "QK"),
        Node("n1", "softmax", ["scores"] + params[1:], ["p"],
             dict(axis=-1, keep=keep, mask="mask" if masked else None), "causal"),
        Node("n2", "matmul", ["p", "x"], ["y"],
             dict(transpose_b=False, heads=heads, kv_heads=heads, scale=None), "PV"),
    ]
    graph = Graph("attend", nodes, tensors, {}, params, ["y"])
    graph.intake_stats = {"transformer_normalized": True}
    return graph


class RobustPlanning(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(763)
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)
        torch.manual_seed(67)

    def replay(self, graph, values, src, label):
        p = parse(src)
        ck = check(p, {k: v.shape for k, v in graph.weights.items()})
        self.assertTrue(ck.ok, ck.diags)
        inputs = [values[v.name] for v in p.params]
        packed = pack_inputs(p, inputs)
        mock = MockBackend(p.header.slots, batch=1)
        mock.bind(packed)
        _, (layout,) = lower(p, graph.weights, mock)
        expected = graph_exec.forward(graph, values)[graph.outputs[0]]
        exact = transformer_tensor.run(p, graph.weights, values, act_mode="exact")
        approx_tensor = transformer_tensor.run(p, graph.weights, values)
        self.assertTrue(all(np.isfinite(v).all() for v in (exact, expected, approx_tensor)))
        np.testing.assert_allclose(exact, expected, atol=1e-12, rtol=1e-12)
        tensor = unpack_sequence(mock.outputs, layout)
        np.testing.assert_allclose(tensor, approx_tensor, atol=1e-12, rtol=1e-12)
        with tempfile.TemporaryDirectory() as out:
            bundle = export_ptdsl_program(src, graph.weights, name=label, output_dir=out,
                    lazy_rescale=True, lazy_rescale_mode="linear_only", hoist_rotations=True,
                    input_bound=8., inline_const_bytes=True)
            report = audit_linear_only(bundle)
            self.assertEqual(report["broken"], 0)
            actual, _ = evaluate_exported_module(out, [v[0] for v in packed])
            np.testing.assert_array_equal(np.stack(actual), np.stack(mock.outputs)[:, 0, :])
        print(f"{label} exact={np.max(np.abs(exact-expected)):.3g} "
              f"approximation={np.max(np.abs(approx_tensor-expected)):.3g} "
              f"slot={np.max(np.abs(tensor-approx_tensor)):.3g} sim=0 broken=0")
        return layout

    def exercise(self, model, dims, label, *, slots=1024):
        model = model.eval().double()
        x = torch.randn(7, *dims, dtype=torch.float64)
        raw = import_module_aten(model, (x[:1],), label)
        graph = normalize(raw, strict=True)
        features = {graph.inputs[0]: x[:1].numpy()}
        ref = model(x[:1]).detach().numpy()
        errors = []
        for stage in (raw, graph):
            got = graph_exec.forward(stage, features)[stage.outputs[0]]
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
            errors.append(float(np.max(abs(np.asarray(got) - ref))))
        print(f"{label} raw={errors[0]:.3g} normalized={errors[1]:.3g}")
        self.assertTrue(coverage.check(graph, slots=slots)["ok"])
        cal = calibrate(graph, {graph.inputs[0]: x[1:].numpy()})
        src = tr.plan(graph, cal, slots=slots)
        layout = self.replay(graph, features, src, label)
        return graph, src, layout

    def test_vit_patch_projection_prefix_position_and_biasless_norm(self):
        g, src, _ = self.exercise(PatchEmbedding(), (3, 8, 8), "vit")
        self.assertEqual([n.op for n in g.nodes], ["patchify", "linear", "add", "add", "layernorm"])
        self.assertIn("patch=(4, 2)", src)
        self.assertIsNone(g.nodes[-1].attrs.get("bias"))
        self.assertTrue(coverage.check(g, slots=32)["ok"])
        with tempfile.TemporaryDirectory() as out:
            g.save(out)
            restored = Graph.load(out)
            cal = calibrate(restored, {g.inputs[0]: self.rng.normal(size=(4, 3, 8, 8))})
            self.assertIn("patch=(4, 2)", rule.plan(restored, cal, slots=1024))

    def test_quick_and_both_gelu_forms(self):
        for fn, model in (("quick_gelu", QuickGELU()), ("gelu", nn.GELU(approximate="none")),
                          ("gelu_tanh", nn.GELU(approximate="tanh"))):
            with self.subTest(fn=fn):
                graph, _, _ = self.exercise(model, (4, 8), fn)
                self.assertEqual([(n.op, n.attrs.get("fn")) for n in graph.nodes], [("act", fn)])

    def test_layernorm_without_bias(self):
        _, src, _ = self.exercise(nn.LayerNorm(8, bias=False), (4, 8), "no_bias")
        self.assertIn('w=W["weight"]', src)
        self.assertNotIn("bias", src.split("layernorm(")[1])
        _, src, _ = self.exercise(nn.LayerNorm(8, elementwise_affine=False), (4, 8), "no_affine")
        self.assertNotIn('w=W[', src)

    def test_wide_smooth_compositions_through_lowering(self):
        for label, activation in (("wide_gelu", nn.GELU()), ("wide_silu", nn.SiLU())):
            with self.subTest(label=label):
                proj = nn.Linear(8, 8, bias=False)
                with torch.no_grad():
                    proj.weight.mul_(12.)
                _, src, _ = self.exercise(nn.Sequential(proj, activation), (4, 8), label)
                self.assertIn('method="composite"', src)

    def test_unsupported_diagnostic(self):
        class Missing(nn.Module):
            def forward(self, x):
                return torch.sin(x)
        model = nn.Sequential(nn.Linear(8, 8), Missing())
        with self.assertRaises(IntakeError) as cm:
            import_module_aten(model, (torch.randn(1, 4, 8),), "missing")
        item = cm.exception.entries[0]
        self.assertEqual(item["aten_op"], "aten.sin.default")
        self.assertEqual(item["module_path"], "1")
        self.assertEqual(item["input_shapes"], [(1, 4, 8)])
        self.assertEqual(item["output_shape"], (1, 4, 8))

    def test_grouped_lengths_and_feature_chunks(self):
        for length, width, slots in ((16, 64, 1024), (64, 16, 1024), (16, 1032, 1024)):
            with self.subTest(length=length, width=width):
                model = nn.LayerNorm(width, bias=False) if width > slots else nn.Linear(width, width)
                _, src, layout = self.exercise(model, (length, width), f"groups_{length}_{width}", slots=slots)
                self.assertIn('layout="multi_token"', src)
                self.assertGreater(layout.token_groups, 1)
                if width > slots:
                    self.assertGreater(layout.feature_chunks, 1)

    def test_causal_attention_key_mask_and_unsupported_fallback(self):
        g = _attention(16, 64, masked=True)
        x = self.rng.normal(size=(4, 16, 64)) * .1
        mask = np.ones((4, 16))
        mask[:, 5] = 0.
        cal = calibrate(g, {"x": x[1:], "mask": mask[1:]})
        src = tr.plan(g, cal, slots=1024)
        self.assertIn('keep="causal"', src)
        self.assertIn('layout="multi_token"', src)
        self.replay(g, {"x": x[:1], "mask": mask[:1]}, src, "causal")
        # One group with no room to duplicate K/V must use TokenLayout.
        fallback = tr.plan(g, cal, slots=2048)
        self.assertIn('layout="token"', fallback)
        self.assertNotIn('layout="multi_token"', fallback)
        g = _attention(64, 32)
        x = self.rng.normal(size=(4, 64, 32)) * .1
        src = tr.plan(g, calibrate(g, {"x": x[1:]}), slots=1024)
        self.assertIn('layout="multi_token"', src)
        self.replay(g, {"x": x[:1]}, src, "causal64")
        for g in (_attention(64, 8), _attention(16, 8, heads=2),
                  _attention(16, 12, heads=2), _attention(16, 16, keep="unsupported")):
            self.assertFalse(tr._can_use_multi_token(g, g.tensors["x"].shape, 1024))

    def test_newton_and_wide_smooth_gate_guard_grids(self):
        report = tr.select_approximation("rsqrt", (.125, 160.))
        cfg = report["selected"]
        self.assertEqual(cfg["method"], "newton")
        self.assertIn(cfg["deg0"], (7, 15))
        self.assertEqual(report["fit_domain"], (.1, 192.))
        x = np.geomspace(.1, 192., 65537)
        y = approx.activation(None, x, dict(cfg, fn="rsqrt", domain=report["fit_domain"]))
        self.assertLessEqual(np.max(abs(1 - np.sqrt(x)*y)), 1e-3)
        for fn in ("gelu", "gelu_tanh", "silu"):
            cfg = dict(fn=fn, method="composite", degrees=poly.smooth_degrees(fn, 64.),
                       eps=None, domain=(-64., 64.))
            x = np.linspace(-76.8, 76.8, 65537)
            y = approx.activation(None, x, cfg)
            self.assertTrue(np.isfinite(y).all())
            self.assertLess(np.max(abs(y-poly.EXACT[fn](x))), 1e-3)

    def test_convolution_input_envelope_includes_folded_bn(self):
        model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.BatchNorm2d(2), nn.ReLU()).double().eval()
        example = torch.randn(1, 1, 4, 4, dtype=torch.double)
        g = import_module_aten(model, (example,), "conv")
        x = np.stack([np.full((1, 4, 4), v) for v in (-2., 3.)])
        cal = calibrate(g, {g.inputs[0]: x})
        src = rule.plan(g, cal, slots=1024, act_method="composite")
        act = next(o for o in parse(src).ops if o.kind == "act")
        peak = rule._input_conv_peak(g, g.nodes[-1].inputs[0], cal)
        self.assertEqual(act.attrs["method"], "composite")
        self.assertGreaterEqual(act.attrs["domain"][1], 1.2*peak)
        y = approx.activation(None, np.linspace(-peak, peak, 1025), act.attrs)
        self.assertTrue(np.isfinite(y).all())
        self.assertLessEqual(np.max(abs(y)), 1.1 * peak)


if __name__ == "__main__":
    unittest.main()
