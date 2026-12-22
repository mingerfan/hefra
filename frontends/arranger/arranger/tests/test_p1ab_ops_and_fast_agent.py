"""Synthetic CPU tests for the flat PT-DSL path and offline Agent loop."""

import ast
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from arranger.analyzer import calibrate, reference_forward
from arranger.backends import BackendError, MockBackend
from arranger.cost import PROFILES
from arranger.dsl.errors import PTDSLError
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.dsl.typecheck import check
from arranger.export.transformer_package import points
from arranger.fast_pipeline import FastBatchedMockBackend, TemplateWarmStartCache, select_extremal_indices
from arranger.intake import Graph, TensorInfo, import_module
from arranger.kernels.layout import KernelError
from arranger.kernels.poly import EXACT
from arranger.lower import LoweringError, decode_outputs, lower, pack_inputs
from arranger.models.info import ModelInfo
from arranger.param_search import search_crypto_params
from arranger.planners import agent_tools, rule
from arranger.planners.agent import run_agent
from arranger.tensor_sim import run_tensor
from hefra_arranger_bridge.exporter import export_ptdsl_program
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


class PolyReg(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.fc1 = nn.Linear(32, hidden)
        self.fc2 = nn.Linear(hidden, 8)

    def forward(self, x):
        h = self.fc1(x)
        return self.fc2(h*h + 0.5*h)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_gate = nn.Linear(32, 16)
        self.w_up = nn.Linear(32, 16)
        self.w_down = nn.Linear(16, 8)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x))*self.w_up(x))


class PreLN(nn.Module):
    def __init__(self, rms=False):
        super().__init__()
        self.fc1 = nn.Linear(32, 32)
        self.ln = (nn.RMSNorm if rms else nn.LayerNorm)(32, eps=1e-5)
        self.fc2 = nn.Linear(32, 8)
        with torch.no_grad():
            self.ln.weight.copy_(torch.linspace(0.8, 1.2, 32))
            if not rms:
                self.ln.bias.copy_(torch.linspace(0.2, -0.1, 32))

    def forward(self, x):
        return self.fc2(F.gelu(self.ln(self.fc1(x)+x)))


class PublicOperands(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("factor", torch.linspace(0.5, 1.5, width))

    def forward(self, x):
        return (self.factor-x)*(x*self.factor) - (0.5-x) + 0.125


def _graph(model, shape=(1, 32)):
    return import_module(model.eval().double(), (torch.zeros(shape, dtype=torch.float64),),
                         type(model).__name__, frontend="aten")


def _weights(graph):
    return {k: v.shape for k, v in graph.weights.items()}


class _Samples:
    def __init__(self, graph, rng):
        self.graph = graph
        self.data = {part: rng.uniform(-1., 1., (n, 32)) for part, n in (("heldout", 32), ("confirm", 12))}
        self.reads = []

    def get(self, split, n=None):
        self.reads.append(split)
        inputs = {self.graph.inputs[0]: self.data[split][:n]}
        labels = reference_forward(self.graph, inputs)[self.graph.outputs[0]].argmax(axis=1)
        return inputs, labels


def _context(model, seed=41, version="r8-v4"):
    graph = _graph(model)
    rng = np.random.default_rng(seed)
    key = graph.inputs[0]
    stats = calibrate(graph, {key: rng.uniform(-1.8, 1.8, (96, 32))})
    info = ModelInfo(source={}, graph=graph, input_handling={}, inputs=[dict(name=key, shape=(1, 32))],
                     sequence=None, task="classification", metric="classification",
                     threshold={"acc_drop_pp": 0.5}, split={"kind": "synthetic"})
    ctx = agent_tools.build_context(info, stats, n_val=32, samples=_Samples(graph, rng))
    ctx.prompt_version, ctx.slots = version, 1024
    return ctx, rule.plan(graph, stats, slots=ctx.slots, deg=15)


class _Client:
    def __init__(self, source):
        self.calls, self.source = 0, source

    def chat(self, messages, **kwargs):
        self.calls += 1
        return dict(content=json.dumps(dict(program=self.source)), usage={}, seconds=0.0)


def _single_pass(source):
    """Replay the forward eligibility scan and one reverse pass from Stage 1."""
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    ops, uses, pre, roots = [], defaultdict(list), set(), set()
    linear = {"add", "sub", "neg", "rotate", "conjugate"}
    for stmt in fn.body:
        if isinstance(stmt, ast.Return):
            for ref in ast.walk(stmt.value):
                if isinstance(ref, ast.Name):
                    uses[ref.id].append(("return", None))
            continue
        out = stmt.targets[0].id
        op = stmt.value.func.attr
        args = [v.id for v in stmt.value.args if isinstance(v, ast.Name)]
        ops.append((op, out, args))
        for arg in args:
            uses[arg].append((op, out))
        if op == "rescale_next":
            roots.add(args[0])
        if op in ("mul_plain", "relin") or op in linear and all(v in pre for v in args):
            pre.add(out)
    marked = roots.copy()
    for op, out, args in reversed(ops):
        if op in linear and out in marked and out in pre and all(
                kind == "rescale_next" or user in marked for v in args for kind, user in uses[v]):
            marked.update(args)
    broken = sum(out in marked and op in linear and not all(v in marked for v in args)
                 for op, out, args in ops)
    broken += len(marked-pre)
    broken += sum(kind != "rescale_next" and user not in marked for v in marked for kind, user in uses[v])
    leaves = sum(op == "mul_plain" and out in marked for op, out, _ in ops)
    return len(roots), leaves, broken


class Phase1AB(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(20)
        rng = np.random.default_rng(1203)
        self.cal = rng.uniform(-1.5, 1.5, (64, 32))
        self.x = rng.uniform(-1.5, 1.5, (6, 32))

    def _export(self, model, name):
        graph = _graph(model)
        limits = calibrate(graph, {graph.inputs[0]: self.cal}, batch=13)
        source = rule.plan(graph, limits)
        checked = check(parse(source), _weights(graph), graph=graph)
        self.assertTrue(checked.ok, checked.diags)
        search = search_crypto_params(source, graph.weights, require_128bit=True)
        selected = search["selected"]
        self.assertIsNotNone(selected, search["candidates"])
        self.assertTrue(selected["feasible"] and selected["budget_ok"])
        program = parse(search["selected_source"])
        self.assertEqual(program.header.crypto_profile, selected["crypto_profile"])
        self.assertTrue(check(parse(print_program(program)), _weights(graph)).ok)
        bundle = export_ptdsl_program(search["selected_source"], graph.weights, name=name,
                                      output_dir=self.enterContext(TemporaryDirectory()),
                                      lazy_rescale=True, lazy_rescale_mode="linear_only")
        fn, = bundle.manifest["functions"]
        self.assertEqual(fn["lazy_rescale"]["mode"], "linear_only")
        self.assertTrue(fn["lazy_rescale"]["enabled"])
        self.assertEqual(fn["max_depth"], selected["max_depth"])
        return program, bundle, graph, limits

    def _compare(self, model, name):
        program, bundle, graph, limits = self._export(model, name)
        with torch.no_grad():
            expected = model(torch.from_numpy(self.x)).numpy()
        reference = reference_forward(graph, {graph.inputs[0]: self.x})
        np.testing.assert_allclose(reference[graph.outputs[0]], expected, atol=1e-12, rtol=1e-12)
        packed = pack_inputs(program, [self.x])
        for mode in ("exact", "program"):
            backend = FastBatchedMockBackend(program.header.slots, batch=len(self.x))
            backend.bind(packed)
            _, layouts = lower(program, graph.weights, backend, act_mode=mode)
            actual = decode_outputs(backend.outputs, layouts)[0]
            tensor = run_tensor(program, graph.weights, self.x, act_mode=mode, cache=False)
            np.testing.assert_allclose(tensor, actual, atol=1e-12, rtol=1e-12)
            diff = float(np.max(np.abs(expected-actual)))
            if mode == "exact":
                self.assertLessEqual(diff, 1e-11)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
                exact = diff
            else:
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        sim_error = 0.
        for i in range(len(self.x)):
            sim, _ = evaluate_exported_module(bundle.root, [v[i] for v in packed])
            for got, want in zip(sim, backend.outputs, strict=True):
                sim_error = max(sim_error, float(np.max(np.abs(got-want[i]))))
                np.testing.assert_allclose(got, want[i], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(decode_outputs(sim, layouts)[0], expected[i], atol=1e-5, rtol=1e-4)
        self.assertLessEqual(sim_error, 1e-11)
        fn, = bundle.manifest["functions"]
        lazy = fn["lazy_rescale"]
        print(f"{name} {program.header.crypto_profile} depth={fn['max_depth']} "
              f"roots={lazy['rescale_roots']} deferred={lazy['deferred_mul_plain_count']} "
              f"skipped={lazy['skipped_poly_trees']} exact={exact:.3e} approx={diff:.3e} sim={sim_error:.3e}")
        return program, graph, limits

    def test_t1_input_calibration_and_hardswish_gelu_tanh(self):
        for name, model in (("silu", nn.SiLU()), ("sigmoid", nn.Sigmoid()),
                            ("hardswish", nn.Hardswish()), ("gelu_tanh", nn.GELU(approximate="tanh"))):
            with self.subTest(name=name):
                program, graph, stats = self._compare(model, name)
                self.assertEqual(program.ops[-1].attrs["fn"], name)
                row = stats[graph.inputs[0]]
                self.assertEqual(row["count"], self.cal.size)
                self.assertEqual((row["min"], row["max"], row["absmax"]),
                                 (self.cal.min(), self.cal.max(), np.abs(self.cal).max()))
                self.assertGreater(row["p999"], 0)
                wide = np.linspace(-6, 6, 65)
                np.testing.assert_allclose(EXACT[name](wide), model(torch.from_numpy(wide)).numpy(),
                                           atol=1e-12, rtol=1e-12)
        inputs = dict(x0=self.cal, attention_mask=self.cal > 0, ids=self.cal.astype(int))
        graph = Graph("inputs", [], {k: TensorInfo(k, (1, 32), "input") for k in inputs},
                      {}, list(inputs), ["x0"])
        self.assertEqual(set(calibrate(graph, inputs)), {"x0"})
        inputs["attention_mask"] = inputs["attention_mask"].astype(float)
        self.assertEqual(set(calibrate(graph, inputs)), {"x0"})

    def test_t2_poly_reg_and_swiglu_mul_sub_end_to_end(self):
        for name, model in (("PolyReg", PolyReg()), ("SwiGLU", SwiGLU()), ("Sub", PublicOperands(32))):
            with self.subTest(name=name):
                program, graph, _ = self._compare(model, name)
                checked = check(program, _weights(graph))
                self.assertEqual(checked.elementwise_depths[program.outputs[0]], 2 if name == "Sub" else 1)
                self.assertIn("mul", {op.kind for op in program.ops})
                if name == "Sub":
                    self.assertTrue(any(op.kind == "sub" and op.attrs.get("reverse") for op in program.ops))

    def test_t3_2d_layernorm_and_rmsnorm_flat_layout(self):
        for name, model in (("PreLN", PreLN()), ("RMSNorm", PreLN(True))):
            with self.subTest(name=name):
                program, graph, stats = self._compare(model, name)
                node, = [n for n in graph.nodes if n.op in ("layernorm", "rmsnorm")]
                norm, = [op for op in program.ops if op.kind == node.op]
                limits = stats[node.outputs[0]+"::rsqrt"]
                self.assertEqual(norm.attrs["rsqrt_domain"], (max(node.attrs["eps"], limits["min"]*0.85),
                                                             limits["max"]*1.25))

    def test_t4_agent_tools_fast_mock_exact_parity(self):
        ctx, _ = _context(SwiGLU())
        program = parse(rule.plan(ctx.graph, ctx.calibration))
        self.assertEqual(len(ctx.val_images), 32)
        slow = agent_tools._exact_check(program, ctx, fast_mock=False)
        self.assertTrue(slow["ok"])
        self.assertEqual(agent_tools._exact_check(program, ctx), slow)
        perturbed = ctx.val_exact_logits.copy()
        perturbed[0, 0] += 1e-10
        with patch.object(ctx, "val_exact_logits", perturbed):
            self.assertFalse(agent_tools._exact_check(program, ctx)["ok"])
        times = {True: [], False: []}
        results, outputs = {}, {}
        with patch.dict(PROFILES[ctx.profile], boot_abs_error=1e-7, boot_input_bound=10.0):
            for order in ((False, True), (True, False), (False, True)):
                for fast in order:
                    start = perf_counter()
                    results[fast] = agent_tools.validate(
                        program, ctx, engine="mock", fast_mock=fast, cache=False, boot_nodes=[0, 2, 7],
                        output_callback=lambda x: outputs.update({fast: x}))
                    times[fast].append(perf_counter()-start)
            screened = []
            combined = agent_tools.validate(program, ctx, boot_nodes=[0, 2, 7], two_stage_screen=True,
                                            output_callback=screened.append)
        self.assertGreater(results[True]["boot_input_max_abs"], 0)
        self.assertTrue(results[True]["feasible"])
        self.assertEqual(results[True], results[False])
        self.assertEqual(results[True], combined)
        diff = float(np.max(np.abs(outputs[False]-outputs[True])))
        self.assertLessEqual(diff, 1e-12)
        np.testing.assert_allclose(screened[0], outputs[False], atol=1e-12, rtol=0)
        clean = []
        agent_tools.validate(program, ctx, boot_nodes=[0, 2, 7], output_callback=clean.append)
        self.assertGreater(float(np.max(np.abs(clean[0]-outputs[True]))), 0)
        old, new = median(times[False]), median(times[True])
        print(f"validate n=32 slots={program.header.slots} median(3) slow={old:.6f}s fast={new:.6f}s "
              f"speedup={old/new:.2f}x max_diff={diff:.3e}")
        self.assertGreaterEqual(old/new, 2.0)
        slots = []
        for cls in (MockBackend, FastBatchedMockBackend):
            b = cls(program.header.slots, batch=4, watch=[0, 2, 7], noise=(1e-7, 20261022))
            b.bind(pack_inputs(program, [ctx.val_images[:4]]))
            lower(program, ctx.weights, b)
            slots.append(b.outputs[0])
            self.assertEqual(set(b.watch_max), {0, 2, 7})
            b.release_batch()
            b = cls(1024, batch=1)
            with self.assertRaises(BackendError):
                b.bind([np.full((1, 1024), np.nan)])
            b.bind([np.full((1, 1024), 1e300)])
            x = b.input(0)
            with self.assertRaises(BackendError):
                _ = x*x
            b.release_batch()
        np.testing.assert_allclose(*slots, atol=1e-12, rtol=0)

    def test_t5_two_stage_validate_early_reject_and_full_parity(self):
        ctx, source = _context(SwiGLU())
        program = parse(source)
        selected = select_extremal_indices(ctx.val_images, k=8)
        bad = parse(source)
        act, = [op for op in bad.ops if op.kind == "act"]
        act.attrs["domain"] = (-0.1, 0.1)
        processed = []

        def tracked(p, weights, b, **kwargs):
            processed.extend(b._bound[0][:, :32].copy())
            return lower(p, weights, b, **kwargs)

        def validate(p, **options):
            return agent_tools.validate(p, ctx, boot_nodes=[0], cache=False, **options)

        with patch.object(agent_tools, "lower", tracked):
            early = validate(bad, two_stage_screen=True, screen_k=8)
            self.assertFalse(early["feasible"])
            self.assertEqual(early["screen_rejected"], "max_u")
            self.assertGreater(early["max_u"], 1)
            self.assertEqual(early["images_done"], len(selected))
            self.assertLessEqual(len(processed), 8)
            np.testing.assert_array_equal(processed, ctx.val_images[selected])
            processed.clear()
            merged = []
            got = validate(program, two_stage_screen=True, output_callback=merged.append)
            expected_order = selected+[i for i in range(32) if i not in selected]
            np.testing.assert_array_equal(processed, ctx.val_images[expected_order])
        baseline = []
        full = validate(program, output_callback=baseline.append)
        self.assertTrue(got["feasible"])
        self.assertEqual(got, full)
        np.testing.assert_array_equal(merged[0], baseline[0])
        self.assertEqual(validate(bad, two_stage_screen=True, stop_on_divergence=False)["images_done"], 32)
        with patch.dict(PROFILES[ctx.profile], boot_input_bound=0.1):
            self.assertEqual(validate(program, two_stage_screen=True)["screen_rejected"], "boot_input_bound")
        prefix = source.split("    return")[0]
        overflow = parse(prefix+f"    huge = mul({program.outputs[0]}, scalar=1e300)\n"
                         "    bad = mul(huge, huge)\n    return bad\n")
        divergent = validate(overflow, two_stage_screen=True)
        self.assertTrue(divergent["diverged"])
        self.assertEqual(divergent["images_done"], len(selected))
        inverted = parse(prefix+f"    y = mul({program.outputs[0]}, scalar=-1)\n    return y\n")
        self.assertEqual(validate(inverted, two_stage_screen=True)["screen_rejected"], "classification")
        tensor_outputs = []
        tensor = agent_tools.validate(program, ctx, engine="tensor", two_stage_screen=True,
                                      output_callback=tensor_outputs.append)
        self.assertEqual(tensor, agent_tools.validate(program, ctx, engine="tensor",
                                                      output_callback=tensor_outputs.append))
        np.testing.assert_array_equal(*tensor_outputs)
        print(f"screen rejected after {early['images_done']}/32, survivor {got['images_done']}/32 "
              f"agree={got['agree']} top1={got['top1']} max_u={got['max_u']:.6f}")

    def test_t6_run_agent_warm_start_cache_zero_llm_hit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for version in ("r8-v4", "r8-v8"):
            path = root/version/"cache.json"

            def run(model, tag, *, iters=1, early=True):
                ctx, source = _context(model, version=version)
                client = _Client(source)
                with redirect_stdout(StringIO()):
                    result = run_agent(ctx, client, trace_path=path.parent/tag/"trace.jsonl",
                                       tuner=False, numeric_lock=True, max_iters=iters,
                                       warm_start_cache=path if tag == "first" else TemplateWarmStartCache(path),
                                       warm_start_early_exit=early)
                self.assertEqual(client.calls, result["llm_calls"])
                if result["status"] == "feasible":
                    self.assertEqual(ctx.samples.reads, ["heldout", "confirm"])
                    self.assertTrue(result["confirm"]["evals"][-1]["passed"])
                    self.assertTrue(agent_tools._exact_check(parse(result["best_program"]), ctx)["ok"])
                return result

            with self.subTest(version=version):
                first = run(PolyReg(), "first")
                self.assertEqual((first["status"], first["warm_start_hit"], first["llm_calls"]),
                                 ("feasible", False, 1))
                self.assertTrue(path.is_file())
                for result in (run(PolyReg(), "early"), run(PolyReg(), "limit", iters=0, early=False)):
                    self.assertEqual((result["status"], result["origin"], result["llm_calls"]),
                                     ("feasible", "warm_start", 0))
                    self.assertTrue(result["warm_start_hit"])
                    self.assertEqual(result["confirm"]["selected"].origin, "warm_start")
                continued = run(PolyReg(), "continue", early=False)
                self.assertEqual(continued["llm_calls"], 1)
                self.assertIn("locked_ops", continued["history"][-1])
                for tag, model in (("structure", SwiGLU()), ("shape", PolyReg(12))):
                    missed = run(model, tag, iters=0)
                    self.assertFalse(missed["warm_start_hit"])
                    self.assertIsNone(missed["best_program"])
                    self.assertEqual(missed["llm_calls"], 0)
                self.assertTrue(run(PolyReg(), "after_miss")["warm_start_hit"])

    def test_t7_hefra_stage1_single_pass_lazy_prop_check(self):
        for name, model in (("SwiGLU", SwiGLU()), ("PolyReg", PolyReg()), ("PreLN", PreLN())):
            with self.subTest(name=name):
                _, bundle, _, _ = self._export(model, name)
                lazy = bundle.manifest["functions"][0]["lazy_rescale"]
                roots, leaves, broken = _single_pass(bundle.module_path.read_text())
                self.assertGreater(roots, 0)
                self.assertGreaterEqual(leaves, 2*roots)
                self.assertEqual(roots, lazy["rescale_roots"])
                self.assertEqual(leaves, lazy["deferred_mul_plain_count"])
                self.assertEqual(broken, 0)
                print(f"{name} one reverse pass roots={roots} deferred={leaves} broken={broken}")
        # A returned product is also a consumer, so this tree must fail.
        self.assertGreater(_single_pass("""
def bad(x):
    a = fhe.mul_plain(x, w)
    b = fhe.mul_plain(x, u)
    c = fhe.add(a, b)
    y = fhe.rescale_next(c)
    return y, a
""")[-1], 0)

    def test_t8_binary_layouts_constants_and_diagnostics(self):
        rng = np.random.default_rng(31)
        for shape in ((1, 23), (1, 579), (1, 3, 8, 8), (1, 17, 8, 8)):
            with self.subTest(shape=shape):
                layout = "flat" if len(shape) == 2 else "mux"
                data = rng.uniform(-1, 1, (3, *shape[1:]))
                w = rng.uniform(0.1, 1., (shape[1],)+(1,)*(len(shape)-2))
                program = parse(f'''@fhe.program(slots=1024)
def binary(x: Cipher[{", ".join(map(str, shape))}]):
    a = pack(x, layout="{layout}")
    b = mul(a, W["w"])
    c = sub(a, b)
    d = mul(a, c)
    e = scale(d, s=0.25)
    f = sub(e, scalar=1, reverse=True)
    return f
''')
                weights = {"w": w}
                checked = check(program, {"w": w.shape})
                self.assertTrue(checked.ok, checked.diags)
                self.assertEqual([checked.elementwise_depths[k] for k in "abcdef"], [0, 1, 1, 2, 3, 3])
                b = FastBatchedMockBackend(1024, batch=len(data))
                b.bind(pack_inputs(program, [data]))
                _, layouts = lower(program, weights, b)
                expected = 1-0.25*data*(data-data*w)
                np.testing.assert_allclose(decode_outputs(b.outputs, layouts)[0], expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(run_tensor(program, weights, data), expected, rtol=1e-12, atol=1e-12)
        invalid = '''@fhe.program(slots=1024)
def mismatch(x: Cipher[1, 32], y: Cipher[1, 31]):
    a = pack(x, layout="flat")
    b = pack(y, layout="flat")
    c = mul(a, b)
    return c
'''
        for op in ("sub", "mul"):
            program = parse(invalid.replace("mul(", op+"("))
            self.assertFalse(check(program, {}).ok)
            b = FastBatchedMockBackend(1024, batch=1)
            b.bind(pack_inputs(program, [self.x[:1], self.x[:1, :-1]]))
            with self.assertRaises(LoweringError) as caught:
                lower(program, {}, b)
            self.assertIsInstance(caught.exception.__cause__, KernelError)
        with self.assertRaises(PTDSLError):
            parse(invalid.replace("mul(a, b)", "mul(a, b, scalar=0.5)"))
        with self.assertRaises(PTDSLError):
            parse(invalid.replace("mul(a, b)", "mul(a, scalar=1e999)"))

    def test_t9_flat_norm_padding_and_frozen_coefficients(self):
        features = 23
        x = self.x[:, :features]
        for model, method in ((nn.LayerNorm(features), "cheb"),
                              (nn.RMSNorm(features, elementwise_affine=False), "remez")):
            with self.subTest(method=method):
                graph = _graph(model, (1, features))
                stats = calibrate(graph, {graph.inputs[0]: self.cal[:, :features]})
                source = rule.plan(graph, stats, slots=1024, deg=23)
                program = parse(source.replace('rsqrt_method="cheb"', f'rsqrt_method="{method}"'))
                frozen = points(program)
                self.assertEqual(list(frozen), [program.outputs[0]+"::rsqrt"])
                packed = pack_inputs(program, [x])
                packed[0][:, features:] = 1234.0
                for mode in ("exact", "program"):
                    b = FastBatchedMockBackend(1024, batch=len(x))
                    b.bind(packed)
                    with (patch("arranger.kernels.poly.cheb_fit", side_effect=AssertionError("unexpected fit")),
                          patch("arranger.kernels.approx.fitted_coefficients", side_effect=AssertionError("unexpected fit"))):
                        _, layouts = lower(program, graph.weights, b, act_mode=mode, frozen_approximations=frozen)
                    actual = decode_outputs(b.outputs, layouts)[0]
                    with torch.no_grad():
                        expected = model(torch.from_numpy(x)).numpy()
                    tol = (1e-12, 1e-12) if mode == "exact" else (1e-5, 1e-4)
                    np.testing.assert_allclose(actual, expected, atol=tol[0], rtol=tol[1])
                    np.testing.assert_array_equal(b.outputs[0][:, features:], 0.)
                b = FastBatchedMockBackend(1024, batch=len(x))
                b.bind(packed)
                with self.assertRaisesRegex(LoweringError, "Missing frozen"):
                    lower(program, graph.weights, b, frozen_approximations={})
                self.assertFalse(check(parse(source.replace("1, 23]", "1, 513]")), _weights(graph)).ok)

    def test_t10_warm_tuning_and_confirmation_guard(self):
        from arranger.planners import tuner

        root = Path(self.enterContext(TemporaryDirectory()))
        cache = TemplateWarmStartCache(root/"cache.json")
        ctx, source = _context(SwiGLU(), version="r8-v8")
        client = _Client(source)

        def run(name, tune=False):
            with redirect_stdout(StringIO()):
                return run_agent(ctx, client, max_iters=1, tuner=tune, trace_path=root/name/"trace.jsonl",
                                 warm_start_cache=cache, warm_start_early_exit=True)

        self.assertEqual(run("cold")["status"], "feasible")
        with patch.object(tuner, "validate", wraps=tuner.validate) as validation:
            tuned = run("warm", tune=True)
        self.assertTrue(any(c.kwargs.get("two_stage_screen") for c in validation.call_args_list))
        self.assertTrue(tuned["warm_start_hit"])
        self.assertEqual((tuned["llm_calls"], client.calls), (0, 1))
        self.assertEqual(tuned["status"], "feasible")
        self.assertEqual(tuned["origin"], "warm_start")
        self.assertGreater(tuned["history"][0]["tuned"]["coarse_evals"], 0)
        self.assertTrue(tuned["confirm"]["evals"][-1]["passed"])
        # Keep held-out data unchanged. Only the independent confirmation
        # split leaves the domain, so it must prevent a cache write.
        ctx.samples.data["confirm"] *= 20
        with patch.object(cache, "put", wraps=cache.put) as put:
            failed = run("reject")
            self.assertTrue(failed["warm_start_hit"])
            self.assertEqual(failed["status"], "confirm_failed")
            self.assertIsNone(failed["best_program"])
            put.assert_not_called()
