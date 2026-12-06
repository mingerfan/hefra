"""Independent NumPy, exact rotation-set, and leveled execution checks for B1–B3."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from benchmarks.bsgs_conv_block import model as b1
from benchmarks.resnet20_stage import model as b2
from benchmarks.resnet20_staged import bsgs_ops as ops
from benchmarks.resnet20_staged.poly_act import eval_poly, recipe
from benchmarks.resnet20_staged.resnet20_arch import required_rotations, seeded_resnet20, synthetic_input
from benchmarks.resnet20_staged.run import PlainStageEngine, execute_staged


@dataclass(frozen=True)
class Level:
    depth: int = 0
    pending_rescale: bool = False


class LevelEngine:
    """Opaque symbolic handles; only test arity, rescale and depth semantics."""

    def __init__(self, slots, evaluator=eval_poly):
        self.slots = slots
        self.eval_poly = evaluator
        self.refresh_calls = []

    def add(self, a, b):
        assert a == b
        return a

    sub = add

    def mul(self, a, b):
        assert a == b and not a.pending_rescale
        return Level(a.depth, True)

    def square(self, a):
        return self.mul(a, a)

    def mul_plain(self, a, vec):
        assert vec.shape == (self.slots,)
        return self.square(a)

    def add_plain(self, a, vec):
        assert not a.pending_rescale and vec.shape == (self.slots,)
        return a

    def rotate(self, a, step):
        assert -self.slots // 2 <= step < self.slots // 2 and step != 0
        return a

    def rescale(self, a):
        assert a.pending_rescale
        return Level(a.depth + 1)

    def mod_drop(self, a, target_depth):
        assert a.depth < target_depth and not a.pending_rescale
        return Level(target_depth)

    def align_add(self, a, b):
        if a.depth < b.depth:
            a = self.mod_drop(a, b.depth)
        elif b.depth < a.depth:
            b = self.mod_drop(b, a.depth)
        return self.add(a, b)

    def poly_act(self, a, coeffs):
        return self.eval_poly(self, a, coeffs)

    def refresh_stage(self, ct, stage_name):
        assert not ct.pending_rescale
        self.refresh_calls.append((stage_name, ct.depth))
        return Level()


class PlainBenchmarks(unittest.TestCase):
    def close(self, a, b, delta=1e-11):
        self.assertLess(float(np.max(np.abs(a - b))), delta)

    def test_b1_small_and_full(self):
        for shape, slots in [((4, 8, 8), 256), ((16, 32, 32), 16384)]:
            with self.subTest(shape=shape):
                block, x, w, b = b1.seeded_fixture(shape, slots)
                engine = b1.PlaintextFheEngine(slots)
                layout = block.conv.layout
                y = []
                out = block(engine, layout.pack(x), y.append)
                expected = b1.conv2d(x, w, b, pad=1)
                self.close(layout.unpack(y[0]), expected)
                self.close(layout.unpack(out), x + block.act(expected))
                self.assertEqual(engine.rotation_steps, block.required_rotations())
                self.assertEqual(block(LevelEngine(slots, b1.eval_poly), Level()), Level(block.depth))

    def test_b2_two_leveled_basicblocks(self):
        for degree in (3, 7):
            with self.subTest(degree=degree):
                stage, x = b2.seeded_fixture(degree=degree)
                engine = b2.PlaintextFheEngine(stage.layout.slots)
                result = stage(engine, stage.layout.pack(x))
                self.close(stage.layout.unpack(result), stage.direct(x), 1e-10)
                self.assertEqual(engine.rotation_steps, stage.required_rotations())
                self.assertLessEqual(stage.depth, 16)
                checker = LevelEngine(stage.layout.slots, b2.eval_poly)
                self.assertEqual(stage(checker, Level()), Level(stage.depth))
                self.assertEqual(checker.refresh_calls, [])
        net = seeded_resnet20()
        for (pair, block) in zip(stage.weights, net.stages[0], strict=False):
            for (w, b), conv in zip(pair, (block.conv1, block.conv2), strict=True):
                np.testing.assert_array_equal(w, conv.weights)
                np.testing.assert_array_equal(b, conv.bias)

    def test_b3_all_layers_and_host_refresh(self):
        model = seeded_resnet20()
        self.assertEqual(tuple(map(len, model.stages)), (3, 3, 3))
        x = synthetic_input(8)
        for slots, degree in ((16384, 3), (32768, 7)):
            with self.subTest(slots=slots, degree=degree):
                act = recipe(degree=degree)
                segments = model.compile(slots, act)
                self.assertEqual([s.output.shape for s in segments],
                                 [(16, 32, 32)] * 2 + [(32, 16, 16)] * 2 + [(64, 8, 8)] * 2 + [(10,)])
                engine = PlainStageEngine(slots)
                expected = {}
                logits = model.direct(x, act, expected.__setitem__)
                seen = set()

                def check(name, layout, vec):
                    self.assertNotIn(name, seen)
                    seen.add(name)
                    self.close(layout.unpack(vec), expected[name], 1e-10)
                    self.assertTrue(np.all(vec[layout.size:] == 0), name)
                    self.assertLessEqual(float(np.max(np.abs(vec))), 1, name)

                value = execute_staged(engine, segments, segments[0].input.pack(x), trace=check)
                self.close(logits, segments[-1].output.unpack(value), 1e-10)
                self.assertEqual(seen, set(expected))
                self.assertEqual(sum(".conv" in n for n in seen), 19)
                self.assertEqual(sum(n.endswith(".projection") for n in seen), 2)
                self.assertEqual(engine.rotation_steps, required_rotations(segments))
                for segment in segments:
                    self.assertLessEqual(segment.depth, 16)
                    self.assertEqual(segment(LevelEngine(slots), Level()), Level(segment.depth))
                checker = LevelEngine(slots)
                self.assertEqual(execute_staged(checker, segments, Level()), Level(segments[-1].depth))
                self.assertEqual(checker.refresh_calls, [(n.name, p.depth) for p, n in zip(segments, segments[1:])])

    def test_conv_padding_stride_and_output_tiling(self):
        rng = np.random.default_rng(150)
        for shape, channels, kernel, stride, pad in [
            ((3, 7, 11), 5, 3, 1, 1), ((3, 7, 11), 5, 3, 1, 0),
            ((4, 9, 10), 5, 3, 2, 1), ((4, 9, 10), 5, 3, 2, 0),
            ((9, 10, 10), 16, 3, 2, 1), ((9, 10, 10), 16, 1, 2, 0),
            ((1, 7, 1), 2, 1, 2, 0), ((2, 1, 1), 3, 3, 1, 1),
        ]:
            with self.subTest(shape=shape, kernel=kernel, stride=stride, pad=pad):
                x = rng.normal(size=shape)
                w = rng.normal(size=(channels, shape[0], kernel, kernel))
                b = rng.normal(size=channels)
                engine = ops.PlaintextFheEngine(1024)
                layout = ops.Layout(shape, engine.slots)
                plan = ops.packed_conv2d(layout, w, b, stride=stride, pad=pad)
                a = layout.pack(x)
                a[layout.size:] = 999  # Padding and neighboring channels must not bleed.
                out = plan(engine, a)
                self.close(plan.output.unpack(out), ops.conv2d(x, w, b, stride=stride, pad=pad))
                self.assertTrue(np.all(out[plan.output.size:] == 0))
                self.assertEqual(engine.rotation_steps, plan.required_rotations())
                self.assertEqual(plan(LevelEngine(engine.slots), Level()), Level(plan.depth))

    def test_avgpool_and_fc(self):
        rng = np.random.default_rng(33)
        for shape, slots in (((16, 8, 8), 1024), ((11, 3, 7), 256), ((3, 1, 1), 8)):
            with self.subTest(shape=shape):
                x = rng.normal(size=shape)
                w = rng.normal(size=(8, shape[0]))
                b = rng.normal(size=8)
                engine = ops.PlaintextFheEngine(slots)
                pool = ops.packed_avgpool(ops.Layout(shape, slots))
                fc = ops.packed_fc(pool.output, w, b)
                a = pool(engine, pool.input.pack(x))
                out = fc(engine, a)
                self.close(pool.output.unpack(a), x.mean(axis=(1, 2)))
                self.close(fc.output.unpack(out), w @ x.mean(axis=(1, 2)) + b)
                self.assertEqual(engine.rotation_steps, pool.required_rotations() | fc.required_rotations())

    def test_conv_bn_folding(self):
        rng = np.random.default_rng(40)
        x, w = rng.normal(size=(3, 7, 8)), rng.normal(size=(5, 3, 3, 3))
        gamma, beta, mean, bias = rng.normal(size=(4, 5))
        var = rng.uniform(0.1, 2, 5)
        eps = 1e-4
        for b in (None, bias):
            unfused = ops.conv2d(x, w, b, stride=2, pad=1)
            ref = (unfused - mean[:, None, None]) / np.sqrt(var[:, None, None] + eps)
            ref = ref * gamma[:, None, None] + beta[:, None, None]
            wf, bf = ops.fold_batch_norm(w, b, gamma, beta, mean, var, eps)
            self.close(ops.conv2d(x, wf, bf, stride=2, pad=1), ref)

    def test_poly_recipes(self):
        x = np.linspace(-1, 1, 16384)
        for kind, target in [("relu", np.maximum(0, x)), ("silu", x / (1 + np.exp(-x)))]:
            for degree in (3, 7):
                with self.subTest(kind=kind, degree=degree):
                    plan = recipe(kind, degree)
                    self.assertEqual(len(plan.coeffs), degree + 1)
                    self.assertEqual(plan.depth, 2 if degree == 3 else 3)
                    self.assertLessEqual(float(np.max(np.abs(plan(x) - target))), plan.eps)
                    self.close(ops.PlaintextFheEngine(x.size).poly_act(x, plan.coeffs), plan(x), 1e-14)
                    self.assertEqual(LevelEngine(x.size).poly_act(Level(), plan.coeffs), Level(plan.depth))

    def test_cli_plain(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("bsgs_conv_block", "resnet20_stage", "resnet20_staged"):
            with self.subTest(benchmark=name):
                script = root / "benchmarks" / name / "run.py"
                proc = subprocess.run([sys.executable, "-B", str(script), "--backend", "plain"],
                                      cwd=root, capture_output=True, text=True, timeout=20)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("max_abs_error=", proc.stdout)
                self.assertIn("rotation_keys=", proc.stdout)
