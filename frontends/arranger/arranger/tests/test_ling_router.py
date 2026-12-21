"""Ling-3.0-tiny regression cases on the Hefra export and its slot simulator."""

import unittest
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from arranger.kernels.ling_logits import ling_logits, pack_logits
from arranger.kernels.ling_router import (
    SLOTS,
    _patterns,
    ling_router,
    pack_scores,
    unpack_scores,
)
from hefra_arranger_bridge import HefraBackend, export_callable
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module

SLICE = Path(__file__).resolve().parents[2] / "results" / "ling_router" / "slice.npz"


def choose(x, k):
    mask = np.zeros_like(x)
    np.put_along_axis(mask, np.argsort(-x, kind="stable")[..., :k], 1, axis=-1)
    return mask


def reference(s, bias):
    u = (s + bias).reshape(2, 8, 16)
    first = choose(u, 2)
    groups = choose((first * u).sum(2), 4)
    eligible = np.where(groups[..., None] == 1, u, -np.inf)
    mask = choose(eligible.reshape(2, 128), 8)
    raw = mask * s
    return (
        mask,
        2.5 * raw / raw.sum(1, keepdims=True),
        first.reshape(2, 128),
        np.repeat(groups, 16, axis=1),
    )


class LingTests(unittest.TestCase):
    def replay(self, fn, inputs, depth, *, bound=1.0):
        def checked(b, *args):
            self.assertIsInstance(b, HefraBackend)
            return fn(b, *args)

        with TemporaryDirectory(prefix="ling-test-") as out:
            bundle = export_callable(
                checked,
                slots=SLOTS,
                n_inputs=len(inputs),
                name="ling",
                input_bound=bound,
                output_dir=out,
                lazy_rescale=True,
                lazy_rescale_mode="linear_only",
                single_output_split=False,
                hoist_rotations=False,
            )
            ys, traces = evaluate_exported_module(out, inputs)
            (rec,) = bundle.manifest["functions"]
            self.assertEqual(rec["max_depth"], depth)
            self.assertEqual(rec["bootstrap_count"], 0)
            self.assertTrue(rec["lazy_rescale"]["enabled"])
            self.assertEqual(rec["lazy_rescale"]["mode"], "linear_only")
            self.assertEqual(
                rec["lazy_rescale"]["rescale_roots"],
                traces["ling"]["ops"].get("rescale_next", 0),
            )
            for y in ys:
                np.testing.assert_allclose(
                    y.reshape(128, 256),
                    np.broadcast_to(y[:256], (128, 256)),
                    rtol=1e-11,
                    atol=1e-11,
                )
        return tuple(unpack_scores(y) for y in ys)

    def test_all_70_group_sets_once(self):
        sets = [
            tuple(sorted((int(j) + h) % 8 for j in row[:4]))
            for row in _patterns()
            for h in range(row[4])
        ]
        self.assertEqual(sorted(sets), list(combinations(range(8), 4)))

    def test_three_stages_including_carry_ties_and_wrap(self):
        # All-equal scores force deterministic tie breaking. The second token
        # has high groups at both ends and a larger excluded singleton.
        s = np.full((2, 128), 0.2)
        s[1] = 0.01
        for g in (0, 2, 5, 7):
            s[1, 16 * g + 15] = 0.71
            s[1, 16 * g + 1] = 0.41
        s[1, 63] = 0.95
        b = np.zeros(128)
        want = reference(s, b)
        self.assertFalse(want[0][1, 63])
        for layout, depth in [("expanded", 25), ("compact", 27), ("server", 34)]:
            with self.subTest(layout=layout):
                xs = pack_scores(s, None if layout == "server" else b, packing=layout)
                got = self.replay(
                    partial(
                        ling_router,
                        packing=layout,
                        diagnostics=True,
                        server_bias=b if layout == "server" else None,
                    ),
                    xs,
                    depth,
                )
                for x, y in zip(got, want, strict=True):
                    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)

    def test_real_server_bias_and_minimum_margins(self):
        with np.load(SLICE) as data:
            b = data["bias"]
            for i in (2, 4, 6):
                s = data["s"][i : i + 2]
                got = self.replay(
                    partial(ling_router, server_bias=b, diagnostics=True),
                    pack_scores(s),
                    34,
                )
                for x, y in zip(got, reference(s, b), strict=True):
                    np.testing.assert_allclose(x, y, atol=3e-7, rtol=0)
                np.testing.assert_array_equal(got[0], data["g"][i : i + 2] > 0)

    def test_real_logits_no_postprocessing(self):
        with np.load(SLICE) as data:
            z, g = data["logits"][:2], data["g"][:2]
            for single in (True, False):
                xs = pack_logits(z, diagonal=single, affine=not single)
                fn = partial(
                    ling_logits, bias=data["bias"], affine=not single, fine=not single
                )
                mask, y = self.replay(fn, xs, 34, bound=11.5 if single else 1.0)
                np.testing.assert_array_equal(mask > 0.5, g > 0)
                np.testing.assert_allclose(y, 2.5 * g, atol=0.001, rtol=0)

    def test_invalid_inputs(self):
        s = np.full((2, 128), 0.5)
        with self.assertRaises(ValueError):
            pack_scores(s, np.zeros(128))
        with self.assertRaises(ValueError):
            pack_scores(s, bits=23)
        with self.assertRaises(ValueError):
            pack_logits(s, diagonal=True, affine=True)
        for x in (s[:1], s * np.nan, s * 25):
            with self.assertRaises(ValueError):
                pack_scores(x)
            with self.assertRaises(ValueError):
                pack_logits(x)


if __name__ == "__main__":
    unittest.main()
