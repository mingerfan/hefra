"""Offline Phase 2B acceptance against the serialized Hefra artifacts and MCP wire format."""

from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arranger.crypto_params import audit_crypto_profile, estimate_crypto_adjusted_cost, get_crypto_profile
from arranger.dsl.parser import parse
from arranger.hetero_frontend import ObliviousTreeSpec, compile_hetero_to_hefra
from arranger.kernels.layout import layout_from_record
from arranger.kernels.ling_router import pack_scores
from arranger.lower import decode_outputs, pack_inputs
from arranger.mcp_server import ArrangerMCPServer
from hefra_arranger_bridge import evaluate_exported_module
from hefra_arranger_bridge.audit import single_pass
from hefra_arranger_bridge.runner import _load_inputs
from scripts import run_phase1c_batch_export as baseline
from scripts import run_phase2b_n15_speedup_export as n15


class Phase2B(unittest.TestCase):
    def test_t1_crypto_catalog_128bit_calibrated_depths_and_budgets(self):
        for tier, depth, budget, bits in (
            ("n14_single", 5, 438, 435), ("n15_single", 14, 881, 840),
            ("n16_single", 34, 1770, 1740), ("n16_dual", 28, 1770, 1763),
        ):
            with self.subTest(tier=tier):
                spec = get_crypto_profile(f"hefra_{tier}_128bit")
                audit = audit_crypto_profile(spec)
                self.assertFalse(spec.supports_boot)
                self.assertEqual(spec.security_tier, "128bit_ternary")
                self.assertEqual((spec.max_mult_depth, spec.usable_levels, spec.max_total_depth),
                                 (depth, depth, depth + 1))
                self.assertTrue(audit["budget_ok"])
                self.assertEqual(audit["violation_count"], 0)
                self.assertEqual(audit["budget_bits"], budget)
                self.assertAlmostEqual(audit["max_log2_pq"], bits, places=4)
                self.assertLess(audit["max_log2_pq"], budget)
                dual = tier.endswith("dual")
                q = [27] * (3 + 2 * (depth + 1)) if dual else [55] + [45] * (depth + 1)
                self.assertEqual([p.bit_length() for p in spec.q_primes], q)
                self.assertEqual([p.bit_length() for p in spec.p_pool], [29] * 4 if dual else [55] * 2)
                cost = estimate_crypto_adjusted_cost({"max_depth": depth}, spec)
                self.assertTrue(cost["feasible_for_depth"])
                self.assertEqual(cost["active_q"], len(q))
                self.assertFalse(estimate_crypto_adjusted_cost({"max_depth": depth + 1}, spec)["feasible_for_depth"])
        self.assertEqual(get_crypto_profile("hefra_q43_p11_boot_real").budget_bits, 1782)

    def _reopen(self, root):
        layout = json.loads((root / "layout_manifest.json").read_text())
        fn, = layout["functions"]
        audit = single_pass((root / layout["module_file"]).read_text())
        self.assertEqual(audit["broken"], 0)
        self.assertEqual(audit["max_depth"], fn["max_depth"])
        self.assertEqual(fn["bootstrap_count"], 0)
        self.assertEqual(fn["lazy_rescale"]["mode"], "linear_only")
        self.assertTrue(fn["lazy_rescale"]["enabled"])
        self.assertEqual(audit["roots"], fn["lazy_rescale"]["rescale_roots"])
        self.assertEqual(audit["deferred"], fn["lazy_rescale"]["deferred_mul_plain_count"])
        self.assertEqual(len(list((root / "weights").glob("*.f64"))), layout["total_const_files"])
        self.assertTrue((root / "inputs.npz").is_file())
        xs = _load_inputs(root, layout["slots"], layout["total_inputs"], seed=0)
        for vec in xs:
            self.assertEqual(vec.shape, (layout["slots"],))
            self.assertEqual(vec.dtype, np.float64)
            self.assertTrue(np.isfinite(vec).all())
        return layout, xs

    def test_t2_hetero_frontend_unified_dispatch_all_4_families(self):
        spec = ObliviousTreeSpec(feature_indices=[[0, 1]], thresholds=[[4, 2]],
                                 leaf_weights=[[1, 2, 3, 4]], base=-0.5, bits=3)
        x = np.array([[0, 4], [4, 7], [7, 0]])
        split = dict(feature=0, threshold=4, left=2, right=-1)
        tree = dict(trees=[split, dict(split, default_left=False, left=5,
                                      right=dict(feature=1, threshold=6, left=7, right=9))], bits=3)
        edges = ([0, 0, 2], [1, 1, 0], [1.5, -0.5, 2.0])
        with np.load(Path(__file__).resolve().parents[2] / "results/ling_router/slice.npz",
                     allow_pickle=False) as data:
            scores, bias, logits = data["s"][:2], data["bias"], data["logits"][:2]
        ling = (128, 8, "ling_3_0_tiny")
        cases = [
            ("tree", "oblivious", dict(model=spec, inputs=x)),
            ("tree", "gbdt", dict(model=tree, X_int=x, missing_mask=[[1, 0], [0, 0], [0, 0]], fused_extract=True)),
            ("ssm", "affine", dict(model=dict(length=8, state_dim=2), a=np.ones((8, 2)), u=np.ones((8, 2)))),
            ("kda", "decode", dict(length=1, state_dim=128)),
            ("kda", "prefill", dict(length=32)),
            ("gnn", "public", dict(adj_sparse=edges, x=x)),
            ("gnn", "single", dict(adj=np.eye(3), x=x)),
            ("gnn", "batch8", dict(batch_graphs=8)),
            ("moe_router", "rank_sum", dict(model=(8, 2, "rank_sum"), inputs=[1, 1, 0, 0, 0, 0, 0, 0])),
            ("moe_router", "rank_sum", dict(num_experts=64, k=8, layout="panel", catalog="dual")),
            ("moe_router", "ling_pack_c", dict(model=ling, scores=scores, bias=bias)),
            ("moe_router", "ling_pack_p", dict(model=ling, scores=scores, server_bias=bias)),
            ("moe_router", "ling_diag", dict(model=ling, logits=logits, bias=bias)),
        ]
        first_slots = {"oblivious": [1.5, 3.5, 2.5], "gbdt": [9, 8, 6], "affine": list(range(1, 9)),
                       "public": [4, 7, 0, 0, 0, 8], "single": [0, 4, 0, 0]}
        for kind, mode, args in cases:
            with self.subTest(kind=kind, mode=mode), TemporaryDirectory() as tmp:
                bundle = compile_hetero_to_hefra(kind, output_dir=tmp, **args)
                manifest, packed = self._reopen(bundle.root)
                self.assertEqual(manifest, bundle.manifest)
                meta = manifest["metadata"]
                self.assertEqual((meta["kind"], meta["mode"]), (kind, mode))
                self.assertTrue(meta["verified"] and meta["budget_ok"])
                self.assertEqual(meta["broken"], 0)
                self.assertLessEqual(meta["sim_hefra_max_abs_diff"], 1e-11)
                self.assertLessEqual(meta["max_depth"] + 1, meta["max_mult_depth"] + 1)
                self.assertEqual(meta["catalog"], args.get("catalog", "single"))
                self.assertEqual(meta["security_profile"], "128-bit-ternary")
                self.assertEqual(meta["encode_route"], "auto")
                n = 2 if kind == "kda" or mode.startswith("ling_") else 1
                self.assertEqual(manifest["total_outputs"], n)
                self.assertEqual(len(meta["per_output_max_abs"]), n)
                if mode in first_slots:
                    ys, _ = evaluate_exported_module(bundle.root, packed)
                    want = first_slots[mode]
                    np.testing.assert_allclose(ys[0][:len(want)], want, rtol=1e-12, atol=1e-12)
                if mode in ("ling_pack_p", "ling_diag"):
                    self.assertEqual((meta["max_depth"], meta["depth_with_extra"]), (34, 35))
                if mode == "ling_pack_p":
                    np.testing.assert_array_equal(packed[0], pack_scores(scores)[0])

        with TemporaryDirectory() as tmp:
            for kind, args in [
                ("tree", dict(model=spec, inputs=[8, 0])),
                ("gnn", dict(x=x, adj=np.triu(np.ones((3, 3))))),
                ("moe_router", dict(num_experts=8, k=2, logits=np.zeros(8))),
                ("moe_router", dict(model=ling, server_bias=bias, scores=scores, packing="compact")),
                ("moe_router", dict(model=(128, 8, "ling_diag"), extra_depth=2)),
            ]:
                with self.subTest(reject=kind), self.assertRaises(ValueError):
                    compile_hetero_to_hefra(kind, output_dir=tmp, **args)
            self.assertFalse(list(Path(tmp).iterdir()))

            def bad_padding(path, inputs):
                ys, trace = evaluate_exported_module(path, inputs)
                ys[0][-1] += 1e-7
                return ys, trace

            with (patch("hefra_arranger_bridge.audit.evaluate_exported_module", side_effect=bad_padding),
                  self.assertRaisesRegex(ValueError, "sim_hefra")):
                compile_hetero_to_hefra("ssm", length=8, state_dim=2, output_dir=tmp)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_t3_mcp_server_arranger_plan_hetero_tool(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        tool = "arranger_plan_hetero"
        valid = [
            (dict(kind="tree", depth=8, n_trees=128, n_features=16, fused_extract=True), 9, 65536),
            (dict(kind="ssm", length=128, state_dim=64), 8, 32768),
            (dict(kind="kda", length=32), 21, 65536),
            (dict(kind="gnn", batch_graphs=8), 4, 65536),
            (dict(kind="gnn", mode="public", n_nodes=4, features=2, offsets=[1, -1]), 1, 16384),
            (dict(kind="moe_router", num_experts=64, k=8), 27, 65536),
            (dict(kind="moe_router", num_experts=128, k=8, mode="ling_diag"), 34, 65536),
        ]
        invalid = [
            {}, dict(kind="ssm", length=True, state_dim=1), dict(kind="kda", length=31),
            dict(kind="tree", n_features=4, depth=14, n_trees=3),
            dict(kind="gnn", batch_graphs=2), dict(kind="gnn", extra_depth=0),
            dict(kind="gnn", crypto_profile="poseidon_q50_p25_research"),
            dict(kind="gnn", output_dir=str(root / "forbidden")), dict(kind="gnn", model_path="../x"),
            dict(kind="gnn", code="pass"), dict(kind="gnn", mode="public", n_nodes=3, offsets=[3]),
            dict(kind="gnn", mode="public", offsets=[0, 0]), dict(kind="moe_router", num_experts=8, k=9),
            dict(kind="moe_router", num_experts=128, k=8, mode="ling_pack_p", catalog="dual"),
        ]
        requests = [dict(jsonrpc="2.0", id=0, method="tools/list")]
        for args in [a for a, _, _ in valid] + invalid:
            requests.append(dict(jsonrpc="2.0", id=len(requests), method="tools/call",
                                 params=dict(name=tool, arguments=args)))
        server = ArrangerMCPServer(allowed_roots=[root])
        stdin = StringIO("".join(json.dumps(r) + "\n" for r in requests))
        stdout = StringIO()
        with (patch("arranger.hetero_frontend.export_callable", side_effect=AssertionError("export")),
              patch("numpy.load", side_effect=AssertionError("data access"))):
            self.assertEqual(server.serve_stdio(stdin, stdout), 0)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r["id"] for r in replies], list(range(len(requests))))
        self.assertTrue(all(r["jsonrpc"] == "2.0" for r in replies))
        definition, = (t for t in replies[0]["result"]["tools"] if t["name"] == tool)
        self.assertFalse(definition["inputSchema"]["additionalProperties"])
        for i, (args, depth, ring) in enumerate(valid, 1):
            with self.subTest(args=args):
                result = replies[i]["result"]
                self.assertFalse(result["isError"], result)
                report = result["structuredContent"]
                self.assertEqual(report, json.loads(result["content"][0]["text"]))
                self.assertEqual((report["max_depth"], report["ring_degree"]), (depth, ring))
                self.assertEqual(report["depth_with_extra"], depth + 1)
                self.assertLessEqual(depth + 1, report["max_total_depth"])
                self.assertTrue(report["budget_ok"])
                self.assertLess(report["max_log2_pq"], report["budget_bits"])
                self.assertEqual(report["crypto_profile"], f"hefra_n{ring.bit_length()-1}_single_128bit")
                for key in ("cc", "cp", "rotations"):
                    self.assertGreaterEqual(report[key], 0)
                if args["kind"] == "kda":
                    self.assertEqual((report["cc"], report["cp"], report["rotations"]), (485, 673, 2687))
        for reply in replies[len(valid)+1:]:
            self.assertTrue(reply["result"]["isError"], reply)
        self.assertFalse(list(root.iterdir()))

    def test_t4_n15_unlocked_models_export_and_parity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        cases = {c.name: c for c in baseline.cases()}
        with (patch.object(baseline, "cases", return_value=cases.values()),
              patch("arranger.llm.MultiModelLLMClient", side_effect=AssertionError("live client"))):
            n15.run_suite(root)
        summary = json.loads((root / "p2b_n15_offline_summary.json").read_text())
        batch = json.loads((root / "bundles/a800_batch_manifest.json").read_text())
        depths = {"c01_swiglu_ffn": 11, "c02_geglu_ffn": 11, "c06_mobilenet_dw_hardswish": 11,
                  "c08_bert_l0_ffn_geglu_slice": 12}
        self.assertEqual((summary["api_calls"], summary["count"]), (0, 4))
        self.assertEqual(set(summary["models"]), set(depths))
        self.assertEqual([entry["name"] for entry in batch], list(depths))
        for entry in batch:
            name = entry["name"]
            with self.subTest(model=name):
                path = root / "bundles" / name
                manifest, inputs = self._reopen(path)
                row = summary["models"][name]
                for key, value in entry.items():
                    self.assertEqual(manifest["metadata"][key], value)
                    self.assertEqual(row[key], value)
                self.assertEqual(entry["crypto_profile"], "hefra_n15_single_128bit")
                self.assertLess(entry["max_log2_pq"], entry["budget_bits"])
                self.assertEqual((entry["security_profile"], entry["encode_route"]), ("128-bit-ternary", "auto"))
                self.assertEqual((manifest["ring_degree"], manifest["slots"]), (32768, 16384))
                self.assertEqual((entry["max_depth"], entry["extra_depth"]), (depths[name], 1))
                self.assertEqual(manifest["functions"][0]["max_depth"], depths[name])
                self.assertEqual((entry["max_mult_depth"], entry["max_total_depth"]), (14, 15))
                self.assertEqual((row["broken"], row["audit"]["broken"], row["boots_pred"]), (0, 0, 0))
                self.assertLessEqual(row["sim_hefra_max_abs_diff"], 1e-11)
                self.assertEqual((row["sim_samples"], row["exact_agreement_pct"], row["approx_agreement_pct"]),
                                 (8, 100, 100))
                case = cases[name]
                packed = pack_inputs(parse(row["program"]), [case.confirm[:1]])
                for got, want in zip(inputs, packed, strict=True):
                    np.testing.assert_array_equal(got, want[0])
                ys, _ = evaluate_exported_module(path, inputs)
                output, = decode_outputs(ys, [layout_from_record(manifest["output_layout"])])
                with torch.no_grad():
                    ref = case.model(torch.from_numpy(case.confirm[:1])).numpy()[0]
                np.testing.assert_allclose(output, ref, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
