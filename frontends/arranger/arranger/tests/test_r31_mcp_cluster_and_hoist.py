"""R31 tests: Standard MCP Server, O(1) isomorphic template clustering, and Hefra QKV hoisted fusion."""

import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from arranger.dsl.ir import WeightRef
from arranger.dsl.parser import parse
from arranger.dsl.typecheck import check
from arranger.mcp_server import ArrangerMCPServer
from arranger.template_cluster import (
    BlockSpec,
    block_structural_signature,
    cluster_isomorphic_blocks,
    plan_with_template_clusters,
    rebind_program_weights,
)


class R31McpClusterHoistTests(unittest.TestCase):
    def test_t1_mcp_server_jsonrpc_handshake_catalog_typecheck_and_sandbox(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = ArrangerMCPServer(allowed_roots=[root])

            # 1. initialize + notification + tools/list via stdio stream
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "arranger_crypto_catalog", "arguments": {"profile_name": "poseidon_q43_dnum4_real"}},
                },
            ]
            in_stream = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
            out_stream = io.StringIO()
            rc = server.serve_stdio(in_stream, out_stream)
            self.assertEqual(rc, 0)
            resps = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(resps), 3)  # notification produces no reply
            self.assertEqual(resps[0]["result"]["serverInfo"]["name"], "arranger-fhe-dsl-mcp")
            tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "arranger_crypto_catalog",
                    "arranger_intake_model",
                    "arranger_typecheck_dsl",
                    "arranger_param_search",
                    "arranger_run_tuner",
                    "arranger_freeze_and_export",
                    "arranger_plan_hetero",
                },
            )
            audit = resps[2]["result"]["structuredContent"]["audit"]
            self.assertTrue(audit["budget_ok"])
            self.assertEqual(audit["peak_dnum"], 4)
            self.assertAlmostEqual(audit["max_log2_pq"], 1777.307, delta=0.01)

            # 2. Typecheck hard-rejects research_not_met profile
            bad_src = (
                '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp", '
                'crypto_profile="poseidon_q50_p25_research")\n'
                'def m(x: Cipher[1, 16]):\n'
                '    x = pack(x, layout="flat")\n'
                '    y = linear(x, w=W["w"], b=W["b"], algo="diag")\n'
                '    return y\n'
            )
            tc_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "arranger_typecheck_dsl",
                        "arguments": {"program": bad_src, "weight_shapes": {"w": [8, 16], "b": [8]}},
                    },
                }
            )
            self.assertFalse(tc_resp["result"]["isError"])
            tc_data = tc_resp["result"]["structuredContent"]
            self.assertFalse(tc_data["ok"])
            self.assertTrue(any(d["code"] == "E_SECURITY_BUDGET" for d in tc_data["diagnostics"]))

            # 3. Param search + freeze_and_export inside workspace root
            weights_path = root / "w.npz"
            rng = np.random.default_rng(1)
            np.savez(weights_path, w=rng.normal(0, 0.2, (8, 16)), b=np.zeros(8))
            clean_src = bad_src.replace(', crypto_profile="poseidon_q50_p25_research"', "")
            ps_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "arranger_param_search",
                        "arguments": {"program": clean_src, "weights_npz": str(weights_path)},
                    },
                }
            )
            ps_data = ps_resp["result"]["structuredContent"]
            self.assertEqual(ps_data["selected"]["crypto_profile"], "hefra_n14_single_128bit")

            exp_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "arranger_freeze_and_export",
                        "arguments": {
                            "program": ps_data["selected_source"],
                            "weights_npz": str(weights_path),
                            "output_dir": str(root / "exported"),
                            "name": "mcp_demo",
                            "export_hefra": True,
                        },
                    },
                }
            )
            self.assertFalse(exp_resp["result"]["isError"])
            exp_data = exp_resp["result"]["structuredContent"]
            self.assertTrue(exp_data["ok"])
            self.assertTrue((root / "exported" / "frozen_program.ptdsl").is_file())
            self.assertTrue((root / "exported" / "crypto_audit.json").is_file())
            self.assertIsNotNone(exp_data["hefra_export"])
            self.assertTrue(exp_data["hefra_export"]["exported"])
            manifest_path = Path(exp_data["hefra_export"]["bundle_dir"]) / "layout_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "hefra-arranger-bridge-v1")

            # 3b. Requested export_hefra=True must error if the bridge import fails (never silent None).
            from unittest.mock import patch
            with patch.dict(sys.modules, {"hefra_arranger_bridge.exporter": None}):
                fail_resp = server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 61,
                        "method": "tools/call",
                        "params": {
                            "name": "arranger_freeze_and_export",
                            "arguments": {
                                "program": ps_data["selected_source"],
                                "weights_npz": str(weights_path),
                                "output_dir": str(root / "exported_fail"),
                                "name": "mcp_demo_fail",
                                "export_hefra": True,
                            },
                        },
                    }
                )
            self.assertTrue(fail_resp["result"]["isError"])

            # 4. Path outside allowed_roots is rejected
            esc_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "arranger_param_search",
                        "arguments": {"program": clean_src, "weights_npz": "/etc/passwd"},
                    },
                }
            )
            self.assertTrue(esc_resp["result"]["isError"])

    def test_t2_isomorphic_template_clustering_12_layers_o1_planning(self):
        # Simulate 12 isomorphic transformer FFN layers + 1 distinct classifier head (13 blocks -> 2 clusters).
        blocks = []
        ffn_ops = [
            ("linear", {"w": "w1", "b": "b1"}),
            ("act", {"fn": "gelu"}),
            ("linear", {"w": "w2", "b": "b2"}),
        ]
        ffn_shapes = {"w1": (64, 32), "b1": (64,), "w2": (32, 64), "b2": (32,)}
        ffn_sig = block_structural_signature(ffn_ops, ffn_shapes, input_shapes=[(1, 32)])
        for layer in range(12):
            prefix = f"layer{layer}"
            wmap = {
                "w1": f"{prefix}.w1",
                "b1": f"{prefix}.b1",
                "w2": f"{prefix}.w2",
                "b2": f"{prefix}.b2",
            }
            wshapes = {
                wmap["w1"]: (64, 32),
                wmap["b1"]: (64,),
                wmap["w2"]: (32, 64),
                wmap["b2"]: (32,),
            }
            # Layer 7 has a wider activation range that should trigger automatic domain widening.
            cal = {"gelu_in": {"min": -6.5 if layer == 7 else -2.0, "max": 6.2 if layer == 7 else 2.1}}
            blocks.append(BlockSpec(f"bert_l{layer}_ffn", ffn_sig, wmap, wshapes, cal))

        head_ops = [("linear", {"w": "hw", "b": "hb"})]
        head_shapes = {"hw": (2, 32), "hb": (2,)}
        head_sig = block_structural_signature(head_ops, head_shapes, input_shapes=[(1, 32)])
        blocks.append(
            BlockSpec(
                "bert_head",
                head_sig,
                {"hw": "cls.weight", "hb": "cls.bias"},
                {"cls.weight": (2, 32), "cls.bias": (2,)},
                None,
            )
        )

        clusters = cluster_isomorphic_blocks(blocks)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(clusters[0]["member_count"], 12)
        self.assertEqual(clusters[0]["rebind_count"], 11)

        synth_calls = []

        def fake_llm_synth(rep: BlockSpec) -> str:
            synth_calls.append(rep.block_id)
            time.sleep(0.02)  # represent non-trivial LLM/tuner synthesis latency
            if rep.block_id.endswith("_ffn"):
                return (
                    '@fhe.program(slots=16384, refresh="compiler", placement="depth-dp", crypto_profile="hefra_n15_single_128bit")\n'
                    f'def {rep.block_id}(x: Cipher[1, 32]):\n'
                    '    x = pack(x, layout="flat")\n'
                    f'    h = linear(x, w=W["{rep.weight_map["w1"]}"], b=W["{rep.weight_map["b1"]}"], algo="diag")\n'
                    '    h = act(h, fn="gelu", method="cheb", deg=15, domain=(-3.0, 3.0))\n'
                    f'    y = linear(h, w=W["{rep.weight_map["w2"]}"], b=W["{rep.weight_map["b2"]}"], algo="diag")\n'
                    '    return y\n'
                )
            return (
                '@fhe.program(slots=8192, refresh="compiler", placement="depth-dp", crypto_profile="hefra_n14_single_128bit")\n'
                f'def {rep.block_id}(x: Cipher[1, 32]):\n'
                '    x = pack(x, layout="flat")\n'
                f'    y = linear(x, w=W["{rep.weight_map["hw"]}"], b=W["{rep.weight_map["hb"]}"], algo="diag")\n'
                '    return y\n'
            )

        report = plan_with_template_clusters(blocks, fake_llm_synth)
        self.assertEqual(report["total_blocks"], 13)
        self.assertEqual(report["total_clusters"], 2)
        self.assertEqual(report["representative_syntheses"], 2)
        self.assertEqual(report["zero_llm_rebinds"], 11)
        self.assertEqual(report["widened_members"], 1)
        self.assertEqual(synth_calls, ["bert_l0_ffn", "bert_head"])
        self.assertGreater(report["planning_speedup"], 2.0)

        # Verify layer 7 was widened and layer 11 kept template domain with rebound weights.
        p7 = parse(report["programs"]["bert_l7_ffn"])
        p11 = parse(report["programs"]["bert_l11_ffn"])
        act7 = next(op for op in p7.ops if op.kind == "act")
        act11 = next(op for op in p11.ops if op.kind == "act")
        self.assertLess(act7.attrs["domain"][0], -6.5)
        self.assertGreater(act7.attrs["domain"][1], 6.2)
        self.assertEqual(act11.attrs["domain"], (-3.0, 3.0))
        self.assertIn('W["layer11.w1"]', report["programs"]["bert_l11_ffn"])

    def test_t2b_shared_representative_weight_splitting_refuses_silent_overwrite(self):
        """When representative shares w1=w2=shared but member uses w1=A, w2=B, never overwrite A with B."""
        ops = [("linear", {"w": "w1"}), ("linear", {"w": "w2"})]
        sig = block_structural_signature(ops, {"w1": (8, 8), "w2": (8, 8)}, input_shapes=[(1, 8)])
        rep = BlockSpec(
            block_id="blk_rep",
            signature=sig,
            weight_map={"w1": "shared", "w2": "shared"},
            weight_shapes={"shared": (8, 8)},
        )
        mem = BlockSpec(
            block_id="blk_mem",
            signature=sig,
            weight_map={"w1": "A", "w2": "B"},
            weight_shapes={"A": (8, 8), "B": (8, 8)},
        )

        synth_calls = []

        def synth(spec: BlockSpec) -> str:
            synth_calls.append(spec.block_id)
            return (
                '@fhe.program(slots=8192, refresh="compiler", placement="depth-dp", crypto_profile="hefra_n14_single_128bit")\n'
                f'def {spec.block_id}(x: Cipher[1, 8]):\n'
                '    h = pack(x, layout="flat")\n'
                f'    h = linear(h, w=W["{spec.weight_map["w1"]}"], algo="diag")\n'
                f'    y = linear(h, w=W["{spec.weight_map["w2"]}"], algo="diag")\n'
                '    return y\n'
            )

        with self.assertRaises(ValueError):
            rebind_program_weights(synth(rep), rep.weight_map, mem.weight_map)

        synth_calls.clear()
        report = plan_with_template_clusters([rep, mem], synth)
        self.assertEqual(report["representative_syntheses"], 2)
        self.assertEqual(report["zero_llm_rebinds"], 0)
        self.assertEqual(synth_calls, ["blk_rep", "blk_mem"])
        self.assertEqual(report["clusters"][0]["members"][1]["mode"], "synthesized_sharing_mismatch")

        mem_prog = parse(report["programs"]["blk_mem"])
        used_weights = [
            op.attrs["w"].name
            for op in mem_prog.ops
            if op.kind == "linear" and isinstance(op.attrs.get("w"), WeightRef)
        ]
        self.assertEqual(used_weights, ["A", "B"])

    def test_t3_hefra_qkv_hoisted_rotation_fusion_exact_parity_and_reduction(self):
        hefra_root = Path(__file__).resolve().parents[2]
        self.assertTrue((hefra_root / "hefra_arranger_bridge").is_dir())
        if str(hefra_root) not in sys.path:
            sys.path.insert(0, str(hefra_root))
        from hefra_arranger_bridge.exporter import export_ptdsl_program
        from hefra_arranger_bridge.sim_hefra import evaluate_exported_module
        from arranger.lower import pack_inputs

        rng = np.random.default_rng(123)
        weights = {
            "q.w": rng.normal(0, 0.15, (64, 64)),
            "q.b": rng.normal(0, 0.05, (64,)),
            "k.w": rng.normal(0, 0.15, (64, 64)),
            "k.b": rng.normal(0, 0.05, (64,)),
            "v.w": rng.normal(0, 0.15, (64, 64)),
            "v.b": rng.normal(0, 0.05, (64,)),
        }
        src = (
            '@fhe.program(slots=8192, refresh="compiler", placement="depth-dp", crypto_profile="hefra_n14_single_128bit")\n'
            'def qkv_block(x: Cipher[1, 64]):\n'
            '    h = pack(x, layout="flat")\n'
            '    q = linear(h, w=W["q.w"], b=W["q.b"], algo="bsgs")\n'
            '    k = linear(h, w=W["k.w"], b=W["k.b"], algo="bsgs")\n'
            '    v = linear(h, w=W["v.w"], b=W["v.b"], algo="bsgs")\n'
            '    return q, k, v\n'
        )
        x_in = rng.normal(0, 0.5, (1, 64)).astype(np.float64)
        packed = pack_inputs(parse(src), [x_in])[0].reshape(-1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_unfused = export_ptdsl_program(src, weights, output_dir=root / "u", name="qkv_u", lazy_rescale=True, hoist_rotations=False)
            b_hoisted = export_ptdsl_program(src, weights, output_dir=root / "h", name="qkv_h", lazy_rescale=True, hoist_rotations=True)

            rot_u = (root / "u" / "qkv_u.py").read_text().count("fhe.rotate(")
            rot_h = (root / "h" / "qkv_h.py").read_text().count("fhe.rotate(")
            saved = b_hoisted.manifest["functions"][0]["rotation_hoisting"]["hoisted_rotations_saved"]
            self.assertGreater(saved, 0)
            self.assertEqual(rot_u - rot_h, saved)

            out_u, _ = evaluate_exported_module(root / "u", [packed])
            out_h, _ = evaluate_exported_module(root / "h", [packed])
            self.assertEqual(len(out_u), 3)
            max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(out_u, out_h))
            self.assertEqual(max_diff, 0.0)

    def test_t1b_mcp_allow_research_crypto_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            ArrangerMCPServer(allow_research_crypto="false")  # type: ignore[arg-type]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = ArrangerMCPServer(allowed_roots=[root])
            weights_path = root / "w.npz"
            rng = np.random.default_rng(7)
            np.savez(weights_path, w=rng.normal(0, 0.2, (8, 16)), b=np.zeros(8))
            research_src = (
                '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp", '
                'crypto_profile="poseidon_q50_p25_research")\n'
                'def m(x: Cipher[1, 16]):\n'
                '    x = pack(x, layout="flat")\n'
                '    y = linear(x, w=W["w"], b=W["b"], algo="diag")\n'
                '    return y\n'
            )

            # Non-bool values must return isError=True (never truthy-coerced to bypass 128-bit gate).
            for bad in ("false", "true", 1, 0, None):
                with self.subTest(allow_research_crypto=bad):
                    tc_bad = server.handle_request({
                        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
                        "params": {
                            "name": "arranger_typecheck_dsl",
                            "arguments": {
                                "program": research_src,
                                "weight_shapes": {"w": [8, 16], "b": [8]},
                                "allow_research_crypto": bad,
                            },
                        },
                    })
                    self.assertTrue(tc_bad["result"]["isError"])

                    fe_bad = server.handle_request({
                        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                        "params": {
                            "name": "arranger_freeze_and_export",
                            "arguments": {
                                "program": research_src,
                                "weights_npz": str(weights_path),
                                "output_dir": str(root / "out_bad"),
                                "name": "bad",
                                "export_hefra": False,
                                "allow_research_crypto": bad,
                            },
                        },
                    })
                    self.assertTrue(fe_bad["result"]["isError"])

            # Explicit False rejects with E_SECURITY_BUDGET; explicit True passes typecheck.
            tc_false = server.handle_request({
                "jsonrpc": "2.0", "id": 12, "method": "tools/call",
                "params": {
                    "name": "arranger_typecheck_dsl",
                    "arguments": {
                        "program": research_src,
                        "weight_shapes": {"w": [8, 16], "b": [8]},
                        "allow_research_crypto": False,
                    },
                },
            })
            self.assertFalse(tc_false["result"]["isError"])
            self.assertFalse(tc_false["result"]["structuredContent"]["ok"])

            tc_true = server.handle_request({
                "jsonrpc": "2.0", "id": 13, "method": "tools/call",
                "params": {
                    "name": "arranger_typecheck_dsl",
                    "arguments": {
                        "program": research_src,
                        "weight_shapes": {"w": [8, 16], "b": [8]},
                        "allow_research_crypto": True,
                    },
                },
            })
            self.assertFalse(tc_true["result"]["isError"])
            self.assertTrue(tc_true["result"]["structuredContent"]["ok"])


if __name__ == "__main__":
    unittest.main()
