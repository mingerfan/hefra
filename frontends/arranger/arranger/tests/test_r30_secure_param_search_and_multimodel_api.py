"""R30 tests: 128-bit Q43 dnum=4 catalog, TypeCheck guard, param search, and multi-model provider."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from arranger.analyzer import calibrate
from arranger.cost import POSEIDON_GPU32768_S2C_Q43DNUM4_PROFILE, POSEIDON_GPU32768_S2C_Q43DNUM4_REAL_PROFILE, PROFILES
from arranger.crypto_params import (
    CRYPTO_CATALOG,
    Q43_P_POOL,
    Q43_PRIMES,
    audit_crypto_profile,
    catalog_prompt_summary,
    get_crypto_profile,
    level_special_primes,
)
from arranger.dsl.ir import canonical
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.dsl.typecheck import check
from arranger.export.gpu import PoseidonGpuProfile
from arranger.intake import import_module
from arranger.llm import LLMError, MultiModelLLMClient
from arranger.param_search import search_crypto_params
from arranger.planners.agent_tools import AgentContext, evaluate
from arranger.planners.prompts import build_system_prompt, initial_message


class _TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(2026)
        self.fc1 = nn.Linear(16, 8)
        self.fc2 = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def _make_tiny_mlp_context(*, crypto_catalog=True):
    model = _TinyMLP().float().eval()
    graph = import_module(model, (torch.zeros(1, 16),), "tiny_mlp", frontend="aten")
    rng = np.random.default_rng(42)
    cal_x = rng.normal(0.0, 0.7, size=(32, 16)).astype(np.float64)
    val_x = rng.normal(0.0, 0.7, size=(16, 16)).astype(np.float64)
    calibration = calibrate(graph, {graph.inputs[0]: cal_x})
    from arranger.analyzer import reference_forward, approximation_points, approximation_values

    full_vals = reference_forward(graph, {graph.inputs[0]: val_x}, keep=True)
    exact_logits = full_vals[graph.outputs[0]].copy()
    labels = exact_logits.argmax(axis=1)
    act_tensors = [name for _, name in approximation_points(graph)]
    probe_vals = reference_forward(graph, {graph.inputs[0]: val_x[:4]}, keep=True)
    probe_acts = [approximation_values(graph, probe_vals)[name].copy() for name in act_tensors]
    needed = {name: 1.15 for name in act_tensors}
    ctx = AgentContext(
        graph=graph,
        weights=graph.weights,
        calibration=calibration,
        weight_shapes={k: v.shape for k, v in graph.weights.items()},
        val_images=val_x,
        val_exact_logits=exact_logits,
        val_labels=labels,
        val_exact_top1=100.0,
        probe_images=val_x[:4],
        probe_act_inputs=probe_acts,
        needed_margin=needed,
        act_tensors=act_tensors,
        model_name="tiny_mlp",
        profile=POSEIDON_GPU32768_S2C_Q43DNUM4_REAL_PROFILE,
        val_split="synthetic_unit",
        val_inputs={graph.inputs[0]: val_x},
        crypto_catalog=crypto_catalog,
    )
    return ctx


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    last_request = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).last_request = {"path": self.path, "headers": dict(self.headers), "body": body}
        resp = {
            "id": "chatcmpl-local-test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({"ok": True, "echo": body["model"]})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        return


class R30CryptoAndMultiModelTests(unittest.TestCase):
    def test_t1_q43_dnum4_exact_lattice_budget_and_gpu_profile(self):
        spec = get_crypto_profile("poseidon_q43_dnum4_real")
        audit = audit_crypto_profile(spec)
        self.assertTrue(audit["budget_ok"])
        self.assertEqual(audit["peak_dnum"], 4)
        self.assertEqual(audit["single_digit_max_q"], 28)
        self.assertEqual(audit["budget_bits"], 1782.0)
        # Exact match with Poseidon origin/gpu-api@6157b3f6 KEY_BUDGET max_log2_pq=1777.307
        self.assertAlmostEqual(audit["max_log2_pq"], 1777.307, delta=0.01)
        self.assertEqual(audit["worst_active_q"], 28)
        self.assertEqual(audit["worst_p_count"], 28)

        # Verify level_special_primes borrows retired Q primes after P pool.
        borrowed = level_special_primes(Q43_PRIMES, Q43_P_POOL, 28, 28)
        self.assertEqual(len(borrowed), 28)
        self.assertEqual(borrowed[:22], Q43_P_POOL)
        self.assertEqual(borrowed[22:], Q43_PRIMES[28:34])

        # Legacy Q50/P25 research profile fails 128-bit lattice budget.
        research = audit_crypto_profile(get_crypto_profile("poseidon_q50_p25_research"))
        self.assertFalse(research["budget_ok"])
        self.assertGreater(research["max_log2_pq"], 2300.0)
        self.assertEqual(research["security_tier"], "research_not_met")

        # Compiler profile and GPU profile registry are loadable.
        self.assertIn(POSEIDON_GPU32768_S2C_Q43DNUM4_PROFILE, PROFILES)
        self.assertIn(POSEIDON_GPU32768_S2C_Q43DNUM4_REAL_PROFILE, PROFILES)
        gpu_prof = PoseidonGpuProfile("s2c_q43dnum4_real")
        self.assertEqual(len(gpu_prof.q_primes), 43)
        self.assertEqual(len(gpu_prof.p_primes), 11)

    def test_t2_dsl_header_and_typecheck_128bit_hard_guard(self):
        weights = {"fc1.weight": (8, 16), "fc1.bias": (8,), "fc2.weight": (4, 8), "fc2.bias": (4,)}
        base = (
            '@fhe.program(slots=8192, refresh="compiler", placement="depth-dp")\n'
            'def net(x: Cipher[1, 16]):\n'
            '    x = pack(x, layout="flat")\n'
            '    h = linear(x, w=W["fc1.weight"], b=W["fc1.bias"], algo="diag")\n'
            '    h = act(h, fn="relu", method="cheb", deg=7, domain=(-3.0, 3.0))\n'
            '    y = linear(h, w=W["fc2.weight"], b=W["fc2.bias"], algo="diag")\n'
            '    return y\n'
        )
        # Backward compatibility: no crypto_profile key emitted when unspecified.
        p_plain = parse(base)
        self.assertIsNone(p_plain.header.crypto_profile)
        self.assertNotIn("crypto_profile", print_program(p_plain))
        self.assertNotIn("crypto_profile", canonical(p_plain)["header"])
        self.assertTrue(check(p_plain, weights).ok)

        # Valid 128-bit profile passes roundtrip & typecheck.
        valid_src = base.replace('placement="depth-dp")', 'placement="depth-dp", crypto_profile="hefra_n14_single_128bit")')
        p_valid = parse(valid_src)
        self.assertEqual(p_valid.header.crypto_profile, "hefra_n14_single_128bit")
        self.assertIn('crypto_profile="hefra_n14_single_128bit"', print_program(p_valid))
        self.assertTrue(check(p_valid, weights).ok)

        # Research Q50/P25 profile is hard-rejected by default 128-bit guard.
        bad_sec = base.replace('slots=8192', 'slots=32768').replace(
            'placement="depth-dp")', 'placement="depth-dp", crypto_profile="poseidon_q50_p25_research")'
        )
        res_sec = check(parse(bad_sec), weights)
        self.assertFalse(res_sec.ok)
        self.assertTrue(any(d.code == "E_SECURITY_BUDGET" for d in res_sec.diags))
        # Explicit research override passes.
        self.assertTrue(check(parse(bad_sec), weights, allow_research_crypto=True).ok)

        # Unknown profile and oversized slots are rejected cleanly.
        res_unk = check(parse(base.replace('placement="depth-dp")', 'placement="depth-dp", crypto_profile="no_such_tier")')), weights)
        self.assertTrue(any(d.code == "E_CRYPTO_PROFILE" for d in res_unk.diags))

        res_slots = check(parse(base.replace('slots=8192', 'slots=32768').replace(
            'placement="depth-dp")', 'placement="depth-dp", crypto_profile="hefra_n14_single_128bit")'
        )), weights)
        self.assertTrue(any(d.code == "E_CRYPTO_SLOTS" for d in res_slots.diags))

    def test_t3_joint_param_search_shallow_vs_deep(self):
        rng = np.random.default_rng(7)
        weights = {
            "fc1.weight": rng.normal(0, 0.2, (8, 16)),
            "fc1.bias": np.zeros(8),
            "fc2.weight": rng.normal(0, 0.2, (4, 8)),
            "fc2.bias": np.zeros(4),
        }
        # Ultra-shallow linear model (e.g. LR-Infer, mult depth <= 6) picks compact N=16384 non-boot tier.
        ultra_shallow = (
            '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp")\n'
            'def ultra_shallow_net(x: Cipher[1, 16]):\n'
            '    x = pack(x, layout="flat")\n'
            '    y = linear(x, w=W["fc1.weight"], b=W["fc1.bias"], algo="diag")\n'
            '    return y\n'
        )
        res_ultra = search_crypto_params(ultra_shallow, weights, require_128bit=True)
        self.assertIsNotNone(res_ultra["selected"])
        self.assertEqual(res_ultra["selected"]["crypto_profile"], "hefra_n14_single_128bit")
        self.assertEqual(res_ultra["selected"]["boots_pred"], 0)
        self.assertTrue(res_ultra["selected"]["budget_ok"])
        self.assertIn('crypto_profile="hefra_n14_single_128bit"', res_ultra["selected_source"])

        # Medium-shallow 2-layer MLP (deg=7, mult depth 9 > 6) rejects N=16384 and picks N=32768 tier.
        shallow = (
            '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp")\n'
            'def shallow_net(x: Cipher[1, 16]):\n'
            '    x = pack(x, layout="flat")\n'
            '    h = linear(x, w=W["fc1.weight"], b=W["fc1.bias"], algo="diag")\n'
            '    h = act(h, fn="relu", method="cheb", deg=7, domain=(-3.0, 3.0))\n'
            '    y = linear(h, w=W["fc2.weight"], b=W["fc2.bias"], algo="diag")\n'
            '    return y\n'
        )
        res_shallow = search_crypto_params(shallow, weights, require_128bit=True)
        self.assertIsNotNone(res_shallow["selected"])
        self.assertEqual(res_shallow["selected"]["crypto_profile"], "hefra_n15_single_128bit")
        self.assertEqual(res_shallow["selected"]["boots_pred"], 0)
        shallow_by_name = {row["crypto_profile"]: row for row in res_shallow["candidates"]}
        self.assertFalse(shallow_by_name["hefra_n14_single_128bit"]["feasible"])

        # Deep circuit (8 chained deg-15 activations -> depth >> 26) must require Q43 dnum=4 boot tier.
        deep_lines = [
            '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp")',
            'def deep_net(x: Cipher[1, 16]):',
            '    h = pack(x, layout="flat")',
            '    h = linear(h, w=W["fc1.weight"], b=W["fc1.bias"], algo="diag")',
        ]
        for idx in range(8):
            deep_lines.append(f'    h = act(h, fn="relu", method="cheb", deg=15, domain=(-4.0, 4.0))')
        deep_lines.append('    y = linear(h, w=W["fc2.weight"], b=W["fc2.bias"], algo="diag")')
        deep_lines.append('    return y')
        res_deep = search_crypto_params("\n".join(deep_lines) + "\n", weights, require_128bit=True)
        self.assertIsNotNone(res_deep["selected"])
        self.assertEqual(res_deep["selected"]["crypto_profile"], "poseidon_q43_dnum4_real")
        self.assertGreater(res_deep["selected"]["boots_pred"], 0)
        self.assertEqual(res_deep["selected"]["peak_dnum"], 4)
        self.assertLess(res_deep["selected"]["max_log2_pq"], 1782.0)
        # Non-boot tiers must be rejected for exceeding usable depth.
        by_name = {row["crypto_profile"]: row for row in res_deep["candidates"]}
        self.assertFalse(by_name["hefra_n14_single_128bit"]["feasible"])
        self.assertFalse(by_name["hefra_n16_single_128bit"]["feasible"])

    def test_t4_multimodel_provider_routing_budget_and_local_http_worker(self):
        # End-to-end subprocess test against a local loopback mock OpenAI-compatible server.
        server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory() as tmp:
                budget = Path(tmp) / "calls.jsonl"
                client = MultiModelLLMClient(
                    budget_path=budget,
                    provider="openai_compatible",
                    model="local-test-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    max_tokens=512,
                    max_total_calls=2,
                )
                reply = client.chat([{"role": "user", "content": "secret-prompt-text"}], purpose="r30-unit")
                self.assertEqual(json.loads(reply["content"]), {"ok": True, "echo": "local-test-model"})
                self.assertEqual(reply["usage"]["prompt_tokens"], 11)
                self.assertEqual(_MockOpenAIHandler.last_request["path"], "/v1/chat/completions")
                self.assertEqual(_MockOpenAIHandler.last_request["body"]["response_format"], {"type": "json_object"})

                # Verify content-free accounting.
                log_text = budget.read_text()
                self.assertNotIn("secret-prompt-text", log_text)
                rows = [json.loads(line) for line in log_text.splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["provider"], "openai_compatible")
                self.assertEqual(rows[0]["status"], 200)

                # Verify reasoning model uses max_completion_tokens + reasoning_effort and omits temperature.
                r_client = MultiModelLLMClient(
                    budget_path=budget,
                    provider="openai_reasoning",
                    model="o4-mini",
                    reasoning_effort="high",
                    max_tokens=1024,
                    max_total_calls=2,
                )
                body = r_client._build_body([{"role": "user", "content": "hi"}], r_client._spec())
                self.assertIn("max_completion_tokens", body)
                self.assertNotIn("max_tokens", body)
                self.assertNotIn("temperature", body)
                self.assertEqual(body["reasoning_effort"], "high")

                # Verify hard budget stop never invokes subprocess.
                budget.write_text("{}\n{}\n")
                with patch("arranger.llm.subprocess.run", side_effect=AssertionError("worker must not run")):
                    with self.assertRaisesRegex(LLMError, "budget_exhausted"):
                        client.chat([], purpose="over-budget")
        finally:
            server.shutdown()
            server.server_close()

    def test_t5_agent_prompt_catalog_and_evaluate_security_feedback(self):
        ctx = _make_tiny_mlp_context(crypto_catalog=True)
        sys_prompt = build_system_prompt(ctx)
        self.assertIn("crypto_profile", sys_prompt)
        init_msg = json.loads(initial_message(ctx))
        catalog_names = [row["crypto_profile"] for row in init_msg["target"]["crypto_catalog"]]
        self.assertIn("poseidon_q43_dnum4_real", catalog_names)
        self.assertIn("hefra_n14_single_128bit", catalog_names)
        self.assertNotIn("poseidon_q50_p25_research", catalog_names)

        # Evaluating a program with research_not_met profile fails immediately at typecheck.
        bad_prog = (
            '@fhe.program(slots=32768, refresh="compiler", placement="depth-dp", crypto_profile="poseidon_q50_p25_research")\n'
            'def tiny_mlp(x: Cipher[1, 16]):\n'
            '    x = pack(x, layout="flat")\n'
            '    h = linear(x, w=W["fc1.weight"], b=W["fc1.bias"], algo="diag")\n'
            '    h = act(h, fn="relu", method="cheb", deg=7, domain=(-4.0, 4.0))\n'
            '    y = linear(h, w=W["fc2.weight"], b=W["fc2.bias"], algo="diag")\n'
            '    return y\n'
        )
        fb_bad = evaluate(bad_prog, ctx, engine="tensor")
        self.assertEqual(fb_bad["stage"], "typecheck")
        self.assertFalse(fb_bad["feasible"])
        self.assertTrue(any(e["code"] == "E_SECURITY_BUDGET" for e in fb_bad["errors"]))

        # Evaluating a compliant 128-bit program completes and returns crypto_eval metadata.
        good_prog = bad_prog.replace("slots=32768", "slots=16384").replace(
            'crypto_profile="poseidon_q50_p25_research"', 'crypto_profile="hefra_n15_single_128bit"'
        )
        fb_good = evaluate(good_prog, ctx, engine="tensor")
        self.assertEqual(fb_good["stage"], "complete")
        self.assertTrue(fb_good["exact"]["ok"])
        self.assertEqual(fb_good["cost"]["crypto_profile"], "hefra_n15_single_128bit")
        self.assertEqual(fb_good["cost"]["boots_pred"], 0)
        self.assertLess(fb_good["cost"]["crypto_eval"]["max_log2_pq"], 881.0)


if __name__ == "__main__":
    unittest.main()
