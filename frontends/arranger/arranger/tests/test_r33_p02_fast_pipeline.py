"""Tests for P0-2 offline generation acceleration: FastBatchedMockBackend, two-stage screening,
warm-start template cache, and concurrent deepseek-flash candidate calls.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
from time import perf_counter
import unittest

import numpy as np

from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.fast_pipeline import (
    FastBatchedMockBackend,
    TemplateWarmStartCache,
    evaluate_program_batched,
    parallel_flash_candidates,
    structural_cache_key,
    two_stage_screen_and_verify,
)
from arranger.llm import MultiModelLLMClient
from arranger.lower import decode_outputs, lower, pack_inputs


class R33P02FastPipelineTests(unittest.TestCase):
    def _build_mlp_fixture(self):
        rng = np.random.default_rng(33)
        weights = {
            "fc1.w": rng.normal(0, 0.25, size=(16, 16)).astype(np.float64),
            "fc1.b": rng.normal(0, 0.05, size=(16,)).astype(np.float64),
            "fc2.w": rng.normal(0, 0.25, size=(4, 16)).astype(np.float64),
            "fc2.b": rng.normal(0, 0.05, size=(4,)).astype(np.float64),
        }
        prog_good = parse(
            "@fhe.program(slots=1024, crypto_profile='hefra_n14_single_128bit')\n"
            "def mlp(x: Cipher[1, 16]):\n"
            "    h = pack(x, layout='flat')\n"
            "    h = linear(h, w=W['fc1.w'], b=W['fc1.b'], algo='bsgs')\n"
            "    h = act(h, fn='gelu', method='cheb', deg=7, domain=(-2.0, 2.0))\n"
            "    y = linear(h, w=W['fc2.w'], b=W['fc2.b'], algo='bsgs')\n"
            "    return y\n"
        )
        prog_bad = parse(
            "@fhe.program(slots=1024, crypto_profile='hefra_n14_single_128bit')\n"
            "def mlp_bad(x: Cipher[1, 16]):\n"
            "    h = pack(x, layout='flat')\n"
            "    h = linear(h, w=W['fc1.w'], b=W['fc1.b'], algo='bsgs')\n"
            "    h = act(h, fn='gelu', method='cheb', deg=1, domain=(-2.0, 2.0))\n"
            "    y = linear(h, w=W['fc2.w'], b=W['fc2.b'], algo='bsgs')\n"
            "    return y\n"
        )
        xs = rng.uniform(-0.8, 0.8, size=(32, 16)).astype(np.float64)
        # Exact reference
        h = xs @ weights["fc1.w"].T + weights["fc1.b"]
        from scipy.special import erf
        g = 0.5 * h * (1.0 + erf(h / np.sqrt(2.0)))
        exact = g @ weights["fc2.w"].T + weights["fc2.b"]
        return weights, prog_good, prog_bad, xs, exact

    def test_t1_fast_batched_mock_exact_parity_and_speedup(self):
        weights, prog_good, _, xs, _ = self._build_mlp_fixture()

        t0 = perf_counter()
        scalar_outs = []
        for i in range(len(xs)):
            packed = pack_inputs(prog_good, [xs[i : i + 1]])
            mb = MockBackend(prog_good.header.slots)
            mb.bind([packed[0][0]])
            _, lays = lower(prog_good, weights, mb)
            scalar_outs.append(decode_outputs(mb.outputs, lays)[0])
        scalar_arr = np.stack(scalar_outs, axis=0)
        scalar_s = perf_counter() - t0

        batched_arr, batched_s = evaluate_program_batched(prog_good, weights, xs, chunk_size=32)
        max_diff = float(np.max(np.abs(scalar_arr - batched_arr)))
        self.assertLessEqual(max_diff, 1e-15)
        self.assertGreater(scalar_s / max(batched_s, 1e-6), 3.0)

    def test_t2_two_stage_screening_and_warm_start_cache(self):
        weights, prog_good, prog_bad, xs, exact = self._build_mlp_fixture()
        res = two_stage_screen_and_verify(
            [("bad_deg1", prog_bad, None), ("good_deg7", prog_good, None)],
            weights,
            xs,
            exact,
            screen_k=6,
            max_rel_l2=0.05,
        )
        by_id = {r.candidate_id: r for r in res}
        self.assertFalse(by_id["bad_deg1"].passed_screen)
        self.assertEqual(by_id["bad_deg1"].full_s, 0.0)
        self.assertIsNone(by_id["bad_deg1"].full_rel_l2)
        self.assertTrue(by_id["good_deg7"].passed_screen)
        self.assertTrue(by_id["good_deg7"].passed_full)
        self.assertLess(by_id["good_deg7"].full_rel_l2, 0.01)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "warm_cache.json"
            cache = TemplateWarmStartCache(cache_path)
            key = structural_cache_key(["linear", "act", "linear"], [(16, 16), (4, 16)], 1024, "hefra_n14_single_128bit")
            self.assertIsNone(cache.get(key))
            cache.put(key, {"ptdsl": "@fhe.program(slots=1024)...", "deg": 7})
            reloaded = TemplateWarmStartCache(cache_path)
            self.assertEqual(reloaded.get(key)["deg"], 7)

    def test_t3_parallel_flash_candidates_concurrent_budget_accounting(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                payload = {
                    "id": "mock-id",
                    "model": body.get("model", "deepseek-flash"),
                    "choices": [{"message": {"content": json.dumps({"ok": True, "model": body.get("model")})}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ledger = Path(tmp) / "calls.jsonl"
                prompts = [(f"cand_{i}", "sys", f"user_{i}") for i in range(3)]
                results = parallel_flash_candidates(
                    lambda: MultiModelLLMClient(
                        budget_path=ledger,
                        provider="openai_compatible",
                        model="deepseek-flash",
                        base_url=f"http://127.0.0.1:{port}/v1",
                        max_total_calls=10,
                    ),
                    prompts,
                    max_workers=3,
                )
                self.assertEqual([r["candidate_id"] for r in results], ["cand_0", "cand_1", "cand_2"])
                self.assertEqual(len(ledger.read_text(encoding="utf-8").splitlines()), 3)
        finally:
            server.shutdown()
            server.server_close()

    def test_t4_deepseek_flash_thinking_toggle_and_minimax_fallback(self):
        from arranger.kernels import poly as poly_mod
        from arranger.kernels.layout import KernelError

        with tempfile.TemporaryDirectory() as tmp:
            client_fast = MultiModelLLMClient(
                budget_path=Path(tmp) / "fast.jsonl",
                provider="deepseek",
                model="deepseek-flash",
            )
            body_fast = client_fast._build_body([{"role": "user", "content": "hi"}], client_fast._spec())
            self.assertEqual(body_fast.get("thinking"), {"type": "disabled"})

            client_think = MultiModelLLMClient(
                budget_path=Path(tmp) / "think.jsonl",
                provider="deepseek",
                model="deepseek-flash",
                reasoning_effort="low",
            )
            body_think = client_think._build_body([{"role": "user", "content": "hi"}], client_think._spec())
            self.assertEqual(body_think.get("thinking"), {"type": "enabled"})
            self.assertEqual(body_think.get("reasoning_effort"), "low")

            orig_path = poly_mod.MINIMAX_DATA
            try:
                poly_mod.minimax_coeffs.cache_clear()
                poly_mod.MINIMAX_DATA = Path(tmp) / "nonexistent_sgn.txt"
                with self.assertRaises(KernelError):
                    poly_mod.minimax_coeffs((15, 15, 27))
            finally:
                poly_mod.MINIMAX_DATA = orig_path
                poly_mod.minimax_coeffs.cache_clear()


if __name__ == "__main__":
    unittest.main()
