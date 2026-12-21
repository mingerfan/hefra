"""Tests for hefra@8c7c62f Q43/P11 bootstrap profile and calibrated A800 cost model."""

from __future__ import annotations

import unittest

from arranger import cost, crypto_params
from arranger.backends import DagBackend


class R32Hefra8c7c62fCostAndBootTests(unittest.TestCase):
    def test_t1_hefra_q43_p11_boot_catalog_audit_and_usable_levels(self):
        spec = crypto_params.get_crypto_profile("hefra_q43_p11_boot_real")
        audit = crypto_params.audit_crypto_profile(spec)
        self.assertEqual(spec.backend, "hefra")
        self.assertTrue(spec.supports_boot)
        self.assertTrue(spec.real_only_boot)
        self.assertEqual(spec.boot_in_level, 6)
        self.assertEqual(spec.boot_out_level, 24)
        self.assertEqual(spec.usable_levels, 18)
        self.assertEqual(audit["peak_dnum"], 4)
        self.assertTrue(audit["budget_ok"])
        self.assertLess(audit["max_log2_pq"], 1782.0)

    def test_t2_hefra_cost_model_tracks_a800_hoisting_and_resnet20_scale(self):
        # Verify BERT L0 QKV 4-head hoisting delta is strictly positive and realistic on A800.
        spec_s = crypto_params.get_crypto_profile("hefra_n16_single_128bit")
        unfused = crypto_params.estimate_crypto_adjusted_cost(
            dict(counts=dict(rot=228, mul_cp=3456, add=3680), max_depth=2, rot_keys=46, distinct_consts=1100),
            spec_s,
        )
        hoisted = crypto_params.estimate_crypto_adjusted_cost(
            dict(counts=dict(rot=138, mul_cp=3456, add=3680), max_depth=2, rot_keys=46, distinct_consts=1100),
            spec_s,
        )
        self.assertTrue(unfused["feasible_for_depth"])
        self.assertGreater(unfused["latency_pred_us"], hoisted["latency_pred_us"])
        delta_ms = (unfused["latency_pred_us"] - hoisted["latency_pred_us"]) / 1000.0
        self.assertGreater(delta_ms, 10.0)
        self.assertLess(delta_ms, 80.0)

        # Verify hefra@8c7c62f ResNet-20 scale (18 boots, 2215 rots, 453 mul_cc, 7474 consts) stays in A800 range.
        spec_boot = crypto_params.get_crypto_profile("hefra_q43_p11_boot_real")
        rn20 = crypto_params.estimate_crypto_adjusted_cost(
            dict(
                counts=dict(rot=2215, mul_cc=453, mul_cp=7890, add=9000),
                boots_pred=18,
                max_depth=18,
                rot_keys=215,
                distinct_consts=7474,
            ),
            spec_boot,
        )
        self.assertTrue(rn20["feasible_for_depth"])
        self.assertEqual(rn20["boots_pred"], 18)
        self.assertGreater(rn20["latency_pred_us"] / 1e6, 4.0)
        self.assertLess(rn20["latency_pred_us"] / 1e6, 12.0)
        self.assertGreater(rn20["total_vram_gib"], 7.0)
        self.assertLess(rn20["total_vram_gib"], 20.0)

    def test_t3_cost_depth_dp_profile_hefra_q43_p11_boot(self):
        prof = cost.PROFILES[cost.HEFRA_A800_Q43_P11_BOOT_PROFILE]
        self.assertEqual(prof["boot_in_level"], 6)
        self.assertEqual(prof["boot_out_level"], 24)
        self.assertEqual(prof["mul_levels"], 1)
        self.assertEqual(prof["mul_cp_levels"], 1)
        table = cost.load_latency(cost.HEFRA_A800_Q43_P11_BOOT_PROFILE)
        self.assertEqual(table["bootstrap_single"][6], 255000.0)

        # A depth-22 multiplicative chain requires 1 boot under Q6->Q24 (18 usable levels).
        dag = DagBackend(slots=32768)
        x = dag.input(0)
        c = dag.const([1.0] * 32768)
        v = x
        for _ in range(22):
            v = v * c
        dag.output([v])
        pl = cost.depth_dp_estimate(dag, profile=cost.HEFRA_A800_Q43_P11_BOOT_PROFILE)
        self.assertEqual(pl.boots, 1)
        self.assertGreater(pl.latency_us, 255000.0)


if __name__ == "__main__":
    unittest.main()
