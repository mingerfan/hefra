"""Empirical A800 estimates for unsplit CKKS bundles, auto encoding and one spare level."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _features(manifest, catalog):
    if catalog not in ("single", "dual"):
        raise ValueError(f"Unknown CKKS catalog {catalog}")
    if manifest.get("single_output_split") or len(manifest["functions"]) != 1:
        raise ValueError("Expected a single unsplit function")
    fn, = manifest["functions"]
    c = manifest["stats"]["counts"]
    if c.get("boot"):
        raise ValueError("No A800 bootstrap measurements")
    lazy = fn.get("lazy_rescale") or {}
    cp, cc = c["mul_cp"], c["mul_cc"]
    saved = lazy.get("deferred_mul_plain_count", 0) - lazy.get("rescale_roots", 0)
    rescales = cp + cc - saved
    d = fn["max_depth"] + 1
    n = manifest["ring_degree"] / 65536
    # MiB per pair of polynomials at N=65536. Dual uses 32-bit limbs.
    half = 0.5 if catalog == "dual" else 0.0
    inputs = manifest["total_inputs"] * (d + 1 + half)
    keys = fn["rot_key_count"] + int(cc > 0)
    evk = keys * (d + 3 + half) * (1 + math.ceil(d / 2))
    constants = 0.5 * manifest["total_const_files"]
    linear = sum(c.get(k, 0) for k in ("add", "sub", "neg"))
    # Reductions and polynomial stages use progressively shorter bases.
    work = np.array([linear, cp, cc, c["rot"], rescales]) * (1 + (d - 2) / 14)
    time = n * np.r_[constants + inputs, evk, work]
    memory = n * np.array([constants, evk, (d + 1 + half) ** 2])
    return time, memory, rescales, (1 + cp / 100) ** 0.31


def _fit_relative(x, y, prior):
    """Ridge fit on relative residuals with positive marginal costs for correlated columns."""
    a = np.array(x) * prior / np.asarray(y)[:, None]
    # Shrink toward the initial ratios because add, multiply and rescale are correlated.
    ratios = np.linalg.solve(a.T @ a + 0.05 * np.eye(len(prior)), a.sum(axis=0) + 0.05)
    return tuple(float(v) for v in np.maximum(0.01, ratios) * prior)


@dataclass(frozen=True)
class HefraA800Profile:
    """Default coefficients fitted to 10 P2A and 6 P2B persistent A800 reports."""

    # Effective ms/MiB for constants + inputs and EVKs, then ms per weighted
    # linear op, plaintext product, ciphertext product, rotation and rescale.
    time_ms: tuple = (0.119859784, 0.168880798, 0.009358871, 0.0543094264, 0.912067297, 0.54065918, 0.129276301)
    # MiB per constant MiB, EVK MiB and squared working basis length.
    memory_mib: tuple = (0.434489984, 0.706514731, 4.39001357)
    error_scale: float = 1.56611899e-08
    dual_time: float = 1.07541776
    dual_error: float = 0.00224070019
    dual_memory: float = 1.0072824
    repairs_per_cc: float = 1.59821429
    linear_rotation_noise: float = 0.107040748

    def estimate(self, manifest, catalog="single"):
        time, memory, rescales, error = _features(manifest, catalog)
        dual = catalog == "dual"
        counts = manifest["stats"]["counts"]
        cp, cc = counts["mul_cp"], counts["mul_cc"]
        if not cc and cp and self.linear_rotation_noise:
            # Approximate independent rounding noise in linear graphs. Nonlinear
            # stages amplify input errors even when both projections defer.
            rotations = self.linear_rotation_noise * counts["rot"]
            error *= math.sqrt((rescales + rotations) / (cp + rotations))
        return {
            "exec_ms": float(time @ self.time_ms) * (self.dual_time if dual else 1),
            "h2d_mib": float(time[0] + time[1]),
            "reserved_vram_gib": float(memory @ self.memory_mib) * (self.dual_memory if dual else 1) / 1024,
            "expected_max_abs_err": self.error_scale * error * (self.dual_error if dual else 1),
            # Planner scale repairs are already included in the fitted CC time.
            "rescale_count": rescales + round(self.repairs_per_cc * cc),
        }

    @classmethod
    def fit(cls, manifests, reports):
        """Fit from manifest subsets keyed by function name and persistent runner reports."""
        single, dual, linear = [], [], []
        repairs = {}
        for report in reports:
            if (report["session_mode"] != "persistent" or report["security_profile"] != "128-bit-ternary"
                    or report["encode_route"] != "auto" or report["extra_depth"] != 1
                    or not report["all_original_ckks_tol_pass"]):
                raise ValueError("Expected a verified persistent auto report with one extra level")
            (name, row), = report["functions"].items()
            manifest = manifests[name]
            t, m, count, e = _features(manifest, report["catalog"])
            c = manifest["stats"]["counts"]
            cp, cc = c["mul_cp"], c["mul_cc"]
            if cc and row.get("rns_rescale_components") is not None:
                # Count an arithmetic shape once even when both A/B arms were measured.
                repairs[cp, cc] = max(0, row["rns_rescale_components"] / 2 - count) / cc
            if report["catalog"] == "single" and not cc and count < cp and c["rot"]:
                linear.append((cp, count, c["rot"], row["max_abs_err"] / e))
            group = single if report["catalog"] == "single" else dual
            group.append((t, m, e, row["steady_exec_ms_median"], row["reserved_vram_bytes"] / 2**20,
                          row["max_abs_err"]))
        if not single or not dual:
            raise ValueError("Both single and dual measurements are required")
        time, memory, errors, ms, mib, observed = zip(*single)
        costs = _fit_relative(time, ms, (0.10, 0.18, 0.009, 0.045, 1.0, 0.50, 0.15))
        allocation = _fit_relative(memory, mib, (0.45, 0.70, 4.6))
        scale = float(np.median(np.divide(observed, errors)))
        ratios = [(s / (t @ costs), b / (m @ allocation), err / (e * scale))
                  for t, m, e, s, b, err in dual]
        speed, space, accuracy = np.median(ratios, axis=0)
        # Solve (remaining rescales + k * rotations) / (products + k * rotations)
        # for the observed squared error ratio relative to eager evaluation.
        noise = []
        for cp, count, rotations, observed_scale in linear:
            ratio = (observed_scale / scale) ** 2
            if count / cp < ratio < 1:
                noise.append((cp * ratio - count) / ((1 - ratio) * rotations))
        return cls(costs, allocation, scale, float(speed), float(accuracy), float(space),
                   float(np.mean(list(repairs.values()))) if repairs else 0.0,
                   float(np.median(noise)) if noise else 0.0)


def estimate_bundle_cost(manifest, *, catalog="single"):
    """Predict steady execution and CKKS error against the frozen approximate program."""
    return HefraA800Profile().estimate(manifest, catalog)


def recommend_hefra_config(manifest, *, max_abs_err_budget=1e-7):
    """Prefer single for latency. Report infeasible precision budgets explicitly."""
    if not math.isfinite(max_abs_err_budget) or max_abs_err_budget <= 0:
        raise ValueError("Expected a positive finite error budget")
    single = estimate_bundle_cost(manifest)
    catalog = "dual" if max_abs_err_budget <= 1e-9 or single["expected_max_abs_err"] > max_abs_err_budget else "single"
    layout = manifest.get("output_layout") or {}
    gap = layout.get("stride")
    if (layout.get("kind") == "multi_token" and layout["D"] % 256 == 0
            and layout["L"] * 256 <= manifest["slots"]):
        gap = 256
    c = manifest["stats"]["counts"]
    lazy = manifest["functions"][0].get("lazy_rescale") or {}
    # Eager manifests have no recorded roots. Detect large rotated dot products.
    reduction = (c["rot"] > 0 and c["mul_cp"] >= 2 * manifest["total_outputs"]
                 and c["mul_cp"] > 4 * c["mul_cc"] and c["add"] >= c["mul_cp"] / 2)
    err = estimate_bundle_cost(manifest, catalog=catalog)["expected_max_abs_err"]
    return dict(catalog=catalog, gap=gap, lazy_rescale=bool(lazy.get("rescale_roots") or reduction),
                meets_error_budget=err <= max_abs_err_budget)
