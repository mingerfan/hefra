"""Export and replay zero-bootstrap Ling-3.0-tiny routers for Hefra CUDA."""

import argparse
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from arranger.kernels.ling_logits import ling_logits, pack_logits
from arranger.kernels.ling_router import SLOTS, ling_router, pack_scores, unpack_scores
from hefra_arranger_bridge import HefraBackend, export_callable
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module

FIXTURE = Path(__file__).resolve().parents[1] / "results/ling_router/slice.npz"


@dataclass(frozen=True)
class Router:
    entry: str
    strategy: str = "subsets"
    bits: int = 22
    pair: int = 0

    @property
    def logits(self):
        return self.entry in ("raw", "affine", "cross", "diagonal", "fine")

    def pack(self, scores, logits, bias):
        if self.logits:
            return pack_logits(
                logits,
                affine=self.entry in ("affine", "cross", "fine"),
                diagonal=self.entry == "diagonal",
            )
        return pack_scores(
            scores,
            None if self.entry == "server" else bias,
            packing=self.entry,
            bits=self.bits,
        )

    def circuit(self, bias, diagnostics=False):
        if self.logits:
            return partial(
                ling_logits,
                bias=bias,
                affine=self.entry in ("affine", "cross", "fine"),
                cross=self.entry == "cross",
                fine=self.entry == "fine",
                diagnostics=diagnostics,
            )
        return partial(
            ling_router,
            bits=self.bits,
            packing=self.entry,
            strategy=self.strategy,
            server_bias=bias if self.entry == "server" else None,
            diagnostics=diagnostics,
        )


CASES = {
    "ling_pack_a": Router("expanded", "blocks"),
    "ling_pack_c": Router("compact", "blocks"),
    "ling_pack_p": Router("server", "blocks"),
    "ling_a_mass": Router("expanded", "blocks", pair=3),
    "ling_c_group": Router("compact", "blocks", pair=1),
    "ling_p_final": Router("server", "blocks", pair=2),
    "ling_diag": Router("diagonal"),
    "ling_finer": Router("fine"),
    "ling_diag_group": Router("diagonal", pair=1),
    "ling_r": Router("raw"),
    "ling_z": Router("affine"),
    "ling_cross": Router("cross"),
    "ling2_b14": Router("expanded", "planes", 14),
    "ling2_b22": Router("expanded", "planes"),
    "ling_compressed_b22": Router("compact", "planes"),
    "ling_fast_b22": Router("expanded", "tiles"),
    "ling_orbit_b22": Router("expanded"),
    "ling_small_b22": Router("compact"),
    "ling_srv_b22": Router("server"),
    "ling_edge24": Router("expanded", pair=1),
    "ling_edge8": Router("expanded", pair=2),
    "ling_mass": Router("expanded", pair=3),
}


def export(name, path, circuit, inputs, *, bound=1.0, refresh=False):
    def checked(backend, *args):
        if not isinstance(backend, HefraBackend) or backend.logN != 16:
            raise TypeError("expected the Hefra N=65536 backend")
        return circuit(backend, *args)

    return export_callable(
        checked,
        slots=SLOTS,
        n_inputs=len(inputs),
        name=name,
        output_dir=path,
        input_bound=bound,
        allow_bootstrap=refresh,
        bootstrap_target_level=21,
        bootstrap_real_projection=True,
        lazy_rescale=True,
        lazy_rescale_mode="linear_only",
        hoist_rotations=False,
        single_output_split=False,
    )


def unpack_pair(outputs):
    for x in outputs[:2]:
        if not np.isfinite(x).all():
            raise ValueError("nonfinite router output")
        # Check all copies. A wrap into the next expert or token can pass
        # when only the first 256 slots are checked.
        np.testing.assert_allclose(
            x.reshape(128, 256),
            np.broadcast_to(x[:256], (128, 256)),
            rtol=1e-11,
            atol=1e-11,
        )
    return tuple(unpack_scores(x) for x in outputs[:2])


def export_case(name, path, fixture=FIXTURE):
    case = CASES[name]
    start = 2 * case.pair
    with np.load(fixture) as data:
        scores, logits, g = (data[k][start : start + 2] for k in ("s", "logits", "g"))
        bias = data["bias"].astype(float)
    inputs = case.pack(scores, logits, bias)
    bundle = export(
        name,
        path,
        case.circuit(bias),
        inputs,
        bound=11.5 if case.entry in ("raw", "diagonal") else 1.0,
    )
    (rec,) = bundle.manifest["functions"]
    if rec["max_depth"] > 34 or rec.get("bootstrap_count", 0):
        raise ValueError("this entry exceeds the single-catalog budget")
    outputs, traces = evaluate_exported_module(path, inputs)
    mask, weights = unpack_pair(outputs)
    reference = np.hstack([g > 0, g * 2.5]).astype(float)
    approx = np.hstack([mask, weights])
    indices = np.arange(256).reshape(16, 8, 2).T.reshape(2, 128)
    np.savez_compressed(
        path / "inputs.npz", **{f"x{i}": v for i, v in enumerate(inputs)}
    )
    np.savez(
        path / "reference_tensor.npz",
        slot_indices=np.stack([indices, indices]),
        token_starts=[0, 0],
        feature_starts=[0, 128],
        tensor_shape=reference.shape,
        y_exact=reference,
        y_approx=approx,
    )
    return bundle, traces[name], float(np.max(abs(reference - approx)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", choices=sorted(CASES))
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()
    for name in args.cases:
        path = args.output / name
        path.mkdir(parents=True, exist_ok=False)
        bundle, trace, error = export_case(name, path, args.fixture)
        (rec,) = bundle.manifest["functions"]
        print(
            json.dumps(
                {
                    "case": name,
                    "depth": rec["max_depth"],
                    "ops": trace["ops"],
                    "lazy": rec["lazy_rescale"],
                    "max_abs_vs_teacher": error,
                }
            )
        )


if __name__ == "__main__":
    main()
