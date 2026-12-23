"""The generic ``measure`` loop with a synthetic runner: every output is checked. No native build or GPU."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from arthas.plan_server import tools

GOOD = [1.0, 2.0]


class Client:
    """Ciphertext words are the plaintext itself, so a wrong word is a wrong result."""
    clock = []

    def __init__(self, *args, **kw):
        pass

    def encrypt(self, values, *args, **kw):
        return list(values)

    def decrypt(self, words, *args, **kw):
        Client.clock.append("check")
        return np.asarray(words)

    def close(self):
        pass


@pytest.fixture
def measure(server, tmp_path, monkeypatch):
    np.savez(tmp_path / "fixture.npz", input=np.asarray(GOOD), expected=np.asarray(GOOD))
    workload = SimpleNamespace(id="w", benchmark="bsgs_conv_block", fixture=tmp_path / "fixture.npz", ctx_spec={},
                               residue_format="u64", seed=0, input_basis=[], input_scale=1., output_basis=[],
                               output_scale=1., ncomp_out=2)

    def run(outputs, replicas=(), **args):
        """``outputs``: per round, one word list per replica."""
        rounds = iter(outputs)
        Client.clock = []

        class Runner:
            def __init__(self, *a):
                self.replicas, self.ranks, self.devices = list(replicas), 1, list(replicas) or ["gpu0"]
                self.uuids, self.plan, self.last_spans = self.devices, {}, [(0., 1.)] * len(self.devices)

            def round(self, ct):
                Client.clock.append("run")
                info = SimpleNamespace(invocation_wall_ns=10**6, reserved_vram_bytes=0, h2d_bytes=0, d2h_bytes=0,
                                       collective_p2p_bytes=0, collective_d2h_bytes=0, collective_h2d_bytes=0)
                words = next(rounds)
                return words, [info] * len(words), 1.0

        monkeypatch.setattr(tools, "Runner", Runner)
        monkeypatch.setattr(tools, "_load_workload", lambda *a: workload)
        monkeypatch.setattr(tools, "_check_workload", lambda *a: None)
        monkeypatch.setattr(tools, "compile_for_run", lambda *a: dict(model_sha256="m", cached=True))
        monkeypatch.setattr(server, "prepared", lambda source: (None, None, "digest", {}))
        import benchmarks._ckks_client as ckks
        monkeypatch.setattr(ckks, "CkksClient", Client)
        env = server.call("measure", dict(decision="d", workload="w", **args))
        assert env["ok"], env
        json.dumps(env, allow_nan=False)
        return env["result"]
    return run


def test_every_output_correct(measure):
    r = measure([[GOOD]] * 6)
    assert r["passed"] and r["failed_rounds"] == [] and r["max_abs_error"] == 0 and len(r["samples_ms"]) == 5
    assert Client.clock == ["run", "check"] * 6  # checked between the timed calls, never inside one


def test_only_the_last_round_correct(measure):
    bad = [1.0, 2.5]
    r = measure([[GOOD], [bad], [bad], [bad], [bad], [GOOD]])
    assert not r["passed"] and r["max_abs_error"] == .5
    assert r["failed_rounds"] == [dict(phase="timed", round=n, device="gpu0", max_abs_error=.5) for n in (1, 2, 3, 4)]


def test_wrong_warmup_is_reported(measure):
    r = measure([[[0., 0.]], [GOOD]], repeats=1)
    assert not r["passed"] and [(f["phase"], f["round"]) for f in r["failed_rounds"]] == [("warmup", 1)]


def test_one_replica_wrong_once(measure):
    rounds = [[GOOD, GOOD] for _ in range(4)]
    rounds[2] = [GOOD, [1.25, 2.]]
    r = measure(rounds, replicas=("gpu3", "gpu5"), repeats=3)
    assert not r["passed"] and r["per_replica_errors"] == [0, .25]
    assert r["failed_rounds"] == [dict(phase="timed", round=2, device="gpu5", max_abs_error=.25)]


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_output_never_passes(measure, value):
    r = measure([[GOOD, GOOD], [[value, 2.], GOOD], [GOOD, GOOD]], replicas=("gpu0", "gpu1"), repeats=2)
    assert not r["passed"] and r["max_abs_error"] is None and r["per_replica_errors"] == [None, 0]
    assert r["failed_rounds"] == [dict(phase="timed", round=1, device="gpu0", max_abs_error=None)]
