"""Cross-process offline AOT; CUDA targets are planned, not executed natively."""
from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from hefra import __main__ as launcher, build, cli, layers
from hefra.stage1 import scale_bits, verify_rns_artifact
from hefra.stage1.evaluator import Ciphertext, Poly
from hefra.stage2.pipeline import compile_stage1_to_bundle, run_bundle
from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext as OracleContext
from test_oracle import P32, Q32


TARGETS = Path(__file__).resolve().parents[1] / "targets"
SLOTS = [-.25, .125, .375, -.4375]
WEIGHTS = [.25, -.125, 0., .375]


def invoke(cwd, *args, ok=True):
    result = subprocess.run([sys.executable, "-m", "hefra", *map(str, args)], cwd=cwd,
                            capture_output=True, text=True)
    if ok:
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()
    assert result.returncode != 0 and "Traceback" not in result.stderr, result.stderr
    return result.stderr


def ct_json(value):
    return dict(scale_bits=scale_bits(value.scale), keyset=value.keyset, domain="ntt", basis=value.basis,
                components=[p.limbs for p in value.components])


def evk_json(key):
    return dict(keyset=key.keyset, kind=key.kind, galois_elt=key.galois_elt, direction=[key.src, key.dst],
                basis=key.ctx.extended_basis, rows=[[p.limbs for p in row] for row in key.rows])


@pytest.fixture
def compiled(tmp_path):
    q, p = Q32, P32
    levels, digits = (q[:3], q[:5], q), tuple(q[i:i+2] for i in range(0, len(q), 2))
    source, weights, s1 = (tmp_path / f for f in ("model.py", "weights.f64", "model.s1"))
    source.write_text(f'''from hefra import dsl
from hefra.dsl import fhe
from hefra.stage1 import CryptoContext
ctx = CryptoContext(8, {q!r}, {p!r}, {levels!r}, {digits!r}, "dual", "test-only-ternary")

@dsl.fhe_func(logN=3, context=ctx, input_bounds={{"x": 0.5}})
def graph(x: fhe.Ciphertext):
    y = fhe.rotate(fhe.square(fhe.square(x)) + x, 1)
    w = fhe.const_raw("weights", path="weights.f64", shape=(4,))
    return y + fhe.encode(w)
''', encoding="utf-8")
    weights.write_bytes(struct.pack("<4d", *WEIGHTS))
    cache = tmp_path / "cache"
    assert invoke(tmp_path, "compile", source, "--stage1-only", "--catalog", "dual",
                  "--cache-dir", cache, "-o", s1) == str(s1)
    source.unlink()
    weights.unlink()

    cpu = tmp_path / "cpu.toml"
    cpu.write_text('''schema_version = 1
name = "cpu"
[[devices]]
id = "cpu"
backend = "cpu"
exec_targets = ["llvm-cpu"]
node_id = 0
profile = "xeon_8480"
limits = { memory_bytes = 1073741824, compute_units = 4, queues = 1 }
''', encoding="utf-8")
    a800, v100 = (TARGETS / f for f in ("1x_a800_pcie.toml", "4x_v100_pcie.toml"))
    staged = tmp_path / "4x_v100_staged.toml"
    staged.write_text(v100.read_text().replace('name = "4x_v100_pcie"', 'name = "4x_v100_staged"')
                      .replace('transport = "p2p"', 'transport = "host_staged"')
                      .replace("peer_access = true", "peer_access = false"), encoding="utf-8")
    targets = cpu, a800, v100, staged
    bundle = tmp_path / "model.hefra"
    plan_args = [arg for t in targets for arg in ("--plan", t)]
    profile = TARGETS / "default_profile.toml"
    assert invoke(tmp_path, "compile", s1, *plan_args, "--plain-encode=auto", "--profile", profile,
                  "--cache-dir", cache, "-o", bundle) == str(bundle)
    return s1, bundle, targets, cache, profile, OracleContext(8, q, p, levels, digits)


def reference_inputs(tmp_path, s1, ctx):
    artifact = verify_rns_artifact(s1)
    sk = ckks.keygen(ctx, 7)
    evks = {"ks.relin": ckks.evk_gen_relin(sk, ctx, 8), "ks.rot.5": ckks.evk_gen_rot(1, sk, ctx, 9)}
    scale = artifact.program.args[0].type.scale
    x = ckks.encrypt(SLOTS, ctx.basis_at_level[-1], scale, sk, ctx, 10)
    params = tmp_path / "params.json"
    data = dict(version=1, context_id=artifact.context.context_id, inputs={"x": ct_json(x)},
                evks={name: evk_json(key) for name, key in evks.items()})
    params.write_text(json.dumps(data), encoding="utf-8")
    return sk, evks, x, params, data


def test_cli_fat_bundle_reference_oracle(tmp_path, compiled):
    s1, bundle, _, _, _, ctx = compiled
    report = json.loads(invoke(tmp_path, "inspect", bundle, "--json"))
    assert report["magic"] == "HFR0" and report["version"] == [1, 0]
    assert report["file_bytes"] == bundle.stat().st_size
    assert report["toc_count"] == len(report["toc"]) == 1 + 7 * 4
    assert len({item["id"] for item in report["toc"]}) == report["toc_count"]
    assert {i["kind"] for i in report["toc"]} == {"PLAN_INDEX", "PLAN_META", "VM_CODE", "IMPORTS",
                                               "RODATA", "EXEC_META", "PARAM_INDEX"}
    assert "encoding routes" in invoke(tmp_path, "inspect", bundle)
    sk, evks, x, params, data = reference_inputs(tmp_path, s1, ctx)

    def square(v):
        return ckks.rescale_next(ckks.relin(ckks.mul(v, v), evks["ks.relin"]))

    q = square(square(x))
    z = ckks.mod_drop(x, ctx.basis_at_level[1])
    u = (math.prod(m for m in z.basis if m not in q.basis) * q.scale) / x.scale
    z = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt([1.] * 4, z.basis, u, ctx=ctx), u))
    t = max(q.scale, z.scale)
    y = ckks.rotate(ckks.add(replace(q, scale=t), replace(z, scale=t)), 1, evks["ks.rot.5"])
    w = ckks.encode_pt(WEIGHTS, y.basis, y.scale, ctx=ctx)
    expected = replace(y, components=(rns.poly_add(y.components[0], w), y.components[1]))
    assert ckks.decrypt(expected, sk, ctx) == pytest.approx(
        [SLOTS[(i+1) % 4]**4 + SLOTS[(i+1) % 4] + w for i, w in enumerate(WEIGHTS)], abs=1e-7)
    record = json.loads(json.dumps(ct_json(expected) | {"context_id": data["context_id"]}))

    assert list(report["plans"]) == ["cpu", "1x_a800_pcie", "4x_v100_pcie", "4x_v100_staged"]
    for name, plan in report["plans"].items():
        meta = plan["metadata"]
        n = 0 if name == "cpu" else 1 if name == "1x_a800_pcie" else 4
        assert meta["transport"] == ("host_staged" if name.endswith("staged") else "p2p")
        assert bool(meta["pinned_bytes"]) == name.endswith("staged")
        assert meta["context_id"] == data["context_id"] and meta["feature_bits"] & 1
        assert meta["residue_format"] == f"canonical_u{32 if n else 64}_le"
        assert not meta["native_link_complete"]
        assert all(plan["peak_vram"][f"gpu{i}"] > 0 for i in range(n))
        assert all(plan["h2d_bytes"][f"gpu{i}"] > 0 for i in range(n))
        assert plan["encoding_routes"] and all(r["route"] in {"offline_rns", "coeff_gpu"}
                                               for r in plan["encoding_routes"].values())
        assert plan["evk_requirements"].keys() == evks.keys()
        assert plan["imports"]
        result = json.loads(invoke(tmp_path, "run", bundle, "--plan", name, "--params", params))
        assert result == [record]
    assert json.loads(invoke(tmp_path, "run", bundle, "--params", params)) == [record]


def test_plan_cache_zero_payload_reads_and_atomic_failure(tmp_path, compiled, monkeypatch):
    s1, bundle, targets, cache, profile, _ = compiled
    cached_bundle = bundle.read_bytes()
    original = Path.open

    def no_payload(path, *args, **kwargs):
        assert "raw_blobs" not in path.parts and "params" not in path.parts
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_payload)
    # Comments and the location of the TOML file are not in the key.
    same_target = tmp_path / "renamed.toml"
    same_target.write_text("# same target\n" + targets[1].read_text(), encoding="utf-8")
    result = compile_stage1_to_bundle(s1, [targets[0], same_target, *targets[2:]], cache_dir=cache,
                                      profile_path=profile, out_path=bundle)
    assert result.read_bytes() == cached_bundle
    single = compile_stage1_to_bundle(s1, same_target, cache_dir=cache, profile_path=profile,
                                      out_path=tmp_path / "single.hefra")
    assert list(json.loads(invoke(tmp_path, "inspect", single, "--json"))["plans"]) == ["1x_a800_pcie"]
    with pytest.raises(ValueError, match="duplicate Plan"):
        compile_stage1_to_bundle(s1, [same_target, targets[1]], out_path=bundle)
    raw = next((s1 / "raw_blobs").glob("*.bin"))
    raw.unlink()
    with pytest.raises(ValueError, match="Gate 1B.*missing blob"):
        compile_stage1_to_bundle(s1, same_target, profile_path=profile, cache_dir=cache, out_path=bundle)
    assert bundle.read_bytes() == cached_bundle


def test_reference_rejects_binding_mismatches(tmp_path, compiled):
    s1, bundle, _, _, _, ctx = compiled
    _, _, x, params, data = reference_inputs(tmp_path, s1, ctx)
    assert "unknown Plan" in invoke(tmp_path, "run", bundle, "--plan", "missing", ok=False)
    params.write_text(json.dumps(data | {"context_id": "0" * 64}), encoding="utf-8")
    assert "context_id mismatch" in invoke(tmp_path, "run", bundle, "--params", params, ok=False)
    data["inputs"]["x"]["scale_bits"] = scale_bits(math.nextafter(x.scale, math.inf))
    params.write_text(json.dumps(data), encoding="utf-8")
    assert "scale_bits" in invoke(tmp_path, "run", bundle, "--params", params, ok=False)

    artifact = verify_rns_artifact(s1)
    # The oracle has identical mathematical parameters, but a different exact context ID.
    with pytest.raises(ValueError, match="runtime input context_id mismatch"):
        run_bundle(bundle, params_path=params, inputs={"x": x})
    native_x = Ciphertext(tuple(Poly(p.basis, p.limbs, p.domain, artifact.context) for p in x.components),
                          x.scale, x.keyset)
    result, = run_bundle(bundle, params_path=params, inputs=[native_x])
    assert scale_bits(result.scale) == artifact.interface["outputs"][0]["type"]["scale_bits"]
    with pytest.raises(ValueError, match="scale must match bit-for-bit"):
        run_bundle(bundle, params_path=params, inputs=[replace(native_x, scale=math.nextafter(x.scale, math.inf))])

    damaged = tmp_path / "damaged.hefra"
    damaged.write_bytes(bundle.read_bytes()[:-1] + bytes([bundle.read_bytes()[-1] ^ 1]))
    assert "section SHA-256 mismatch" in invoke(tmp_path, "inspect", damaged, "--json", ok=False)


def test_artifact_paths_and_installed_cache(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").touch()
    monkeypatch.setattr(build, "ROOT", repo)
    monkeypatch.setattr(build, "is_packaged_install", lambda: False)
    assert cli._repo_root() == repo
    root = repo / "build" / "artifacts"
    model = repo / "benchmarks/demo/model.py"
    model.parent.mkdir(parents=True)
    model.write_text('''from hefra import dsl
from hefra.dsl import fhe
@dsl.fhe_func(logN=13)
def model(x: fhe.Ciphertext):
    return -x
''', encoding="utf-8")
    assert launcher.main(["compile", str(model), "--stage1-only"]) == 0
    s1 = root / "benchmarks/demo/model.s1"
    assert verify_rns_artifact(s1).context.security_profile == "128-bit-ternary"
    target = TARGETS / "1x_a800_pcie.toml"
    assert launcher.main(["compile", str(s1), "--plan", str(target)]) == 0
    assert s1.with_suffix(".hefra").is_file()
    assert cli._output_path(repo / "examples/demo/a.py", stage1=True, root=repo) == root / "examples/demo/a.s1"
    assert cli._output_path(tmp_path / "tool.py", stage1=True, root=repo) == root / "adhoc/tool/tool.s1"
    monkeypatch.setattr(layers, "layer_directories", lambda: ("newlayer",))
    assert cli._output_path(repo / "newlayer/demo/a.py", stage1=True, root=repo) == root / "newlayer/demo/a.s1"
    monkeypatch.setattr(build, "is_packaged_install", lambda: True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(build, "ROOT", tmp_path / "no-source-tree")
    assert cli._repo_root() is None
    assert launcher.main(["compile", str(model), "--stage1-only", "--catalog", "dual"]) == 0
    installed_s1 = tmp_path / "model.s1"
    assert verify_rns_artifact(installed_s1).context.catalog == "dual"
    assert launcher.main(["compile", str(installed_s1), "--plan", str(target)]) == 0
    assert installed_s1.with_suffix(".hefra").is_file()
    assert list((tmp_path / "xdg/hefra/stage2").glob("*.hefra"))
    assert not build.ROOT.exists()
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert cli._cache_path(None) == Path.home() / ".cache/hefra"


def test_legacy_dispatch_flags_and_reserved_names(tmp_path, monkeypatch, capsys):
    built = []
    monkeypatch.setattr(launcher, "is_packaged_install", lambda: False)

    def native(**kwargs):
        built.append(kwargs)
        return tmp_path

    monkeypatch.setattr(launcher, "build_native", native)
    with pytest.raises(SystemExit) as help_exit:
        launcher.main(["--help"])
    assert help_exit.value.code == 0 and "--extra-ext" in capsys.readouterr().out
    with pytest.raises(SystemExit) as help_exit:
        launcher.main(["compile", "--help"])
    assert help_exit.value.code == 0 and "--stage1-only" in capsys.readouterr().out
    assert not built
    assert launcher.main(["--extra-ext", "examples/demo", "--build-only"]) == 0
    script = tmp_path / "run.py"
    script.write_text("import sys\nassert sys.argv[1:] == ['inspect', '--build-only']\n", encoding="utf-8")
    assert launcher.main([str(script), "inspect", "--build-only"]) == 0
    assert [call["extra_extensions"] for call in built] == [("examples/demo",), ()]
