"""B4.7.3 integration gates, using tiny files in place of expensive native compiler/runtime calls."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from arthas.plan_server import resnet20_native as native, tools
from arthas.plan_server.decision import file_sha256, s1_identity


def test_trace_is_armed_before_warmup(monkeypatch, tmp_path):
    import os
    from benchmarks.resnet20_native import verify_gpu
    monkeypatch.setattr(os, "environ", {"HEFRA_TRACE_SERIES": "1"})
    path = tmp_path / "invoke.pftrace"
    verify_gpu.configure_trace(path)
    assert os.environ["HEFRA_TRACE_FILE"] == str(path)
    assert os.environ["HEFRA_TRACE_SERIES"] == "0"
    assert os.environ["HEFRA_TRACE_INVOKE"] == "2" and os.environ["HEFRA_TRACE_GPU"] == "1"


def test_cupti_intervals_phase_coverage_and_incomplete_diagnostics():
    from arthas.plan_server.native_trace import summarize_trace
    attrs = dict(invocation="2", cupti="1", status="0", runtime_dropped="0", gpu_dropped="0", gpu_unattributed="0")
    invoke = dict(name="Invoke", t=0, d=100, args=attrs)
    launch = dict(name="k", t=20, d=35, args=dict(kind="kernel", purpose="Dispatch", rank="0", site="10"))
    copy = dict(name="H2D", t=5, d=20, args=dict(kind="copy", parameter="4", bytes="100"))
    data = dict(incomplete=False, lanes=[dict(name="00 Session", events=[invoke]),
                                         dict(name="30 GPU 0 / S0", events=[launch, copy])])
    report = dict(cuda_plan=dict(launches_per_rank=[1]))
    summary = summarize_trace(deepcopy(data), report, {10: ("boot", 7)})
    assert summary["parameter_copy_kernel_overlap_ns"] == 5
    assert summary["no_gpu_activity_ns"] == 50 and summary["unassigned_kernels"] == 0
    assert summary["stages"] == [dict(phase="boot", number=7, rank=0, kernel_ns=35, kernels=1)]
    assert summarize_trace(deepcopy(data), report)["unassigned_kernel_ns"] == 35
    with pytest.raises(ValueError, match="unmatched"):
        summarize_trace(deepcopy(data), report, {11: ("boot", 7)})
    attrs["gpu_dropped"] = "1"
    with pytest.raises(ValueError, match="incomplete"):
        summarize_trace(data, report)


def _sha(data):
    return sha256(data).hexdigest()


@pytest.fixture
def steps(monkeypatch):
    calls = []
    monkeypatch.setattr(native, "revision", lambda: {"commit": "a"*40, "source_sha256": "b"*64})
    monkeypatch.setattr(tools, "_summarize_bundle", lambda _: {})
    monkeypatch.setattr(native, "preflight", lambda _: {"uuid": "GPU-test", "physical_device": "gpu4",
                                                        "runtime_lib": "/lib/fake.so"})

    def publish(store, model, ids):
        model.write_bytes(b"model")
        pt = _sha(b"pt")
        (store / "raw").mkdir(parents=True)
        (store / "raw" / (pt + ".bin")).write_bytes(b"pt")
        native.save(store / "manifest.json", dict(word_bytes=4, parameters=[
            dict(scope="raw", key=pt, byte_length=2), dict(scope="evk", key=ids["k"], byte_length=2)]))
        return dict(bundle_sha256=file_sha256(model), slot_bytes=4, target="1x_a800_pcie", compile_s=2,
                    options=dict(allow_research=True, residue_format="canonical_u32_le", encode_route="coeff",
                                 parameter_budget_bytes=12 << 30, parameter_residency="resident",
                                 async_queues=True, pack_slabs=True))

    def fake(work, step, module, *args, **kw):
        calls.append(step)
        work.mkdir(exist_ok=True, parents=True)
        if module == native.FULL:
            task, base = args[:2]
            s1 = base / "model.s1"
            if task == "stage1":
                native.save(s1 / "manifest.json", dict(raw_blobs=[], bootstrap={"plans": [{}]*18},
                                                       imports=[], host_pipeline=[]))
                (s1 / "program.rns.mlirbc").write_bytes(b"ML")
                (s1 / "stat-index.json").write_text("{}")
                native.save(base / "stage1.json", dict(stage1_sha256=native._root_digest(s1)))
            elif task == "audit":
                native.save(base / "audit.json", dict(numerical_status="Unknown", conditional_status="Unknown",
                                                       input_q=25, output_q=2))
            else:
                seed = args[args.index("--seed")+1]
                root = base / f"seed{seed}"
                if task == "prepare":
                    evk = str(seed).encode()
                    (root / "evk").mkdir(parents=True)
                    (root / "evk" / (_sha(evk)+".bin")).write_bytes(evk)
                    samples = []
                    for i in range(3):
                        x = f"{seed}-{i}".encode()
                        (root / f"x{i}.bin").write_bytes(x)
                        samples.append(dict(image_seed=i, nonce=43+i, input_sha256=_sha(x), encrypt_s=.1))
                    native.save(root / "prepare.json", dict(seed=seed, stage1_sha256=native._root_digest(s1),
                                                            samples=samples, ids={"k": _sha(evk)}, provision_s=1))
                elif task == "cuda":
                    plan = publish(root / "cuda-params", root / "sm80.hefra", native.read(root / "evk_content_ids.json"))
                    native.save(root / "sm80.json", plan)
                else:
                    pytest.fail(task)
        elif step == "compile":
            _, _, workspace, source = args
            decision, _, _, _ = tools.PlanServer(workspace).prepared(str(source))
            plan = publish(work / "params", work / "model.hefra", native.read(decision.evk_content_ids))
            native.save(work / "native-plan.json", dict(vm=plan, target=plan["target"]))
        elif step == "export":
            request = native.read(work / "request.json")
            samples = native.read(args[2] / "prepare.json")["samples"][:request["count"]]
            native.save(work / "pack/manifest.json", samples)
        elif step == "verify_gpu":
            assert kw["evaluator"] and "--allow-research" in args and args[args.index("--repeat")+1] == 3
            sessions = []
            for i, sample in enumerate(native.read(work / "pack/manifest.json")):
                y = bytes([i])*4*262144
                (work / "result").mkdir(exist_ok=True)
                (work / f"result/out{i}.bin").write_bytes(y)
                sessions.append(dict(**sample, output_sha256=_sha(y), invocations_completed=4, repeats_bit_exact=True,
                                     steady_samples_ms=[1, 2, 3], steady_end_to_end_samples_ms=[2, 3, 4],
                                     steady_parameter_bytes=0, initialization_parameter_bytes=4, reserved_vram_bytes=20,
                                     steady_bytes=dict(h2d_bytes=13107200, d2h_bytes=1048576,
                                                       collective_p2p_bytes=0, collective_h2d_bytes=0, collective_d2h_bytes=0)))
            native.save(work / "result/gpu.json", dict(sessions=sessions, sm=80, uuid="GPU-test",
                                                        bundle_sha256=_sha(b"model"), allow_research=True))
        elif step == "check":
            checked = native.read(work / "result/gpu.json")
            for s in checked["sessions"]:
                s.update(max_complex=1.7e-6, tail=1e-7, logits_real=[0]*10, logits_imag=[0]*10, decrypt_s=.1)
            native.save(work / "result/checked.json", checked)
        else:
            pytest.fail(step)
        return .1

    monkeypatch.setattr(native, "run_step", fake)
    return calls


def prepared(server, seed=17):
    env = server.call("prepare_workload", dict(benchmark=native.NAME, seed=seed))
    assert env["ok"], env
    w = env["result"]
    return w, {"json": dict(schema="arthas-hefra-decision/0", workload=w["id"], target=w["target"],
                            s1=dict(path=w["s1"], sha256=w["s1_sha256"]), evk_content_ids=w["evk_content_ids"])}


def test_native_registration_and_refusals(server):
    tool = next(t for t in server.list_tools() if t["name"] == "prepare_workload")
    assert native.NAME in tool["inputSchema"]["properties"]["benchmark"]["enum"]
    for bad in ({"seed": 0}, {"seed": False}, {"catalog": "dual"}, {"variant": {"blocks": 2}}):
        result = server.call("prepare_workload", dict(benchmark=native.NAME, **bad))
        assert result["errors"][0]["stage"] == "arguments"
    assert not server.call("describe_target", {"target": "cpu", "benchmark": native.NAME})["ok"]


def test_prepare_two_keys_share_audited_stage1_without_cpu(server, steps):
    a, _ = prepared(server)
    b, _ = prepared(server, 23)
    assert prepared(server)[0] == a
    assert steps == ["stage1", "audit", "prepare-17", "prepare-23"]
    assert a["id"] != b["id"] and a["evk_sha256"] != b["evk_sha256"]
    assert a["s1"] == b["s1"] and a["stage1_root_digest"] != a["s1_sha256"] == s1_identity(Path(a["s1"]))
    assert all(w["cpu_golden"] is False and "cpu" not in w and "cpu" not in w["seconds"] for w in (a, b))
    assert len(a["samples"]) == 3 and "ids" not in a


def test_native_identity_and_fixed_options(server, steps, monkeypatch):
    import hefra.stage2
    w, source = prepared(server)
    d, target, digest, identity = server.prepared(source)
    assert identity["workload"] == w["id"] and identity["allow_research"] is True
    assert identity["stage1_root_digest"] == w["stage1_root_digest"] and identity["options"] == native.OPTIONS
    assert identity["options"]["parameter_budget_bytes"] == 12 << 30
    assert target == native.TARGET and d.research
    observed = {}

    def compile_stub(s1, dest, **options):
        observed.update(options)
        dest.write_bytes(b"compiled")
        return dest

    monkeypatch.setitem(hefra.stage2.__dict__, "compile_stage2", compile_stub)
    server.compile_into(d, target, server.workspace / "bundle", native_child=True)
    assert observed["allow_research"] and observed["evk_content_ids"] == native.read(Path(w["evk_content_ids"]))
    assert all(observed[k] == v for k, v in native.OPTIONS.items())
    monkeypatch.setitem(native.OPTIONS, "parameter_budget_bytes", 11 << 30)
    assert server.prepared(source)[2] != digest


def test_wrong_workload_keys_target_options_and_research_refused(server, steps):
    a, source = prepared(server)
    b, _ = prepared(server, 23)
    for override in (dict(target="cpu"), dict(hefra_commit="wrong"), dict(workload=b["id"]),
                     dict(evk_content_ids=b["evk_content_ids"]), dict(options={"async_queues": False}),
                     dict(options={"allow_research": True}), dict(options={"parameter_residency": "auto"}),
                     dict(schema="arthas-hefra-decision/1", stage2_passes=[{"pipeline": "cse"}])):
        decision = {"json": dict(source["json"], **override)}
        assert server.call("compile", dict(decision=decision))["errors"][0]["stage"] == "decision"
    assert not server.call("measure", dict(workload=b["id"], decision=source))["ok"]
    for key, value in (("repeats", 5), ("tolerance", 1e-7), ("warmup", 0), ("devices", ["gpu1"])):
        assert server.call("measure", dict(workload=a["id"], decision=source, **{key: value}))["errors"][0]["field"] == key
    del source["json"]["workload"]
    assert not server.call("compile", dict(decision=source))["ok"]
    assert "compile" not in steps


@pytest.mark.parametrize("field", ["stat-index.json", "program.rns.mlirbc", "evk_content_ids.json", "x2.bin", "x0.bin"])
def test_workload_corruption_fails_before_compile(server, steps, field):
    w, source = prepared(server)
    root = Path(w["s1"]) if field in ("stat-index.json", "program.rns.mlirbc") else Path(w["evk_content_ids"]).parent
    (root / field).write_bytes(b"changed")
    refused = server.call("compile", dict(decision=source))
    assert not refused["ok"] and "compile" not in steps


def test_measure_reuses_cached_plan_and_checks_residency(server, steps):
    w, source = prepared(server)
    c = server.call("compile", dict(decision=source))["result"]
    m = server.call("measure", dict(decision=source, workload=w["id"], compare_direct=True))
    assert m["ok"], m
    r = m["result"]
    assert r["passed"] and r["compile_cached"] and r["numerical_status"] == "Unknown"
    assert r["params_sha256"] == c["params_sha256"] and r["digest"] == c["decision_digest"]
    assert r["median_ms"] == 3 and r["samples_ms"] == [2, 3, 4]*3 and r["max_abs_error"] > 1e-7
    assert steps.count("compile") == 1 and steps.count("cuda") == 1 and steps.count("verify_gpu") == 2
    assert all(x["arthas_matched_words"] == 262144 for x in r["direct"]["sessions"])
    from arthas.plan_server.workload import load
    bad = deepcopy(r)
    bad["sessions"][0]["steady_parameter_bytes"] = 1
    with pytest.raises(tools.ToolError, match="invalid native session"):
        native._verify_sessions(load(server.workspace, w["id"]), bad, r["plan"], r["environment"], 3)


@pytest.mark.parametrize("field", ["blob", "evk", "manifest"])
def test_cache_checks_real_bytes(server, steps, field):
    w, source = prepared(server)
    compiled = server.call("compile", dict(decision=source))["result"]
    params = Path(compiled["params"])
    if field == "manifest":
        with (params / "manifest.json").open("a") as f:
            f.write(" ")
    else:
        base = params / "raw" if field == "blob" else Path(w["evk_content_ids"]).parent / "evk"
        next(base.glob("*.bin")).write_bytes(b"!!")
    refused = server.call("compile", dict(decision=source))
    assert refused["errors"][0]["field"] == "params" and steps.count("compile") == 1


def test_verify_failure_keeps_raw_identities_without_median(server, steps, monkeypatch):
    w, source = prepared(server)
    original = native.run_step

    def fail_check(work, step, *args, **kwargs):
        if step == "check":
            raise tools.ToolError("verify", "logits or tail mismatch")
        return original(work, step, *args, **kwargs)

    monkeypatch.setattr(native, "run_step", fail_check)
    r = server.call("measure", dict(decision=source, workload=w["id"], primary_only=True))["result"]
    assert not r["passed"] and "median_ms" not in r and "tail mismatch" in r["errors"][0]["message"]
    assert len(r["sessions"]) == 1 and r["sessions"][0]["input_sha256"] == w["samples"][0]["input_sha256"]
    assert r["sessions"][0]["output_sha256"] == _sha(bytes(4*262144))


def test_direct_gpu_mismatch_reports_first_different_word(server, steps, monkeypatch):
    w, source = prepared(server)
    original = native.run_step

    def corrupt_direct(work, step, *args, **kwargs):
        seconds = original(work, step, *args, **kwargs)
        if work.name == "direct" and step == "check":
            with (work / "result/out0.bin").open("r+b") as f:
                f.seek(9)
                f.write(b"!")
        return seconds

    monkeypatch.setattr(native, "run_step", corrupt_direct)
    result = server.call("measure", dict(decision=source, workload=w["id"], primary_only=True, compare_direct=True))
    r = result["result"]
    assert not r["passed"] and "median_ms" not in r and "word 2" in r["errors"][0]["message"]


def search_source(server, *, gpus=("gpu4",), transport=None, schema="2", **options):
    w, src = prepared(server)
    target = dict(base="hefra:arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml",
                  gpus=list(gpus), transport=transport)
    src["json"].update(schema=f"arthas-hefra-decision/{schema}", target=target, options=options)
    return w, src


@pytest.mark.parametrize("options", [
    dict(parameter_residency="mixed"), dict(parameter_budget_bytes=True), dict(parameter_budget_bytes=0),
    dict(parameter_budget_bytes=81 << 30), dict(param_copy_queue=True), dict(param_copy_queue=3),
    dict(param_copy_queue=0, async_queues=False), dict(allow_research=True), dict(residue_format="canonical_u64_le"),
    dict(device="gpu4"), dict(backend="cpu"), dict(schedule_policy=dict(version=1, scope="inference", batch_limit=2))])
def test_search_rejects_invalid_decisions_before_stage2(server, steps, options):
    w, src = search_source(server, **options)
    result = server.call("compile", {"decision": src})
    assert result["errors"][0]["stage"] == "decision"
    assert "compile" not in steps


def test_schedule_reaches_compiler_and_changes_cache_key(server, steps, monkeypatch):
    import hefra.stage2
    w, src = search_source(server, schema="3", parameter_residency="auto", parameter_budget_bytes=8 << 30,
                           param_copy_queue=2)
    a = server.prepared(src)[2]
    policy = {"scope": "inference", "version": 1, "prefetch_distance": 4}
    src["json"]["options"]["schedule_policy"] = policy
    d, target, b, identity = server.prepared(src)
    assert a != b and d.options["residue_format"] == "canonical_u32_le" and d.research
    observed = {}

    def compile_stub(s1, dest, **kwargs):
        observed.update(kwargs)
        dest.write_bytes(b"test")
        return dest

    monkeypatch.setitem(hefra.stage2.__dict__, "compile_stage2", compile_stub)
    server.compile_into(d, target, server.workspace / "bundle", native_child=True)
    assert observed["parameter_budget_bytes"] == 8 << 30 and observed["param_copy_queue"] == 2
    assert observed["schedule_policy"] == identity["options"]["schedule_policy"] == policy
    assert observed["ir_dump_dir"] == server.workspace / "bundle/schedule"
    for k, v in (("version", 5), ("scope", "rank0"), ("prefetch_distance", 65), ("delete_wait", 1)):
        bad = deepcopy(src)
        bad["json"]["options"]["schedule_policy"][k] = v
        assert server.call("compile", dict(decision=bad))["errors"][0]["field"] == "options.schedule_policy"
    del src["json"]["options"]["schedule_policy"]
    assert server.prepared(src)[2] == a


def test_multirank_policy_binds_physical_order_and_forbids_copy_queue(server, steps):
    w, src = search_source(server, gpus=["gpu4", "gpu0"], transport="host_staged")
    d, path, _, _ = server.prepared(src)
    assert d.target["gpus"] == ["gpu4", "gpu0"]
    assert 'ordered_members = ["gpu4", "gpu0"]' in path.read_text()
    src["json"]["options"]["param_copy_queue"] = 1
    assert not server.call("compile", {"decision": src})["ok"]


def test_adaptive_loads_and_word_check_before_client_decrypt(server, steps, monkeypatch):
    real_step = native.run_step
    devices = [{"physical_device": "gpu4", "uuid": "GPU-A"}, {"physical_device": "gpu0", "uuid": "GPU-B"}]
    monkeypatch.setattr(native, "preflight", lambda _, search: dict(uuid="GPU-A", devices=devices,
                        peers={"gpu4->gpu0": True, "gpu0->gpu4": True}, runtime_lib="test"))
    corrupt = False

    def simulate(work, step, module, *args, **kw):
        elapsed = real_step(work, step, module, *args, **kw)
        if step == "compile":
            path = work / "native-plan.json"
            plan = native.read(path)
            plan["vm"]["cuda_plan"] = dict(parameter_residency="partial", reserved_vram_per_rank=20, transport=None,
                                               initialization_parameter_bytes=[4], steady_parameter_bytes=[8])
            native.save(path, plan)
        if step == "verify_gpu":
            assert "--adaptive" in args and args[args.index("--uuids")+1] == "GPU-A"
            path = work / "result/gpu.json"
            report = native.read(path)
            report.update(uuid="GPU-A", uuids=["GPU-A"])
            session, = report["sessions"]
            session.update(steady_parameter_bytes=8, invocations_completed=3, steady_samples_ms=[1., 1.01],
                           steady_end_to_end_samples_ms=[2., 2.2], steady_end_to_end_samples_ns=[2000000, 2200000],
                           rank_count=1, transport=0, reserved_vram_bytes_per_rank=[20])
            session["steady_bytes"]["h2d_bytes"] += 8
            if corrupt:
                output = work / "result/out0.bin"
                with output.open("r+b") as out:
                    out.seek(17)
                    out.write(b"!")
                session["output_sha256"] = file_sha256(output)
            native.save(path, report)
        return elapsed

    monkeypatch.setattr(native, "run_step", simulate)
    w, src = search_source(server, schema="3", parameter_residency="auto")
    args = dict(workload=w["id"], decision=src, primary_only=True, screen=True)
    baseline = server.call("measure", args)["result"]
    assert baseline["passed"] and baseline["samples_ms"] == [2., 2.2]
    ref_path = Path(w["evk_content_ids"]).parent / "references" / (baseline["digest"] + ".json")
    ref = native.read(ref_path)
    native.save(ref_path, dict(ref, uuids=["GPU-previous"], samples=ref["samples"] * 3))
    current = server.call("measure", args)["result"]
    new_ref = native.read(ref_path)
    assert new_ref["uuids"] == ["GPU-A"] and new_ref["directory"].startswith(current["directory"])
    src["json"]["options"]["schedule_policy"] = dict(version=1, scope="inference", prefetch_distance=1)
    assert server.call("measure", args)["errors"][0]["field"] == "reference_digest"
    args["reference_digest"] = baseline["digest"]
    checked = server.call("measure", args)["result"]
    assert checked["passed"] and checked["sessions"][0]["reference_matched_words"] == 262144
    corrupt = True
    checks = steps.count("check")
    failed = server.call("measure", args)["result"]
    assert steps.count("check") == checks and not failed["passed"]
    assert failed["mismatch"]["first_word"] == 4 and "median_ms" not in failed
