"""Offline safety gates and actual HFR0 changes for bounded CUDA policies."""
import json
import os
import shutil

import pytest

from hefra.stage2._native_async_schedule import Task, schedule
from hefra.stage2._schedule_policy import check_ranges, validate_order, validate_policy
from test_stage2_async_ranked import A, B, BROADCAST, C, U, kernel, target

POLICY = dict(version=1, scope="inference")


@pytest.mark.parametrize("bad", [dict(version=True), dict(version=2), dict(scope="boot"), dict(rank=2),
                                  dict(prefetch_distance=-1), dict(batch_limit=0), dict(batch_limit=True),
                                  dict(collective_index=2), dict(collective_lookahead=65), dict(pair_gathers=1)])
def test_controls_are_bounded(bad):
    with pytest.raises(ValueError, match="schedule_policy"):
        validate_policy({**POLICY, "prefetch_distance": 2, **bad})


def test_validate_order_rejects_cycles_reuse_and_bad_rank():
    reader = Task("launch", 0, (), {0: 0})
    reload = Task("load", 0, (0, 1))
    reader.waits, reload.waits = (reload,), (reader,)
    with pytest.raises(ValueError, match="task 0.*cycle"):
        validate_order([reader, reload], [reader], 1, {})
    reader.waits = reload.waits = ()
    with pytest.raises(ValueError, match="slot 0 reused"):
        validate_order([Task("load", 0, (0, 0)), reader, reload], [reader], 1, {})
    with pytest.raises(ValueError, match="rank 2"):
        validate_order([Task("launch", 2, ())], (), 2, {})
    with pytest.raises(ValueError, match="out-of-order HCG"):
        schedule([[("collective", 1)]], [], [{}], target("p2p"), [], [], [BROADCAST, BROADCAST])
    with pytest.raises(ValueError, match="collective_index"):
        schedule([[C]], [], [{}], target("p2p"), [], [], [BROADCAST],
                 schedule_policy=dict(POLICY, collective_index=1, collective_lookahead=0))


def test_preserve_order_keeps_wait_and_reports_fork():
    r = {}
    tasks, _, _, _ = schedule([[A, C, B, U]], [], [{}], target("p2p"), [], [], [BROADCAST],
                              schedule_policy=dict(POLICY, collective_lookahead=0, collective_index=0), report=r)
    comm = next(t for t in tasks if t.kind == "collective")
    consumer = next(t for t in tasks if t.rank == 0 and comm in t.waits)
    assert tasks.index(consumer) > tasks.index(comm)
    assert r["changed_forks"] == 1 and r["changes"][0]["changed_kernels"] == ["U"]


def test_prefetch_moves_only_after_last_reader(tmp_path):
    a = kernel("first", 0, (2, 0, 8, 0))
    b = kernel("second", 0, (2, 0, 8, 0))
    r = {}
    tasks, _, _, _ = schedule([[a], [A, U], [b]], [], [{0: 0}, {}, {1: 0}], target("p2p"),
                              [{"byte_length": 8}]*2, [8], [], schedule_policy=dict(POLICY, prefetch_distance=0,
                              batch_limit=1), report=r, dump_dir=tmp_path)
    assert r["moved_loads"] == 1 and r["split_batches"] == 1
    load = tasks[-2]
    assert load.kind == "load" and load.waits == (tasks[1],) and load in tasks[-1].waits
    rows = [json.loads(x) for x in (tmp_path / "tasks.jsonl").read_text().splitlines()]
    assert rows[-2]["waits"] == [1] and rows[-1]["waits"] == [3, 4]


def test_batch_limit_counts_sites_per_rank_submission():
    """The runtime splits one VM range by (rank, queue); the limit is about each of those submissions."""
    launches = [(True, None, 0, 0)] + [(False, None, rank, 0) for rank in (0, 1, 0, 0, 1)]
    infer = [("hal.dispatch_range_async", 1, 2, 1, 2), ("param.load_slot_async", 0, 0, 0, 2, 3),
             ("hal.dispatch_range_async", 3, 3, 3, 1)]
    assert check_ranges(infer, launches, 2) == dict(vm_ranges=2, vm_range_max_sites=3, cross_rank_ranges=2,
                                                    rank_submission_max_sites=2)
    with pytest.raises(ValueError, match="batch_limit 1.*rank 0.*2 sites"):
        check_ranges(infer, launches, 1)
    assert check_ranges([], launches, 1)["vm_ranges"] == 0


@pytest.mark.skipif(os.getenv("HEFRA_TEST_NATIVE") != "1" or not shutil.which(os.getenv("HEFRA_NVCC", "nvcc")),
                    reason="offline CUDA compiler required")
@pytest.mark.parametrize("ranks", [1, 2])
def test_physical_policy_round_trip(tmp_path, ranks):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    from test_m0_golden import U32
    from test_m2_multigpu_golden import _m2_target, _m2_trace

    s1 = tmp_path / "program.s1"
    _m2_trace(s1, U32, overlap=False, u32_profile="lazy30")
    keys = json.loads((s1 / "manifest.json").read_bytes())["evks"]
    ids = {e["key_name"]: f"{i+1:064x}" for i, e in enumerate(keys)}
    hw = _m2_target(tmp_path, 80, ranks, "p2p" if ranks > 1 else None)

    def emit(name, **options):
        report = {}
        bundle = compile_stage2_cuda(s1, tmp_path / (name+".hefra"), hw_query=hw,
                                     evk_content_ids=ids, residue_format=U32,
                                     async_queues=True, fuse_pointwise_nvptx=False, report=report,
                                     ir_dump_dir=tmp_path/name, **options)
        assert inspect_bundle(bundle)["plans"]["2"]["metadata"]["resources"]["target_sm"] == 80
        assert all((tmp_path/name/f).stat().st_size > 0 for f in (
            "logical.flow.mlir", "logical.stream.mlir", "scheduled.stream.mlir", "scheduled.hal.mlir", "tasks.jsonl"))
        assert len(report["cuda_plan"]["launches_per_rank"]) == ranks
        return bundle.read_bytes(), report

    base, before = emit("base")
    changed, after = emit("policy", schedule_policy=dict(POLICY, batch_limit=2, pair_gathers=False,
                                                        collective_lookahead=0, prefetch_distance=0))
    replay, again = emit("replay")
    # One site per rank and submission, whatever HAL then does with the VM commands.
    _, single = emit("single", schedule_policy=dict(POLICY, batch_limit=1))
    stream, ranges = single["schedule"], single["schedule"]["dispatch_ranges"]
    assert stream["max_batch_sites"] == ranges["rank_submission_max_sites"] == 1
    assert ranges["vm_range_max_sites"] <= ranks
    assert ranges["vm_ranges"] + ranges["cross_rank_ranges"] == stream["tasks"]["dispatch"]
    assert before["schedule"]["dispatch_ranges"]["rank_submission_max_sites"] > 1
    assert after["schedule"]["dispatch_ranges"]["rank_submission_max_sites"] == 2
    assert base == replay != changed and before == again
    assert after["schedule"]["split_batches"] > 0 and after["schedule"]["changes"]
    assert before["schedule"]["tasks_sha256"] != after["schedule"]["tasks_sha256"]
    assert sum(after["cuda_plan"]["steady_parameter_bytes"]) > 0
    if ranks == 2:
        assert after["schedule"]["ungrouped_sources"] == before["schedule"]["paired_sources"] > 0
    else:
        # Reject a legal policy when the target cannot hold even the persistent roots.
        tiny = tmp_path / "too-small.toml"
        tiny.write_text(hw.read_text().replace("85_899_345_920", "1024"))
        assert tiny.read_bytes() != hw.read_bytes()
        with pytest.raises(ValueError, match="exceed GPU memory capacity"):
            compile_stage2_cuda(s1, tmp_path / "too-small.hefra", hw_query=tiny, evk_content_ids=ids,
                                residue_format=U32, async_queues=True, fuse_pointwise_nvptx=False,
                                schedule_policy=dict(POLICY, batch_limit=2))
        assert not (tmp_path / "too-small.hefra").exists()
