"""Synthetic compiler tests; no native library, CUDA or NCCL execution."""
from dataclasses import replace
from hashlib import sha256
import importlib.machinery
import json
from pathlib import Path
import struct
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "targets"
PKG = "_stage2_fixture_package"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "python-core")]
package.__spec__ = importlib.machinery.ModuleSpec(PKG, None, is_package=True)
sys.modules[PKG] = package

from _stage2_fixture_package.stage2 import (  # noqa: E402
    CompileError, Evk, KernelProvider, OnlineContract, RnsOp, RnsProgram, Tensor,
    compile_plan, fuse_pointwise, inject_topology, inspect_bundle, lower_to_flow,
    lower_to_hal, lower_to_vm, plan_plain_encoding, read_bundle, schedule, write_bundle,
)
from _stage2_fixture_package.stage2.bundle_emit import HEADER, Kind, TOC_ENTRY, encode_bundle
from _stage2_fixture_package.stage2.encode_plan import fits_i64, ntt_residues
from _stage2_fixture_package.stage2.ir import Buffer, FlowOp, FlowProgram, StreamEvent, canonical_json, launch
from _stage2_fixture_package.stage2.scheduler import BudgetError, ScheduleCycle, pack_arena, topological_sort
from _stage2_fixture_package.stage2.sharding import U32, U64, approval_record, evk_spans, select_residue_format


SCALE = "4030000000000000"
Q = tuple(f"q{i}" for i in range(5))
P = ("p",)
PRIMES = dict(zip(Q+P, (17, 41, 73, 89, 97, 113)))


def root4(m):
    return next(i for i in range(2, m) if pow(i, 4, m) == m-1)


def query(name, placement=None, profile=None):
    return inject_topology(TARGETS / name, profile or TARGETS / "default_profile.toml", placement)


def program(inputs, ops, outputs, primes=PRIMES):
    return RnsProgram(2, primes, Q, P, inputs, ops, outputs, "test-ctx", "Proven Safe",
                      {q: root4(m) for q, m in primes.items()} if all(m < 200 for m in primes.values()) else {})


def ks_graph(basis=Q, blocks=None, batch=1, **attrs):
    blocks = blocks or {0: basis[:2], 3: basis[2:]}
    key = Evk("relin-v1", tuple(blocks), Q + P, ("s^2", "s"))
    x = Tensor("x", basis, "coeff", batch=batch)
    results = tuple(Tensor(f"y{i}", basis, "coeff", batch=batch) for i in range(2))
    return program((x,), (RnsOp("rns.evk_ref", outputs=(Tensor("key", basis + P),), attrs={"evk": key}),
                           RnsOp("rns.key_switch_inner", ("x", "key"), results,
                                 dict(active_digit_ids=tuple(blocks), digit_blocks=blocks,
                                      direction=key.direction, **attrs))), tuple(t.name for t in results))


def named(flow, kernel):
    return [o for o in flow.ops if o.attrs.get("kernel") == kernel]


@pytest.mark.parametrize("transport", ["p2p", "host_staged"])
@pytest.mark.parametrize("mode", ["A", "B"])
def test_v100_keyswitch(transport, mode, tmp_path):
    target = tmp_path / "4x_v100_pcie.toml"
    text = (TARGETS / target.name).read_text()
    if transport == "host_staged":
        text = text.replace('transport = "p2p"', 'transport = "host_staged"').replace('peer_access = true', 'peer_access = false')
    target.write_text(text)
    hw = inject_topology(target, TARGETS / "default_profile.toml")
    kwargs = {"P_local": (P, (), (), ())} if mode == "B" else {}
    p = ks_graph(**kwargs)
    flow = lower_to_flow(p, hw, key_switch_mode=mode)
    assert flow.metadata["residue_format"] == U32
    assert flow.metadata["output_layouts"]["y0"] == (("q0", "q1"), ("q2",), ("q3",), ("q4",))
    evk = [op for op in flow.ops if op.attrs.get("scope") == "evk"]
    if mode == "A":
        zero = named(flow, "fill_zero")
        assert len(zero) == 2 and all(b.size == 2 * 4 * len(Q+P) * 4 for o in zero for b in o.outputs)
        assert [(o.attrs["digit_ids"], o.attrs["targets"]) for o in evk] == [((0,), Q+P), ((3,), Q+P)]
        assert len(named(flow, "mod_add")) == 12
    else:
        assert not named(flow, "mod_add") and not named(flow, "fill_zero")
        assert len(evk) == 8 and {o.attrs["targets"] for o in evk} == {(Q[0], Q[1], P[0]), (Q[2],), (Q[3],), (Q[4],)}
    assert len(named(flow, "mod_down")) == 8
    all_values = {b.name: b for o in flow.ops for b in o.outputs}
    assert all(all_values[o.inputs[0]].basis[-1:] == P for o in named(flow, "mod_down"))
    assert not any(o.op == "flow.collective" for o in flow.ops)
    stream = schedule(flow, hw)
    if transport == "host_staged":
        ready = {e.id for e in stream.events if e.attrs.get("stage") == "chunk_ready"}
        transfers = [e for e in stream.events if e.attrs.get("stage") == "chunk_free"]
        assert transfers and all(ready.intersection(e.deps) for e in transfers)
        assert stream.metadata["pinned_bytes"] > 0
        with pytest.raises(BudgetError, match="pinned staging"):
            schedule(flow, hw, pinned_budget=1)
    else:
        assert not stream.metadata["pinned_bytes"]
        assert any(e.attrs.get("route") == "p2p" for e in stream.events)


def test_evk_non_nested_spans():
    evk = Evk("k", (1, 5, 7), Q+P, ("s^2", "s"))
    # Two contiguous Q primes and a P tail; a later, non-nested layer with holes.
    row = 4 * 4 * 2
    assert evk_spans(evk, (5,), ("q0", "q1", "p"), 4, 4) == ((6*row, 2*row, 0), (11*row, row, 2*row))
    assert evk_spans(evk, (7,), ("q1", "q3", "p"), 4, 4) == tuple(((12+i)*row, row, j*row)
                                                                    for j, i in enumerate((1, 3, 5)))
    assert evk_spans(evk, (1, 5), Q+P, 4, 4) == ((0, 12*row, 0),)


def test_dual_rescale_uses_updated_second_top():
    hw = query("4x_v100_pcie.toml")
    p = program((Tensor("x", Q, "coeff", 2, SCALE),),
                (RnsOp("rns.rescale_basis", ("x",), (Tensor("y", Q[:3], "coeff", 2, SCALE),)),), ("y",))
    flow = lower_to_flow(p, hw)
    steps = named(flow, "rescale_last")
    assert flow.metadata["feature_bits"] == 1 and not named(flow, "intt")
    first = [o for o in steps if o.attrs["step"] == 0]
    second = [o for o in steps if o.attrs["step"] == 1]
    assert {o.attrs["dropped_prime"] for o in first} == {"q4"}
    assert {o.attrs["dropped_prime"] for o in second} == {"q3"}
    assert all("scale_bits" not in o.attrs for o in first)
    assert all(o.attrs["scale_bits"] == SCALE for o in second)
    updated_top, = [b.name for o in first for b in o.outputs if b.basis == ("q3",)]
    broadcasts = [o for o in flow.ops if o.op == "flow.tensor.transfer" and o.inputs == (updated_top,)]
    assert broadcasts and all(o.inputs[1] in {b.name for f in broadcasts for b in f.outputs} for o in second)
    bad = replace(p, ops=(replace(p.ops[0], outputs=(Tensor("y", (*Q[:2], "p"), "coeff", 2),)),))
    with pytest.raises(CompileError, match="unsupported rescale"):
        lower_to_flow(bad, hw)


def test_batch_and_explicit_keyswitch():
    hw = query("2x_h100_nvlink.toml")
    p = ks_graph(batch=3)
    flow = lower_to_flow(p, hw, batch_parallel=True)
    assert flow.metadata["output_layouts"]["y0"] == ((0, 1), (2,))
    assert not [o for o in flow.ops if o.op in ("flow.tensor.transfer", "flow.collective")]
    assert {b.batch for o in named(flow, "key_switch_inner") for b in o.outputs} == {1, 2}
    x = Tensor("x", Q, "coeff")
    t = Q + P
    evk = Evk("k", (2,), t, ("s", "s"))
    explicit = program((x,), (
        RnsOp("evk_ref", outputs=(Tensor("k", t),), attrs={"evk": evk}),
        RnsOp("mod_up", ("x",), (Tensor("c", t, "coeff"),), {"digit_idx": 2, "source_basis": Q}),
        RnsOp("ntt", ("c",), (Tensor("n", t),)),
        RnsOp("key_switch_inner", ("n", "k"), (Tensor("u", t), Tensor("v", t)),
              {"active_digit_ids": (2,), "direction": evk.direction}),
        RnsOp("intt", ("u",), (Tensor("z", t, "coeff"),)),
        RnsOp("mod_down", ("z",), (Tensor("y", Q, "coeff"),)),
    ), ("y",))
    flow = lower_to_flow(explicit, hw)
    assert len(named(flow, "mod_up")) == 1
    assert len(named(flow, "mod_down")) == 2
    schedule(flow, hw)


def test_width_is_selected_from_every_actual_prime(tmp_path):
    hw = query("1x_a800_pcie.toml")
    p = ks_graph()
    for q in (Q[-1], P[0]):
        large = replace(p, primes=p.primes | {q: (1 << 30) + 3})
        assert lower_to_flow(large, hw).metadata["residue_format"] == U64
    assert lower_to_flow(p, hw, supports_u32=False).metadata["elem_bytes"] == 8
    assert select_residue_format(PRIMES, Q, P, True) == (U32, 4)


def test_eight_rank_u32_adversarial_sum(tmp_path):
    ranks = [f"gpu{i}" for i in range(8)]
    text = 'schema_version = 1\nname = "8-rank-u32"\n'
    for d in ranks:
        text += f'''\n[[devices]]
id = "{d}"
backend = "cuda"
exec_targets = ["cuda-sm90"]
node_id = 0
profile = "u32"
limits = {{memory_bytes = 1048576, compute_units = 10, queues = 3, shared_mem_per_block = 65536}}
'''
    text += f'\n[[collective_domains]]\nid="gpu_mesh"\ntransport="nccl"\nordered_members={json.dumps(ranks)}\n'
    target = tmp_path / "8x_u32.toml"
    target.write_text(text)
    hw = inject_topology(target)
    m = 1_073_741_689
    assert 8*(m-1) > 2**32 - 1
    assert ((8*(m-1)) & (2**32 - 1)) % m != 8*(m-1) % m
    p = ks_graph()
    p = replace(p, primes=PRIMES | {"p": m}, roots={})  # Only the P prime needs widening.
    flow = lower_to_flow(p, hw)
    reduce, = [o for o in flow.ops if o.op == "flow.collective" and o.attrs["op"] == "all_reduce_mod"]
    assert reduce.attrs["acc_width"] == 64 and reduce.attrs["basis"] == Q+P
    widened = named(flow, "zero_extend_u32_to_u64")
    assert len(widened) == 8 and len(named(flow, "mod_reduce")) == 8
    stream = schedule(flow, hw)
    for op in widened:
        w = op.outputs[0]
        assert w.size == 2*4*len(Q+P)*8
        assert stream.ledger[op.device]["comm_buffers"] >= 2*w.size  # send and receive overlap
        assert stream.ledger[op.device]["peak_bytes"] >= 2*w.size
    broken = replace(flow, ops=[replace(o, attrs=o.attrs | {"acc_width": 32, "elem_format": U32})
                                if o is reduce else o for o in flow.ops])
    with pytest.raises(CompileError, match="overflow proof"):
        schedule(broken, hw)


def encoding_fixture(tmp_path, overflow=False, dynamic=False):
    profile = tmp_path / "profile.toml"
    profile.write_text((TARGETS / "default_profile.toml").read_text() + '''
[kernels.h100_sxm.coeff_gpu]
latency_us = 0.000001
us_per_limb_at_log_n_16 = 0.000001
''')
    # The example H100 topology omits the host link for gpu1; make both move
    # estimates finite for this cost-model fixture.
    path = tmp_path / "2x_h100_nvlink.toml"
    path.write_text((TARGETS / path.name).read_text() + '''
[[links]]
src = "cpu"
dst = "gpu1"
transport = "pcie"
peer_access = false
profile_key = "pcie5_x16"
''')
    hw = inject_topology(path, profile)
    a = {"E_enc_allow": 0.01, "max_abs_bound": 1}
    raw = Tensor("raw", raw_bytes=16)
    high = Tensor("high", Q, scale_bits=SCALE)
    low = Tensor("low", Q[:2], scale_bits=SCALE)
    if dynamic:
        ops, ins = (), (raw,)
    else:
        desc = {"raw": bytes(16), "coefficients": (-(1 << 63), -2, (1 << 63) if overflow else 3, 0)}
        ops, ins = (RnsOp("raw_ref", outputs=(raw,), attrs=desc),), ()
    ops += (RnsOp("encode_ckks", ("raw",), (low,), a), RnsOp("encode_ckks", ("raw",), (high,), a),
            RnsOp("poly_add", ("high", "high"), (replace(high, name="sum"),)),
            RnsOp("poly_neg", ("sum",), (replace(high, name="neg"),)))
    return program(ins, ops, ("low", "high", "neg")), hw


def test_auto_mixed_encoding_and_exact_materialization(tmp_path):
    p, hw = encoding_fixture(tmp_path)
    flow = lower_to_flow(p, hw)
    plan = plan_plain_encoding(fuse_pointwise(flow), hw, p)
    routes = plan.metadata["encoding_routes"]
    assert routes["low"]["route"] == "offline_rns"
    # 5 limbs on 2 devices -> 3 + 2, which beats transferring both RNS slices.
    assert routes["high"]["route"] == "coeff_gpu"
    assert routes["high"]["preparations"] == {"gpu0": 1, "gpu1": 1}
    assert "flow.encode_plain" in flow.to_mlir() and "#hefra.dist.layout" in flow.to_mlir()
    assert "flow.executable" in plan.to_mlir()
    fused = [op for op in plan.ops if op.attrs.get("fused_count") == 2]
    assert {op.device for op in fused} == {"gpu0", "gpu1"}
    assert all(op.attrs["smem"] == 0 and len(op.attrs["grid"]) == len(op.attrs["block"]) == 3 for op in fused)
    assert {scope for scope, _ in plan.param_blobs} == {"pt", "coeff"}
    coeffs = struct.unpack("<4q", next(v for (scope, _), v in plan.param_blobs.items() if scope == "coeff"))
    assert coeffs == (-(1 << 63), -2, 3, 0)
    offline = plan_plain_encoding(flow, hw, p, policy="offline_rns")
    for op in offline.ops:
        if op.attrs.get("scope") == "pt":
            mod = p.primes[op.outputs[0].basis[0]]
            psi = root4(mod)
            slow = [sum(c*pow(psi, (2*k+1)*i, mod) for i, c in enumerate(coeffs)) % mod for k in (0, 2, 1, 3)]
            assert ntt_residues(coeffs, mod, psi) == slow
            assert list(struct.unpack_from("<4I", offline.param_blobs["pt", op.attrs["key"]])) == slow
    stream = schedule(plan, hw)
    assert all(stream.buffers[n].kind == "external" for n in stream.outputs)


def test_encoding_overflow_and_dynamic_contract(tmp_path):
    assert fits_i64((-(1 << 63), (1 << 63)-1))
    assert not fits_i64((-(1 << 63)-1,)) and not fits_i64(((1 << 63),))
    p, hw = encoding_fixture(tmp_path, overflow=True)
    assert {d["route"] for d in compile_plan(p, hw).metadata["encoding_routes"].values()} == {"offline_rns"}
    with pytest.raises(CompileError, match="signed i64"):
        compile_plan(p, hw, encoding={"policy": "coeff_gpu"})
    p, hw = encoding_fixture(tmp_path, dynamic=True)
    flow = lower_to_flow(p, hw)
    contracts = {(n, d): OnlineContract(0.01, 2, SCALE, 1, "fft/exact-integers/v1", 80, 16)
                 for n in ("low", "high") for d in ("gpu0", "gpu1")}
    stream = compile_plan(p, hw, encoding={"policy": "offline_rns", "online_contracts": contracts})
    assert {d["route"] for d in stream.metadata["encoding_routes"].values()} == {"online_gpu"}
    assert not stream.param_blobs and not any(e.op == "stream.param.load" for e in stream.events)
    assert len(stream.inputs) == 1 and stream.buffers[stream.inputs[0]].kind == "external"
    for e in stream.events:
        if e.attrs.get("kernel") == "online_gpu":
            assert any(s.id in e.deps and s.attrs.get("route") == "h2d" for s in stream.events)
            assert any(stream.buffers[n].size == 80 for n in e.writes)
    for change in ({"E_enc": 0.011}, {"integer_identity": "different"}):
        bad = contracts | {("high", "gpu1"): replace(contracts["high", "gpu1"], **change)}
        with pytest.raises(CompileError, match="contract"):
            plan_plain_encoding(flow, hw, p, online_contracts=bad)


def test_slot_cycle_expansion_readers_and_budget():
    hw = query("1x_a800_pcie.toml")
    p = ks_graph(blocks={0: Q[:1], 2: Q[1:3], 5: Q[3:]})
    flow = lower_to_flow(p, hw)
    with pytest.raises(ScheduleCycle):
        topological_sort((StreamEvent(0, "load", (("gpu0", 1),), (), (), (1,)),
                         StreamEvent(1, "use", (("gpu0", 0),), (), (), (0,))))
    stream = schedule(flow, hw, slots=2)
    assert stream.metadata["slot_counts"] == {"gpu0": 3}
    assert "cycle" in stream.metadata["scheduler_diagnostics"][0]
    budget = stream.ledger["gpu0"]["peak_bytes"] - 1
    chunked = schedule(flow, hw, slots=2, budgets={"gpu0": budget})
    assert chunked.metadata["slot_counts"] == {"gpu0": 2}
    assert any("digit-chunked" in d for d in chunked.metadata["scheduler_diagnostics"])
    assert any(e.attrs.get("kernel") == "mod_add_partial" for e in chunked.events)
    assert chunked.ledger["gpu0"]["peak_bytes"] <= budget
    assert all(b.kind == "external" and n not in stream.arena_offsets for n, b in stream.buffers.items() if n in stream.outputs)
    with pytest.raises(BudgetError, match="peak VRAM"):
        schedule(flow, hw, slots=2, budgets={"gpu0": 1})

    b = lambda n: Buffer(n, "gpu0", 512)
    ref = lambda n: FlowOp("flow.param.ref", (), (b(n),), "gpu0",
                           {"scope": "pt", "key": n, "spans": ((0, 512, 0),)})
    dispatch = lambda n, src: FlowOp("flow.dispatch", (src,), (b(n),), "gpu0", {"kernel": "user", **launch(128)})
    reads = FlowProgram([ref("p"), dispatch("a", "p"), dispatch("b", "p"), ref("q"), dispatch("c", "q")],
                        (), ("a", "b", "c"), flow.metadata)
    st = schedule(reads, hw, slots=1)
    old, new = [e for e in st.events if e.op == "stream.param.load"]
    assert old.writes == new.writes
    readers = {e.id for e in st.events if old.id in e.deps and e.op == "stream.cmd.dispatch"}
    assert len(readers) == 2 and readers <= set(new.deps)
    text = st.to_mlir()
    assert "!stream.resource<slot>" in text and "stream.timepoint.join" in text and "stream.cmd.execute" in text


def test_cross_queue_arena_and_sync_host_call():
    a, b = (Buffer(n, "gpu0", 256) for n in ("a", "b"))
    events = (StreamEvent(0, "produce", (("gpu0", 0),), (), ("a",), ()),
              StreamEvent(1, "consume", (("gpu0", 1),), ("a",), (), (0,)),
              StreamEvent(2, "next", (("gpu0", 0),), (), ("b",), (0,)))
    table = {"a": a, "b": b}
    offsets, _ = pack_arena(events, table)
    assert offsets["a"] != offsets["b"]
    offsets, _ = pack_arena((*events[:2], replace(events[2], deps=(0, 1))), table)
    assert offsets["a"] == offsets["b"]
    hw = query("1x_a800_pcie.toml")
    metadata = lower_to_flow(ks_graph(), hw).metadata
    flow = FlowProgram([FlowOp("flow.ext_call", ("a",), (Buffer("v", "cpu", 256, "host"),), "cpu",
                               {"callee": "bench_summary", "side_effect": "io"}),
                        FlowOp("flow.tensor.transfer", ("v",), (b,), "gpu0", {"route": "h2d"})],
                       (replace(a, kind="external"),), ("b",), metadata)
    s = schedule(flow, hw)
    d2h, wait, call, h2d = s.events
    assert d2h.attrs["route"] == "d2h" and d2h.id in wait.deps and wait.op == "stream.timepoint.await"
    assert wait.id in call.deps and call.id in h2d.deps and h2d.reads == call.writes
    assert "bench_summary" in lower_to_vm(lower_to_hal(s)).to_mlir()


def test_opaque_layout_and_actual_binary_approval(tmp_path):
    x = Tensor("x", Q[:4], components=2, scale_bits=SCALE)
    a = replace(x, name="a", basis=Q[:2])
    b = replace(x, name="b", basis=Q[2:3])
    path = tmp_path / "provider.cubin"
    path.write_bytes(b"fixture CUBIN v1")
    provider = KernelProvider(path, "run", "cuda-sm90", U32, "f"*64, (x,), (a, b), workspace=70,
                              persistent_tables=90)
    attrs = dict(callee="research.drop.v1", contract_sha256=provider.contract_sha256,
                 numerical_transfer_sha256="a"*64, numerical_precondition_proven=True)
    p = program((x,), (RnsOp("opaque_call", ("x",), (a, b), attrs),), ("a", "b"))
    opts = dict(providers={attrs["callee"]: provider}, allow_research=True)
    hw = query("2x_h100_nvlink.toml")
    flow = lower_to_flow(p, hw, **opts)
    assert flow.metadata["output_layouts"] == {"a": (Q[:2], ()), "b": ((), Q[2:3])}
    assert flow.metadata["numeric_conclusion"] == "Unknown" and flow.metadata["unknown_outputs"] == ["a", "b"]
    assert len([o for o in flow.ops if o.op == "flow.extern_kernel"]) == 1
    assert not [o for o in flow.ops if o.op == "flow.ext_call"]
    s = schedule(flow, hw)
    assert s.ledger["gpu0"]["library_workspace"] == 70 and s.ledger["gpu0"]["persistent_tables"] == 90
    bundle = tmp_path / "research.hefra"
    # Synthetic bytes exercise real packaging/digest binding, not GPU execution.
    write_bundle(bundle, {"research": s}, native_link=lambda sym, dev, targets, _ir, _attrs:
                 (targets[0], b"fixture " + sym.encode()))
    with pytest.raises(CompileError, match="feature_bits"):
        inspect_bundle(bundle)
    files = read_bundle(bundle, allow_research=True)
    assert any(entry.kind == Kind.CUDA_CUBIN and entry.data == path.read_bytes() for entry in files.values())
    assert inspect_bundle(bundle, allow_research=True)["plans"]["research"]["metadata"]["native_link_complete"]
    placement = tmp_path / "placement.toml"
    template = '''schema_version=1
[placements.a]
domain="gpu_mesh"
kind="shard"
axis="limb"
rank_map={}
'''
    placement.write_text(template.format('[["q0"], ["q1"]]'))
    hw_rebalanced = query("2x_h100_nvlink.toml", placement)
    f = lower_to_flow(p, hw_rebalanced, **opts)
    assert f.metadata["output_layouts"] == {"a": (("q0",), ("q1",)), "b": ((), Q[2:3])}
    placement.write_text(template.format('[["q0","q1"], ["q2","q3"]]'))
    with pytest.raises(CompileError, match="stale"):
        lower_to_flow(p, query("2x_h100_nvlink.toml", placement), **opts)
    approval = approval_record(provider, path.read_bytes(), context_id=p.context_id, params={},
                               numerical_transfer_sha256=attrs["numerical_transfer_sha256"])
    f = lower_to_flow(p, hw, **opts, approvals=(approval,))
    assert f.metadata["numeric_conclusion"] == "Proven Safe"
    path.write_bytes(b"fixture CUBIN v2")
    f = lower_to_flow(p, hw, **opts, approvals=(approval,))
    assert f.metadata["numeric_conclusion"] == "Unknown" and not f.metadata["opaque_calls"][0]["approved"]
    with pytest.raises(CompileError, match="not authorized"):
        lower_to_flow(p, hw, providers=opts["providers"])


def test_bundle_layout_roundtrip_and_fail_closed(tmp_path):
    p, hw = encoding_fixture(tmp_path)
    stream = compile_plan(p, hw)
    path = tmp_path / "mixed.hefra"
    with pytest.raises(CompileError, match="unresolved native"):
        write_bundle(path, {"mixed": stream})
    write_bundle(path, {"mixed": stream, "same": stream}, require_native=False)
    image = path.read_bytes()
    assert HEADER.size == TOC_ENTRY.size == 64
    _, _, _, _, _, count, _ = struct.unpack_from("<4sHHQQII", image)
    assert struct.unpack_from("<4sHHQQII", image) == (b"HFR0", 1, 0, len(image), 64, 15, 0)
    toc_end = 64 + count*64
    assert image[32:64] == sha256(image[64:toc_end]).digest()
    for offset in range(64, toc_end, 64):
        kind, id_, start, size, align, flags = struct.unpack_from("<IIQQII", image, offset)
        assert 1 <= kind <= 9 and id_ and align == 64 and not flags and start % align == 0
        assert image[offset+32:offset+64] == sha256(image[start:start+size]).digest()
    report = inspect_bundle(path)
    assert report["toc_count"] == count
    plan = report["plans"]["mixed"]
    assert plan["h2d_bytes"] == stream.metadata["h2d_bytes"]
    assert plan["peak_vram"]["gpu0"] == stream.ledger["gpu0"]["peak_bytes"]
    assert plan["encoding_routes"]["high"]["route"] == "coeff_gpu" and plan["imports"]
    assert "hal.command_buffer.dispatch" in lower_to_hal(stream).to_mlir()
    sections = list(read_bundle(path).values())
    assert encode_bundle(sections) == image
    corrupt = bytearray(image)
    corrupt[64+32] ^= 1
    path.write_bytes(corrupt)
    with pytest.raises(CompileError, match="TOC SHA-256"):
        inspect_bundle(path)
    plan_meta = next(i for i, s in enumerate(sections) if s.kind == Kind.PLAN_META)
    original = sections[plan_meta]
    for bit in (2, 4, str(1 << 61)):
        sections[plan_meta] = replace(original, data=canonical_json(json.loads(original.data) | {"feature_bits": bit}))
        path.write_bytes(encode_bundle(sections))
        with pytest.raises(CompileError, match="feature_bits"):
            inspect_bundle(path)
    # Keep hashes valid while making two sections overlap.
    corrupt = bytearray(image)
    corrupt[128+8:128+64] = corrupt[64+8:64+64]
    corrupt[32:64] = sha256(corrupt[64:toc_end]).digest()
    path.write_bytes(corrupt)
    with pytest.raises(CompileError, match="overlapping"):
        inspect_bundle(path)
    bad_path = replace(stream, metadata=stream.metadata | {"leak": "/tmp/weights.raw"})
    with pytest.raises(CompileError, match="absolute paths"):
        write_bundle(path, {"mixed": bad_path}, require_native=False)
