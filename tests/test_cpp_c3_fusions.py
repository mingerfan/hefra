"""C3 differential tests. No driver; the only full D3 handoff is SIGNED512."""
from hashlib import sha256
from io import BytesIO
import os
from statistics import median
from time import perf_counter_ns

import pytest

from hefra.stage2._native_fusion import FusionPolicy
from test_stage2_cancel_ntt import _roundtrip
from test_stage2_cuda import TARGET, U32, U64
from test_stage2_mac_tree import _chain, _module as mac_module
from test_stage2_madd import _module as madd_module
from test_stage2_multigpu import OFFLINE, _verify
from test_stage2_ntt_crt import _CTX, _U32, _U64, _window

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
_BACKEND = 'HEFRA_COMPILER_BACKEND'


@pytest.fixture
def shadow(monkeypatch):
    from hefra.mlir import create_context, ir
    monkeypatch.setenv(_BACKEND, 'shadow')
    with create_context(), ir.Location.unknown():
        yield


def _placed(m):
    from hefra.mlir import ir
    m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
    return m


def _calls(m):
    from hefra.stage2._native_mlir import _block, _host
    assert m.operation.verify() and 'hefra.c3_' not in str(m)
    return [op.operation for op in _block(_host(m)).operations if op.operation.name == 'flow.dispatch']


def test_cancel_edges_and_reports(shadow):
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    for options in (dict(source=''), dict(source='%s = builtin.unrealized_conversion_cast %x : !c to !c'),
                    dict(forward='{hefra.scale=2.0:f64}'), dict(inverse='{affinity="bad"}'),
                    dict(inverse='{flow.affinity=#flow.device_affinity<@gpu0,[1]>}')):
        m = _placed(_roundtrip(**options))
        before = str(m)
        assert cancel_inverse_pairs(m, mode='on') == 0 and str(m) == before
    m = _roundtrip(extra='%j = rns.intt %n : (!n) -> !c', result='%i, %j : !c, !c')
    stats = {}
    assert cancel_inverse_pairs(m, mode='auto', stats=stats) == 2
    assert stats == dict(pairs_deleted=1, bypasses_deleted=1, intts_erased=2, ntts_erased=1)
    assert 'rns.ntt' not in str(m) and not _calls(m)


@pytest.mark.parametrize('share', [False, True])
def test_madd_order_and_single_use(shadow, share):
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    m = madd_module('''
      %p = rns.poly_mul %a, %b : (!p,!p) -> !p
      %q = rns.poly_mul %c, %b : (!p,!p) -> !p
      %s = rns.poly_add %p, %q : (!p,!p) -> !p
      %out = rns.poly_sub %s, ''' + ('%p' if share else '%b') + ' : (!p,!p) -> !p')
    assert contract_multiply_add_rns(m, mode='static') == 1
    block = _block(_host(m))
    mul, madd, *_ = block.operations
    assert madd.operands[0] == block.arguments[2 if share else 0]
    assert madd.operands[2] == mul.result and not _calls(m)


def _late_add(q, p):
    from hefra.mlir import ir
    types = ''.join(f'!{name}{suffix} = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(ids)}>, domain={domain}>\n'
                    for name, ids in [('a', q+p), ('b', q)]
                    for suffix, domain in [('', 'ntt'), ('c', 'coeff')])
    source = types + '''module { func.func @hefra_ntt_crt(%a: !a, %b: !b) -> !b {
      %i = rns.intt %a : (!a) -> !ac
      %d = rns.mod_down %i : (!ac) -> !bc
      %f = rns.ntt %d : (!bc) -> !b
      %z = rns.poly_neg %b : (!b) -> !b
      %out = rns.poly_add %z, %f : (!b,!b) -> !b
      return %out : !b
    } }'''
    return _placed(ir.Module.parse(source))


@pytest.mark.parametrize('basis', [_U32, _U64], ids=['u32', 'u64'])
@pytest.mark.parametrize('d', [1, 2, 11])
def test_ordered_suffix_and_late_add(shadow, basis, d):
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    q, p = basis[:2], basis[2:]
    for special, mode, ports in [(p[::-1], 'auto', 0), (p, 'plain', 1), (p, 'add', 2)]:
        m = _late_add(q, p[:d])
        ctx = dict(working_prime_universe=q, ordered_P=special)
        outline_ntt_crt(m, ctx, FusionPolicy(ntt_mod_down=mode))
        calls = _calls(m)
        assert [len(c.operands)-7 for c in calls] == ([ports] if ports else [])
        if ports == 2:
            assert calls[0].operands[-1].owner.operands[0].owner.operation.name == 'rns.poly_neg'
            assert calls[0].attributes['callee'].value[0] != 'hefra_ntt_crt'


@pytest.mark.parametrize('d,expected', [(64, 1), (65, 0)])
def test_suffix_limit_by_ordered_id(shadow, d, expected):
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    q, p = (0, 1), tuple(range(2, 2+d))
    m = _late_add(q, p)
    outline_ntt_crt(m, dict(working_prime_universe=q, ordered_P=p), FusionPolicy())
    assert len(_calls(m)) == expected


@pytest.mark.parametrize('options,ports', [
    (dict(kind='rescale_basis'), []), (dict(kind='rescale_last'), [2]),
    (dict(after='%u = rns.poly_neg %i : (!mc) -> !mc'), []),
    (dict(after='%u = rns.poly_neg %d : (!c) -> !c'), []),
    (dict(addends='%f, %f'), [1]),
    (dict(middle='%u = rns.ct_pack %b, %b : (!n,!n) -> !ct'), []),
    (dict(after='%u = rns.ct_pack %b, %b : (!n,!n) -> !ct'), [1]),
])
def test_crt_boundaries(shadow, options, ports):
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    m = _placed(_window(**options))
    outline_ntt_crt(m, _CTX, FusionPolicy())
    assert [len(c.operands)-7 for c in _calls(m)] == ports


@pytest.mark.parametrize('key,attr', [('hefra.extra', 'unit'), ('affinity', '"invalid"'),
                                      ('flow.affinity', '#flow.device_affinity<@gpu1,[0]>')])
def test_rejected_internal_nodes(shadow, key, attr):
    from hefra.mlir import ir
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    m = _placed(_chain(4))
    _block(_host(m)).operations[0].attributes[key] = ir.Attribute.parse(attr)
    outline_mac_trees(m, FusionPolicy())
    assert not _calls(m)
    assert contract_multiply_add_rns(m) == 3  # rejected LHS does not hide the RHS
    assert _block(_host(m)).operations[0].operation.name == 'rns.poly_mul'
    m = _placed(_window())
    _block(_host(m)).operations[1].attributes[key] = ir.Attribute.parse(attr)
    outline_ntt_crt(m, _CTX, FusionPolicy())
    assert not _calls(m)


def test_raw_pipeline_reads_module_catalogue_and_pt_provenance(shadow):
    from hefra.mlir import passmanager
    from hefra.stage1._native_mlir import attr

    def run(m, pipeline):
        passmanager.PassManager.parse(f'builtin.module({pipeline})').run(m.operation)
        return _calls(m)

    for special, expected in [((17, 241, 5), 1), ((241, 17), 0)]:
        m = _placed(_window())
        spec = dict(_CTX, ordered_P=[dict(id=i, value=1000+i) for i in special])
        m.operation.attributes['rns.crypto_context'] = attr(spec)
        assert len(run(m, 'hefra-flow-outline-ntt-crt')) == expected
    strict = 'hefra-flow-outline-mac{require-pt-factor=true}'
    assert not run(_placed(_chain(4)), strict)
    assert len(run(_repeated(), strict)) == 1
    m = _placed(_chain(4))
    assert len(run(m, 'func.func(hefra-rns-contract-madd),hefra-flow-outline-mac')) == 1
    assert not run(_placed(_chain(3)), 'hefra-flow-outline-mac')


@pytest.mark.parametrize('width,k,madd,expected', [('4', 9, None, [4, 4]), ('8', 15, 'static', [8, 4]),
                                                   ('auto', 16, 'off', [8, 8])])
def test_chunks_residual_and_fallback(shadow, width, k, madd, expected):
    from hefra.mlir import ir
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    m = _placed(_chain(k, residual=True))
    if madd == 'static':
        assert contract_multiply_add_rns(m) == k
    outline_mac_trees(m, FusionPolicy(multi_mac=width, madd=madd))
    calls = _calls(m)
    symbols = ir.SymbolTable(m.operation)
    assert [int(symbols[c.attributes['callee'].value[0]].attributes['hefra.mac_width']) for c in calls] == expected
    assert all(len(c.operands) == 8+2*w for c, w in zip(calls, expected, strict=True))
    assert len(m.body.operations) == 1+len(set(expected))


def _repeated(barrier=''):
    return _placed(mac_module(f'''
      %p = rns.pt_unpack %w : (!pt) -> !p
      %x = rns.poly_madd %a, %p, %b : (!p,!p,!p) -> !p
      %y = rns.poly_madd %a, %p, %x : (!p,!p,!p) -> !p
      {barrier}
      %z = rns.poly_madd %a, %p, %y : (!p,!p,!p) -> !p
      %out = rns.poly_madd %a, %p, %z : (!p,!p,!p) -> !p''', '%w: !pt, %a: !p, %b: !p'))


def test_repeated_factor_barrier_and_blocked_pt(shadow):
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_mlir import _block, _host
    m = _repeated()
    block = _block(_host(m))
    pt, residual = block.operations[0].result, block.arguments[-1]
    before = str(m)
    for capture in (pt, residual):
        outline_mac_trees(m, FusionPolicy(), blocked_pt={capture})
        assert str(m) == before and not _calls(m)
    outline_mac_trees(m, FusionPolicy())
    call, = _calls(m)
    captures = [v.owner.operands[0] for v in tuple(call.operands)[7:]]
    assert captures == [block.arguments[1], pt]*4 + [residual]
    barrier = _repeated('%r = rns.automorphism %a {galois_elt=5} : (!p) -> !p')
    outline_mac_trees(barrier, FusionPolicy())
    assert not _calls(barrier)


@pytest.mark.parametrize('backend', ['python', 'native'])
def test_mac_placement_needed_only_for_a_candidate(shadow, monkeypatch, backend):
    from hefra.stage2._native_mac import outline_mac_trees
    monkeypatch.setenv(_BACKEND, backend)
    outline_mac_trees(_chain(3), FusionPolicy())
    m = _chain(4)
    before = str(m)
    with pytest.raises(KeyError):
        outline_mac_trees(m, FusionPolicy())
    assert str(m) == before


def test_cleanup_on_pipeline_failure(shadow, monkeypatch):
    from hefra.stage2 import _cpp_fusion
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    monkeypatch.setenv(_BACKEND, 'native')

    def fail(m, pipeline):
        assert 'hefra.c3_' in str(m)
        raise RuntimeError('pass initialization failed')

    monkeypatch.setattr(_cpp_fusion, '_passes', fail)
    m = _repeated()
    pt = _block(_host(m)).operations[0].result
    before = str(m)
    for run in (lambda: outline_mac_trees(m, FusionPolicy(), blocked_pt={pt}),
                lambda: outline_ntt_crt(m, _CTX, FusionPolicy()), lambda: contract_multiply_add_rns(m)):
        with pytest.raises(RuntimeError, match='initialization'):
            run()
        assert m.operation.verify() and str(m) == before


def test_shadow_rejects_ssa_drift_before_commit(shadow, monkeypatch):
    from hefra.stage2 import _native_simplify as simplify
    from hefra.stage2._native_mlir import _block, _host
    original = simplify._contract_multiply_add_rns

    def swapped(m):
        counts = original(m)
        madd = _block(_host(m)).operations[0]
        madd.operands[0], madd.operands[1] = madd.operands[1], madd.operands[0]
        return counts

    m = madd_module('''%p = rns.poly_mul %a, %b : (!p,!p) -> !p
                      %out = rns.poly_add %p, %c : (!p,!p) -> !p''')
    before = str(m)
    monkeypatch.setattr(simplify, '_contract_multiply_add_rns', swapped)
    with pytest.raises(AssertionError, match='IR differs'):
        simplify.contract_multiply_add_rns(m)
    assert str(m) == before
    monkeypatch.delenv(_BACKEND)
    assert simplify.contract_multiply_add_rns(m) == 1
    assert _block(_host(m)).operations[0].operands[0] == _block(_host(m)).arguments[0]


@pytest.fixture(scope='module')
def signed512(tmp_path_factory):
    from test_region_c2s_lowering import build_signed
    artifact = build_signed(tmp_path_factory.mktemp('c3'), layers=3)
    assert artifact.context.N == 512
    return artifact.root


def test_signed512_d3_fusion_times(signed512, tmp_path, monkeypatch):
    """Interleaved warm timings include each pass's normal validation, not IR parsing."""
    from hefra.mlir import ir
    from hefra.stage1 import verify_rns_artifact
    from hefra.stage2._native_c2s import cse_boundary, expand_c2s
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_simplify import cancel_inverse_pairs, contract_multiply_add_rns, simplify_rns
    artifact = verify_rns_artifact(signed512, allow_research=True)
    policy = FusionPolicy()
    with artifact.module.context, ir.Location.unknown():
        segments = expand_c2s(artifact, allow_research=True)
        assert len(segments) == 3
        m = _placed(artifact.module)
        params = ParamPlanner(artifact, 4, 'pt', tmp_path/'params')
        params.stage_qp_plaintexts()
        with cse_boundary(m, segments):
            simplify_rns(m, params)
        snapshot = BytesIO()
        m.operation.write_bytecode(snapshot)

        def measure(backend):
            monkeypatch.setenv(_BACKEND, backend)
            flow = ir.Module.parse(snapshot.getvalue())
            start = perf_counter_ns()
            cancelled = cancel_inverse_pairs(flow, mode=policy.cancel_ntt)
            contracted = contract_multiply_add_rns(flow, mode=policy.madd)
            outline_ntt_crt(flow, artifact.context, policy)
            outline_mac_trees(flow, policy)
            elapsed = (perf_counter_ns()-start)/1e6
            assert (cancelled, contracted) == (100, 604)
            assert len(_calls(flow)) == 156+80
            return elapsed

        measure('shadow')  # warm both paths and compare every intermediate
        times = {'python': [], 'native': []}
        for i in range(5):
            for backend in (reversed(times) if i % 2 else times):
                times[backend].append(measure(backend))
        py, cpp = map(median, times.values())
        print(f'SIGNED512 D3 C3 (median of 5 warm runs): python={py:.3f}ms native={cpp:.3f}ms speedup={py/cpp:.2f}x')


@OFFLINE
@pytest.mark.parametrize('fmt', [U32, U64])
def test_signed512_d3_bundle_bytes(signed512, tmp_path, monkeypatch, fmt):
    from hefra.stage2 import compile_stage2_cuda
    from test_region_c2s_exec import _ids
    images, flows = [], []
    for backend in ('python', 'native'):
        monkeypatch.setenv(_BACKEND, backend)
        root = tmp_path/backend
        path = compile_stage2_cuda(signed512, root/'signed512.hefra', hw_query=TARGET[80], residue_format=fmt,
                                   allow_research=True, evk_content_ids=_ids, param_store_dir=root/'params',
                                   ir_dump_dir=root, encode_route='pt', async_queues=True, pack_slabs=True,
                                   parameter_residency='resident', fuse_pointwise_nvptx=False)
        images.append(path.read_bytes())
        _verify(images[-1], fmt)
        flows.append((root/'logical.flow.mlir').read_bytes())
        assert b'hefra.mac_width' in flows[-1] and b'hefra.ntt_crt' in flows[-1]
        print(f'SIGNED512 D3 {backend} sm80 {fmt}: {len(images[-1])} bytes SHA-256={sha256(images[-1]).hexdigest()}')
    assert flows[0] == flows[1]
    assert images[0] == images[1]
