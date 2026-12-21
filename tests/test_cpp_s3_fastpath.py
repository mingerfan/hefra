"""Wave 1: native wrapper identity, private plan indexes and compiler-local reuse."""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import asdict, replace
import gc
from hashlib import sha256
import math
import os
import shutil
import struct
from types import SimpleNamespace
import weakref

import pytest


pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
_POLY = '!rns.poly<ctx=@ctx0, basis=#rns.basis<ids=[97,17]>, domain=ntt>'
_BASIS = '#rns.basis<ids=[97,17]>'


@pytest.fixture
def raw_calls(monkeypatch):
    from hefra import mlir
    counts = Counter()
    for kind in ('type', 'attr'):
        name = f'_inspect_{kind}_raw'

        def counted(handle, raw=getattr(mlir, name), kind=kind):
            counts[kind] += 1
            return raw(handle)

        monkeypatch.setattr(mlir, name, counted)
    return counts


def test_same_handle_different_wrappers_and_public_copies(raw_calls):
    from hefra import mlir as m
    from hefra.stage1._native_mlir import crypto_attr, info, unpack
    from test_stage1_native import _catalog

    with m.create_context() as ctx, m.ir.Location.unknown(), m.inspect_scope(ctx):
        a, b = (m.ir.Type.parse(_POLY) for _ in range(2))
        p, q = (crypto_attr(_catalog()[0]) for _ in range(2))
        for x, y in ((a, b), (p, q)):
            assert x is not y and x == y and hash(x) == hash(y) and x.context is ctx
        expected = m.inspect_type(a)
        expected['basis'].pop()
        expected.clear()
        spec = m.inspect_attr(p)['spec']
        spec['basis_at_level'][0].clear()
        spec['ring']['N'] = 0
        spec.clear()
        for _ in range(10):
            assert m.inspect_type(b)['basis'] == [97, 17]
            assert m.inspect_attr(q)['spec']['ring']['N'] == 8
            m.inspect_attr(q)['spec']['basis_at_level'].clear()
            m.inspect_type(a)['basis'].clear()
        assert info(a) is info(b) and type(info(a)['basis']) is list
        assert unpack(p)['spec']['basis_at_level'][0] and type(unpack(q)['spec']['basis_at_level']) is list
        assert raw_calls == {'type': 1, 'attr': 1}
        # The v2 planned port adapter consumes a mutable, flat FHE record.
        fhe = m.ir.Type.parse('!fhe.pt<ctx=@ctx0, level=0, scale=1.0:f64>')
        info(fhe).pop('scale')
        assert info(fhe)['scale'] == 1.0


def test_context_scope_limits_and_exception_restore(raw_calls):
    from hefra import mlir as m

    with m.create_context() as ctx:
        a, p = m.ir.Type.parse(_POLY), m.ir.Attribute.parse(_BASIS)
    with m.create_context():
        b, q = m.ir.Type.parse(_POLY), m.ir.Attribute.parse(_BASIS)

    def both(ty, attr):
        assert m.inspect_type(ty)['basis'] == m.inspect_attr(attr)['ids'] == [97, 17]

    with m.inspect_scope():
        for _ in range(2):
            both(a, p)
            both(b, q)
        assert raw_calls == {'type': 2, 'attr': 2}
        with pytest.raises(RuntimeError, match='unwind'), m.inspect_scope(ctx):
            for _ in range(2):
                both(a, p)
                both(b, q)  # outside the pinned Context: bypass
            assert raw_calls == {'type': 5, 'attr': 5}
            raise RuntimeError('unwind')
        both(a, p)
        assert raw_calls == {'type': 5, 'attr': 5}
    for limits, expected in [((0, 0), (4, 4)), ((1, 0), (3, 4)), ((0, 1), (4, 3))]:
        raw_calls.clear()
        with m.inspect_scope(max_types=limits[0], max_attrs=limits[1]):
            for _ in range(2):
                both(a, p)
                both(b, q)
        assert (raw_calls['type'], raw_calls['attr']) == expected
    raw_calls.clear()
    both(a, p)
    both(a, p)
    assert raw_calls == {'type': 2, 'attr': 2}
    with pytest.raises(ValueError), m.inspect_scope(max_types=-1):
        pass


@pytest.mark.parametrize('fail', [False, True])
def test_scope_releases_context_even_with_inherited_binding(fail):
    from hefra import mlir as m
    from hefra._native.inspect_cache import active_scope

    def run():
        with m.create_context() as ctx:
            ref = weakref.ref(ctx)
            try:
                with m.inspect_scope(ctx):
                    m.inspect_type(m.ir.Type.parse(_POLY))
                    m.inspect_attr(m.ir.Attribute.parse(_BASIS))
                    inherited = copy_context()
                    if fail:
                        raise RuntimeError
            except RuntimeError:
                assert fail
            return ref, inherited

    ref, inherited = run()
    gc.collect()
    assert inherited.run(active_scope) is None and active_scope() is None
    assert ref() is None


def test_stage1_scopes_success_and_failure(tmp_path, monkeypatch):
    from hefra import mlir
    from hefra._native.inspect_cache import active_scope
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CryptoContext, native

    q = (2013265921, 1811939329, 469762049)
    ctx = CryptoContext(32, q, (998244353,), (q[:1], q[:2], q), (q,), security_profile='test-only-ternary')
    seen = []

    @fhe_func(logN=5)
    def model(x: fhe.Ciphertext):
        seen.append(active_scope())
        return -x

    with mlir.inspect_scope():
        outer = active_scope()
        a = native.compile_stage1(model, tmp_path/'ok', context=ctx)
        assert a.module.operation.verify() and active_scope() is outer

        def interrupt(*args, **kwargs):
            assert active_scope().types
            raise RuntimeError('interrupted planning')

        monkeypatch.setattr(native, '_select_plan', interrupt)
        with pytest.raises(RuntimeError, match='interrupted planning'):
            native.compile_stage1(model, tmp_path/'bad', context=ctx)
        assert active_scope() is outer and not (tmp_path/'bad').exists()
    assert len(seen) == 2 and seen[0] is not seen[1]
    for scope in seen:
        assert scope is not outer and not scope.types and not scope.attrs and not scope.pt_refs


def test_async_and_thread_isolation(raw_calls):
    from hefra import mlir as m

    with m.create_context():
        ty = m.ir.Type.parse(_POLY)

    def check():
        assert m.inspect_type(ty)['basis'] == [97, 17]
        with m.inspect_scope():
            assert m.inspect_type_readonly(ty) is m.inspect_type_readonly(ty)

    async def child():
        check()

    async def run():
        with m.inspect_scope():
            outer = m.inspect_type_readonly(ty)
            await asyncio.create_task(child())
            await asyncio.to_thread(check)  # carries a copy of the parent's ContextVars
            assert m.inspect_type_readonly(ty) is outer
    asyncio.run(run())
    assert raw_calls == {'type': 5}


def test_unsupported_resource_and_oversized_records_bypass(monkeypatch, raw_calls):
    from hefra import mlir as m
    from hefra._native import inspect_cache

    with m.create_context(), m.inspect_scope():
        resource = m.ir.Type.parse('!stream.resource<slot>')
        other = m.ir.Attribute.parse('"unsupported"')
        for _ in range(2):
            assert m.inspect_type(resource)['resource_kind'] == 'slot'
            assert m.inspect_attr(other) is None
        assert raw_calls == {'type': 2, 'attr': 2}
        basis = m.ir.Attribute.parse(_BASIS)
        for leaf in ([0] * 4097, other):
            def raw(handle):
                raw_calls['attr'] += 1
                return dict(kind='fhe.crypto_context', spec={'extension': leaf})
            monkeypatch.setattr(m, '_inspect_attr_raw', raw)
            for _ in range(2):
                assert m.inspect_attr(basis)['spec']['extension'] == leaf
        assert raw_calls['attr'] == 6
    monkeypatch.setattr(inspect_cache, '_MAX_BYTES', 1)
    with m.inspect_scope(), m.create_context():
        ty = m.ir.Type.parse(_POLY)
        assert m.inspect_type(ty) == m.inspect_type(ty)
        assert raw_calls['type'] == 4


def test_bootstrap_index_is_private_and_rebuilt():
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings

    def plan(symbol, target):
        return SimpleNamespace(symbol=symbol, target=target, contract=SimpleNamespace(profile=symbol), regions=())

    plans = tuple(plan(f's{i}', i) for i in range(32))
    bindings = BootstrapBindings(plans)
    for p in reversed(plans):
        site = bindings.resolve(p.symbol)
        assert site.plan is next(x for x in plans if x.symbol == p.symbol)
        assert (site.target, site.profile) == (p.target, p.contract.profile)
    assert asdict(bindings).keys() == {'plans', 'input_digest'}
    assert bindings == replace(bindings) and bindings.region_manifest() is None
    updated = replace(bindings, plans=(plan('s0', 51),))
    assert updated.resolve('s0').target == 51 and bindings.resolve('s0').target == 0
    with pytest.raises(Stage1Error, match='no frozen site'):
        updated.resolve('s1')
    with pytest.raises(Stage1Error, match='duplicate bootstrap symbol'):
        replace(bindings, plans=(*plans, plan('s0', 33)))


def test_keyswitch_annotate_matches_linear_filter_and_renumber():
    from hefra.cache import canonical_json
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_keyswitch_plan import KeySwitchBindings
    from hefra.stage1._native_keyswitch_scheme import KeySwitchPlan, KeySwitchRequirement, KeySwitchScheme
    from hefra.stage1._native_mlir import unpack
    from test_stage1_native import _block, _catalog, _ops

    ctx = _catalog()[0]
    scheme = KeySwitchScheme.fixed(ctx)

    def site(i, scope, kind='rot', contract=None):
        cross = kind == 'cross'
        req = KeySwitchRequirement(i, i, kind, 'ks0', 'ks1' if cross else 'ks0', None if cross else 5,
                                   ctx.basis_at_level[0], scope, contract)
        return KeySwitchPlan(req, scheme.scheme_id, (0,), f'key{i}')

    sites = (site(0, 'b'), site(1, None), site(2, 'a', 'cross'), site(3, 'b', contract=''),
             site(4, 'a'), site(5, None, contract='custom'), site(6, 'b'), site(7, None))
    bindings = KeySwitchBindings(scheme, sites, ())
    assert asdict(bindings).keys() == {'scheme', 'sites', 'inner_sites', 'selection'}
    assert bindings == replace(bindings) and bindings.manifest() == dict(
        version=1, scheme=asdict(scheme), sites=[asdict(p) for p in sites], inner_sites=())

    def check(plan, scope, delta=0):
        expected = [p for p in plan.sites if p.requirement.scope == scope and p.requirement.contract_id is None
                    and p.requirement.kind != 'cross']

        @fhe_func(logN=3)
        def graph(x: fhe.Ciphertext):
            return tuple(fhe.rotate(x, 1) for _ in range(len(expected)+delta)) or x

        module, _ = graph.trace()
        with module.context:
            plan.annotate(module, _block(module), ctx, scope)
            assert module.operation.verify()
            actual = [unpack(op.attributes['hefra.keyswitch']) for op in _ops(module, 'fhe.rotate')]
            assert canonical_json(actual) == canonical_json([plan.lowering(p) for p in expected])

    for scope in (None, 'a', 'b', 'absent'):
        check(bindings, scope)
    with pytest.raises(Stage1Error, match='missing KeySwitch'):
        check(bindings, 'a', 1)
    with pytest.raises(Stage1Error, match='unused KeySwitch'):
        check(bindings, 'b', -1)
    moved = replace(bindings, sites=(site(0, 'a'), *sites[1:]))
    check(moved, 'a')
    check(moved, 'b')
    actual = replace(moved, sites=tuple(replace(p, requirement=replace(p.requirement, source_value_id=90))
                                       for p in moved.sites))
    numbered = moved.renumber(actual)
    assert all(s.requirement.source_value_id == 90 for s in numbered._ordinary['a'])
    check(numbered, 'a')
    with pytest.raises(Stage1Error, match='plan changed'):
        bindings.renumber(actual)


def test_template_key_is_exact():
    from hefra.stage1._native_s2c_first import _template_key
    data = struct.pack('<dd', 1., -0.)
    args = ('ctx', (97, 17), 1.0, 8, data)
    key = _template_key(*args)
    for i, changed in enumerate(('other', (17, 97), math.nextafter(1., 2.), 4, data[:-1]+b'\0')):
        assert _template_key(*args[:i], changed, *args[i+1:]) != key
    assert _template_key(*args[:-1], complex(1., -0.)) != key
    assert _template_key(*args[:-1], 1 << 54) is None


def test_signed512_twice_exact_bytes_and_unique_encodes(tmp_path, monkeypatch):
    from hefra.cache import ContentStore
    from hefra.stage1 import native, _native_s2c_first as s2c
    from hefra.stage1._native_wide_encoding import WideEncoder
    from test_region_c2s_lowering import build_signed

    calls = Counter()
    encode, scalar, put = WideEncoder.encode, s2c._constant, ContentStore.put_bytes

    def diagonal(self, q, scale, slots):
        calls['slots', q, scale.hex(), slots.tobytes()] += 1
        return encode(self, q, scale, slots)

    def monomial(q, n, scale, z):
        calls['scalar', q, scale.hex(), struct.pack('<dd', z.real, z.imag)] += 1
        return scalar(q, n, scale, z)

    def store(self, *args, **kwargs):
        if self.directory.name == 'pt':
            calls['put'] += 1
        return put(self, *args, **kwargs)

    # Count only the actual ordinary encoder calls. Gate 1B independently
    # recomputes the final monomial and must still do so on both runs.
    bind = s2c.bind_constants

    def counted_bind(*args):
        with monkeypatch.context() as patch:
            patch.setattr(WideEncoder, 'encode', diagonal)
            patch.setattr(s2c, '_constant', monomial)
            bind(*args)

    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    monkeypatch.setattr(s2c, 'bind_constants', counted_bind)
    # Count PT staging, not the serializer's later pack → loose file copies.
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', 'off')
    monkeypatch.setattr(ContentStore, 'put_bytes', store)
    with monkeypatch.context() as patch:
        patch.setattr(native, 'inspect_scope', nullcontext)
        before = build_signed(tmp_path, twice=True)
    assert calls.pop('put') == 398 + 158  # ordinary + independently proven QP
    assert calls.total() == 398 and len(calls) == 262
    unique = set(calls)
    calls.clear()
    after = build_signed(tmp_path, twice=True)
    assert calls.pop('put') == len(unique) + 158
    assert calls == Counter(unique)
    assert Counter(k[0] for k in calls) == {'slots': 221, 'scalar': 41}
    assert before.root_digest == after.root_digest
    assert len(after.manifest['regions']['definitions']) == 3
    assert len(after.manifest['bootstrap']['plans']) == 2
    files = {p.relative_to(before.root) for p in before.root.rglob('*') if p.is_file()}
    assert files == {p.relative_to(after.root) for p in after.root.rglob('*') if p.is_file()}
    assert sum(p.parent.name == 'pt' for p in files) == 357
    for name in files:
        left, right = (a.root.joinpath(name).read_bytes() for a in (before, after))
        assert left == right and sha256(left).digest() == sha256(right).digest(), name
        if name.parent.name == 'pt':
            assert sha256(right).hexdigest() == name.stem


@pytest.fixture
def cubin(tmp_path, monkeypatch):
    from hefra import mlir as m
    from hefra._native import cuda_image

    cache = tmp_path/'trusted'
    tool = tmp_path/'ptxas'
    tool.write_bytes(b'assembler-v1')
    tool.chmod(0o700)
    state = SimpleNamespace(cache=cache, tool=tool, builds=[], audits=[], ptx='ptx', count=1)

    def emit(module, sm, width, names):
        return state.ptx, [('a', state.count), ('b', 2)]

    def assemble(ptx, assembler, flags, sm):
        state.builds.append((ptx, assembler, flags, sm))
        return b'cubin'

    def audit(image, sm, kernels):
        state.audits.append((image, sm, kernels))
        if image != b'cubin':
            raise ValueError('bad audit')

    monkeypatch.setenv('HEFRA_PTXAS_CACHE_DIR', str(cache))
    monkeypatch.setattr(m._registration, 'compile_flow_pointwise_ptx', emit)
    monkeypatch.setattr(m, '_assemble', assemble)
    monkeypatch.setattr(cuda_image, '_audit_cuda_image', audit)
    state.run = lambda sm=80, width=8, names=('a', 'b'): m.compile_flow_pointwise_cubin(
        None, sm, width, ptxas=tool, entry_names=names)
    return state


def test_pointwise_key_misses_and_opt_in(cubin, monkeypatch):
    from hefra import mlir as m
    c = cubin
    assert c.run() == c.run()
    assert len(c.builds) == 1 and len(c.audits) == 2
    for changes in (dict(sm=90), dict(width=4), dict(names=('b', 'a')), dict(names=None)):
        c.run(**changes)
    c.count = 2
    c.run()
    c.count = 1
    c.ptx += '\n'
    c.run()
    c.ptx = 'ptx'
    with monkeypatch.context() as patch:
        patch.setattr(m, '_PTXAS_FLAGS', ('-O2',))
        c.run()
    c.tool.write_bytes(b'assembler-v2')  # same path and length
    c.run()
    assert len(c.builds) == 9 and len(c.audits) == 10
    monkeypatch.delenv('HEFRA_PTXAS_CACHE_DIR')
    c.run()
    c.run()
    assert len(c.builds) == 11 and len(c.audits) == 12


def test_pointwise_single_flight_and_interrupted_publication(cubin, monkeypatch):
    c = cubin
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError('interrupted')
        patch.setattr(os, 'link', fail)
        with pytest.raises(OSError, match='interrupted'):
            c.run()
    assert not list(c.cache.rglob('ref'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: c.run(), range(8)))
    assert results == [results[0]]*8 and len(c.builds) == 2 and len(c.audits) == 9
    assert len(list(c.cache.rglob('ref'))) == 1


def test_assembler_change_cannot_publish_under_old_key(cubin, monkeypatch):
    from hefra import mlir
    assemble = mlir._assemble

    def upgraded(*args):
        cubin.tool.write_bytes(b'assembler-v2')
        return assemble(*args)

    monkeypatch.setattr(mlir, '_assemble', upgraded)
    with pytest.raises(RuntimeError, match='changed during assembly'):
        cubin.run()
    assert not list(cubin.cache.rglob('ref'))


def test_pointwise_bad_cache_never_returned(cubin):
    c = cubin
    c.run()
    blob, = c.cache.rglob('*.bin')
    ref, = c.cache.rglob('ref')
    blob.chmod(0o600)
    blob.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='digest mismatch'):
        c.run()
    key, _, size = ref.read_text().split()
    digest = sha256(blob.read_bytes()).hexdigest()
    blob.rename(blob.with_name(digest+'.bin'))
    ref.write_text(f'{key} {digest} {size}')
    with pytest.raises(ValueError, match='bad audit'):
        c.run()
    ref.write_text(f'{"0" * 64} {digest} {size}')
    with pytest.raises(ValueError, match='key mismatch'):
        c.run()
    ref.unlink()
    ref.symlink_to(c.tool)
    with pytest.raises(ValueError, match='untrusted'):
        c.run()
    assert len(c.builds) == 1


def test_real_offline_cubin_hit_without_gpu(tmp_path, monkeypatch):
    from hefra import mlir as m
    assembler = shutil.which(os.getenv('HEFRA_PTXAS', 'ptxas'))
    if not assembler:
        pytest.skip('requires offline ptxas')
    ptx = '.version 7.0\n.target sm_80\n.address_size 64\n.visible .entry s3(.param .u64 x) { ret; }\n'
    monkeypatch.setattr(m._registration, 'compile_flow_pointwise_ptx', lambda *a: (ptx, [('s3', 1)]))
    monkeypatch.setenv('HEFRA_PTXAS_CACHE_DIR', str(tmp_path))
    cold = m.compile_flow_pointwise_cubin(None, 80, 8, ptxas=assembler)
    assert cold[0].startswith(b'\x7fELF')
    monkeypatch.setattr(m, '_assemble', lambda *a: pytest.fail('reassembled identical PTX'))
    assert m.compile_flow_pointwise_cubin(None, 80, 8, ptxas=assembler) == cold
