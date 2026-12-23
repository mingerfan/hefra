"""S2c single-device CUDA acceptance. No driver probe during test collection.

HEFRA_TEST_CUDA_STAGE2=1 runs the real native compiler and the standalone
CUDA runtime (HEFRA_RUNTIME_LIB). CUDA_VISIBLE_DEVICES is respected. Set
HEFRA_CUDA_ARCH=70 or 80 to require a particular visible SM.
"""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import sys

import pytest

from oracle.crypto_context import CryptoContext as OracleContext
from test_m0_golden import BUILTINS, U32, U64, WEIGHTS, _bottom, _catalog, _evk_blob, _oracle

ROOT = Path(__file__).resolve().parents[1]
TARGET = {sm: ROOT / 'targets' / name for sm, name in
          [(80, '1x_a800_pcie.toml'), (70, '1x_v100_pcie.toml')]}
SIDECAR = ROOT / 'runtime/cuda/rns_dispatch_kernels.meta.json'
PERSISTENT = 0xffffffff
GPU = pytest.mark.skipif(os.environ.get('HEFRA_TEST_CUDA_STAGE2') != '1',
                         reason='set HEFRA_TEST_CUDA_STAGE2=1 for real GPU acceptance')


@pytest.mark.parametrize('sm', [70, 80])
def test_offline_cuda_target(sm, tmp_path, monkeypatch):
    from hefra.hw import HwQuery, load_query
    from hefra.stage2._native_hw import select_target

    # Query implementations are parity-tested in test_hw_cpp. Exercise the
    # actual selection logic even in pure-Python CI (no native DSO or GPU).
    monkeypatch.setattr(HwQuery, 'to_native', lambda self: self)
    ctx = OracleContext(*_catalog(U64))
    query = load_query(TARGET[sm])
    target = select_target(query, ctx, 8)
    assert (target.device, target.backend, target.sm, target.width) == ('gpu0', 'cuda', sm, 8)
    with pytest.raises(ValueError, match='modulus'):
        select_target(query, ctx, 4)
    # Both auxiliary primes are 1 mod 16. The second truncates to 673,
    # itself a valid NTT prime; validate its real value before narrowing.
    n, q, _, levels, digits = _catalog(U32)
    full = OracleContext(n, q, (4294966769,), levels, digits)
    assert select_target(query, full, 4).width == 4
    too_wide = OracleContext(n, q, (4294967969,), levels, digits)
    with pytest.raises(ValueError, match='modulus outside physical profile'):
        select_target(query, too_wide, 4)
    assert select_target(query, too_wide, 8).width == 8
    mesh = select_target(ROOT / 'targets/4x_v100_pcie.toml', ctx, 8, backend='cuda')
    assert mesh.devices == ('gpu0', 'gpu1', 'gpu2', 'gpu3') and mesh.transport == 'p2p'
    with pytest.raises(ValueError, match='host|GPU|device'):
        select_target(query, ctx, 8, backend='cuda', device='cpu')
    with pytest.raises(ValueError, match='collective'):
        select_target(query, ctx, 8, collective_domain='absent')
    invalid = tmp_path / 'invalid.toml'
    text = TARGET[sm].read_text()
    invalid.write_text(text.rsplit('[[links]]', 1)[0])
    with pytest.raises(ValueError, match='missing directed link'):
        select_target(invalid, ctx, 8)
    invalid.write_text(text.replace(f'cuda-sm{sm}', 'cuda-sm90'))
    with pytest.raises(ValueError, match='supported CUDA target'):
        select_target(invalid, ctx, 8)


def test_slot_loads_cannot_overtake_readers():
    from hefra.stage2._native_cuda_kernels import slot_schedule
    params = [dict(byte_length=size) for size in (64, 128, 32)]
    schedule, mappings, caps = slot_schedule([(1,), (), (1,), (0,), (1,)], params, 1)
    assert caps == [128] and mappings == [{1: 0}, {}, {1: 0}, {0: 0}, {1: 0}]
    assert [e for e in schedule if e[0] == 'load'] == [('load', 1, 0), ('load', 0, 0), ('load', 1, 0)]
    assert schedule.index(('dispatch', 2, None)) < schedule.index(('load', 0, 0)) < schedule.index(('dispatch', 3, None))
    with pytest.raises(ValueError):
        slot_schedule([(1, 0)], params, 1)  # cannot alias two simultaneously required parameters
    _, mappings, caps = slot_schedule([(0, 1), (2, 1), (0,)], params, 2)
    assert caps == [64, 128] and mappings == [{0: 0, 1: 1}, {2: 0, 1: 1}, {0: 1}]


def _static_contracts():
    return {k['entry_name']: k for k in json.loads(SIDECAR.read_bytes())['kernels']}


@pytest.mark.parametrize('suffix,residue', [('u32', U32), ('u64', U64)])
def test_static_kernel_sidecar(suffix, residue):
    """Pin real Dispatch ABI declarations, not just a list of entry names."""
    kernels = _static_contracts()
    assert len(kernels) == len(json.loads(SIDECAR.read_bytes())['kernels'])
    for name, access, formats, constants in [
            ('init_mod', ['RW'], ['raw_bytes'], 2),
            ('poly_madd', ['RO']*4 + ['RW'], [residue]*3 + ['raw_bytes', residue], 1),
            ('key_switch_inner', ['RO']*4 + ['RW']*2,
             [residue, residue, 'raw_bytes', 'raw_bytes', residue, residue], 4)]:
        k = kernels[f'hefra_{name}_{suffix}']
        assert k['binding_access'] == access and k['binding_format'] == formats
        assert (k['binding_count'], k['constant_count']) == (len(access), constants)
        assert k['fixed_block_dim'] == [256, 1, 1] and k['max_dynamic_shared_bytes'] == 0
    w = 4 if residue == U32 else 8
    for d in (2, 3, 4):
        k = kernels[f'hefra_key_switch_inner_d{d}_{suffix}']
        assert (k['binding_count'], k['constant_count']) == (d+5, 4)
        assert k['binding_access'] == ['RO']*(d+3) + ['RW']*2
        assert k['binding_format'] == [residue]*(d+1) + ['raw_bytes']*2 + [residue]*2
        assert k['binding_min_align'] == [w]*(d+1) + [4, w, w, w]
    for size in (4, 8):
        k = kernels[f'hefra_poly_mac{size}_{suffix}']
        assert (k['binding_count'], k['constant_count']) == (2*size+3, 2)
        assert k['binding_access'] == ['RO']*(2*size+2) + ['RW']
        assert k['binding_format'] == [residue]*(2*size+1) + ['raw_bytes', residue]
        assert k['binding_min_align'] == [w]*(2*size+3)
    for k in kernels.values():
        if k['entry_name'].startswith(('hefra_poly_mac', 'hefra_key_switch_inner_d')):
            assert k['in_place_pairs'] == [] and k['max_dynamic_shared_bytes'] == 0
            assert k['fixed_block_dim'] == [256, 1, 1]
        assert len(k['binding_min_align']) == len(k['binding_format']) == k['binding_count']
        assert all(a > 0 and a & (a-1) == 0 for a in k['binding_min_align'])
        assert 0 <= k['constant_count'] <= 4 and 8*(k['binding_count'] + k['constant_count']) <= 4096


def _stage1(tmp_path, kind, fmt, fields):
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from test_cpu_multicore import _model
    n = fields[0]
    source, s1 = tmp_path / 'weights.f64', tmp_path / 'program.s1'
    source.write_bytes(struct.pack('<4d', *WEIGHTS))
    model = _model(kind, n.bit_length()-1, source)
    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    compile_stage1(model, s1, context=ctx, profile=Profile(bottom_scale=_bottom(kind, fields[3])))
    source.unlink()
    return s1


def _hck(data, sm):
    magic, ver, flags, target, features, count = struct.unpack_from('<4s5I', data)
    assert (magic, ver, flags, target, features) == (b'HCK1', 1, 0, sm, 0) and count > 0
    pos, entries = 24, []
    for _ in range(count):
        b, c, bx, by, bz, shared, pairs, reserved = struct.unpack_from('<8I', data, pos)
        pos += 32
        assert reserved == 0
        access, formats = data[pos:pos+b], data[pos+b:pos+2*b]
        aligns = struct.unpack_from(f'<{b}I', data, pos+2*b)
        pos += 6*b
        aliases = [struct.unpack_from('<2H', data, pos+4*i) for i in range(pairs)]
        pos += 4*pairs
        size = data[pos]
        name = data[pos+1:pos+1+size].decode('ascii')
        pos += size+1
        entries.append(dict(name=name, access=tuple(access), formats=tuple(formats), aligns=aligns,
                            constants=c, block=(bx, by, bz), shared=shared, aliases=aliases))
    assert pos == len(data) and len({k['name'] for k in entries}) == count
    return entries


def _hds(data, executables):
    magic, ver, flags, count, cpu_hash = struct.unpack_from('<4sIIIQ', data)
    assert (magic, ver, flags, cpu_hash) == (b'HDS1', 2, 0, 0) and count > 0
    pos, sites = 24, []
    for _ in range(count):
        eid, ordinal, rank, queue, gx, gy, gz, bx, by, bz, shared, c, b, flags = struct.unpack_from('<14I', data, pos)
        pos += 56
        k = executables[eid][ordinal]
        assert rank == queue == 0 and flags in (0, 1)
        assert min(gx, gy, gz, bx, by, bz) > 0 and shared <= k['shared']
        assert (bx, by, bz) == k['block'] or k['block'] == (0, 0, 0)
        assert (c, b) == (k['constants'], len(k['access']))
        bindings = []
        for i in range(b):
            r, fmt, off, length, base, stride, const_idx, reserved = struct.unpack_from('<IIQQQQII', data, pos)
            pos += 48
            assert fmt == k['formats'][i] and off % k['aligns'][i] == 0 and 0 < length and base <= length
            assert (not stride or const_idx < c) and reserved == 0
            bindings.append((r, off, length, k['access'][i]))
        size = data[pos]
        assert data[pos+1:pos+1+size].decode('ascii') == k['name']
        pos += 1+size
        sites.append((k['name'], flags, shared, bindings))
    assert pos == len(data)
    return sites


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
def test_older_kernel_directory_caps_static_widths(tmp_path):
    from hefra.stage2._native_fusion import FusionPolicy
    from hefra.stage2.native import _static_fusions
    meta = json.loads(SIDECAR.read_bytes())
    policy = FusionPolicy(ks_digits='all', multi_mac='auto')
    for missing, expected in [(('inner_d4_u32', 'mac8_u32'), FusionPolicy(ks_digits='3', multi_mac='4')),
                              (('inner_d2_u32', 'mac4_u32'), FusionPolicy(ks_digits='off', multi_mac='off'))]:
        meta['kernels'] = [k for k in meta['kernels'] if not k['entry_name'].endswith(missing)]
        (tmp_path/SIDECAR.name).write_text(json.dumps(meta))
        assert _static_fusions(policy, tmp_path, 4) == expected
        assert _static_fusions(policy, tmp_path, 8) == policy


@pytest.mark.parametrize('n,width', [(16, 4), (32768, 8), (65536, 4)])
def test_static_ntt_plan_wire_without_native(n, width):
    from hefra.stage2._native_cuda_kernels import _Planner
    from hefra.stage2._native_emit import _cuda_tables
    fmt = 1 if width == 4 else 2
    ctx = dict(ring={'N': n}, working_prime_universe=[786433], ordered_P=[])
    p = _Planner(ctx, width)
    length = n*width
    p.ntt((0, fmt, 0, length), (0, fmt, length, length), (786433,), False)
    assert p.persist.peak == 4*width + 2*length
    assert len(p.init) == 2 and len(p.group) == 1+(n > 512)
    assert p.scratch.peak == length*(n > 512)
    # Use the independently declared static contracts, not contracts inferred
    # from the sites under test. Round-trip the actual HCK1 + HDS1 v2 bytes.
    formats = ('raw_bytes', U32, U64, 'i64_le', 'f64_le', 'f32_le')
    contracts = {s: dict(k, binding_access=[('RO', 'RW').index(x) for x in k['binding_access']],
                         binding_format=[formats.index(x) for x in k['binding_format']])
                 for s, k in _static_contracts().items()}
    sections = _cuda_tables(70, [(b'', contracts)], [(True, x) for x in p.init]+[(False, x) for x in p.group])
    (_, _, hck), (_, _, hds) = sections
    sites = _hds(hds, {6: _hck(hck, 70)})
    for _, init, shared, bindings in sites:
        assert shared <= 8192
        assert all(off+size <= p.persist.peak and (not rw or init) for r, off, size, rw in bindings if r == PERSISTENT)


def _vm_functions(code):
    assert code[:4] == b'HVM1'
    nfunc, init, _, nglobal = code[4:8]
    pos = 8 + nglobal
    declarations = []
    for _ in range(nfunc):
        exported, _, nref, niarg, nrarg, niret, nrret = code[pos:pos+7]
        pos += 7 + nrarg + nrret + nref
        length, = struct.unpack_from('<I', code, pos)
        declarations.append((exported, (niarg, nrarg, niret, nrret), length))
        pos += 4
    functions = []
    for exported, sig, length in declarations:
        functions.append((exported, sig, code[pos:pos+length]))
        pos += length
    assert pos == len(code)
    return functions, init


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR, no CUDA toolkit')
def test_initializer_is_private_and_separate_from_inference():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_emit import emit_vm
    with create_context():
        m = ir.Module.parse('''module { vm.module @driver {
          vm.import @hal.dispatch : (i64) -> ()
          vm.initializer {
            %s = vm.const_i64 314
            vm.call_import @hal.dispatch(%s) : (i64) -> ()
            vm.return
          }
          vm.func @infer() -> i64 {
            %r = vm.const_i64 515
            vm.return %r : i64
          }
          vm.export @infer
        } }''')
        code, imports = emit_vm(m)
    functions, init = _vm_functions(code)
    assert len(functions) == 2 and init in (0, 1)
    assert functions[init] == (0, (0, 0, 0, 0), struct.pack('<BBq', 1, 0, 314) + bytes([15, 0, 0, 16]))
    assert functions[1-init] == (1, (0, 0, 1, 0), struct.pack('<BBq', 1, 0, 515) + bytes([16, 0]))
    assert b'hal.dispatch' in imports


def _wire_contract(path, sm, fmt, *, expected_images=None):
    from hefra.stage2 import inspect_bundle
    image = path.read_bytes()
    report = inspect_bundle(path)
    toc = {row['id']: row for row in report['toc']}

    def section(ident, kind):
        row = toc[ident]
        assert row['kind'] == kind
        return image[row['offset']:row['offset']+row['length']]

    report_plan, = report['plans'].values()
    plan = report_plan['metadata']
    res = plan['resources']
    assert (res['device_kind'], res['target_sm'], plan['residue_format']) == ('cuda', sm, fmt)
    assert not any(row['kind'] == 'CPU_ELF' for row in toc.values())
    persistent = int(res['persistent_bytes'])
    assert persistent > 0
    # An actual second, private, empty-signature HVM1 function at open; no
    # compiler-time host table upload and no init_only writes from inference.
    code = section(plan['vm_code_id'], 'VM_CODE')
    functions, init = _vm_functions(code)
    assert len(functions) == 2 and init in (0, 1)
    assert functions[init][:2] == (0, (0, 0, 0, 0)) and functions[1-init][0] == 1
    execs, declarations = {}, _static_contracts()
    ids = plan['exec_meta_ids']
    for eid in ids:
        meta = json.loads(section(eid, 'EXEC_META'))
        assert 'cpu_launch_id' not in meta
        elf = section(meta['image_id'], 'CUDA_CUBIN')
        assert elf.startswith(b'\x7fELF\x02\x01') and struct.unpack_from('<HH', elf, 16) == (2, 190)
        entries = execs[eid] = _hck(section(meta['cuda_meta_id'], 'RODATA'), sm)
        for k in entries:
            if expected_images and k['name'] in expected_images:
                assert elf == expected_images[k['name']]
            if k['name'] in declarations:
                d = declarations[k['name']]
                assert k['constants'] == d['constant_count']
                assert k['access'] == tuple(('RO', 'RW').index(a) for a in d['binding_access'])
                formats = ('raw_bytes', U32, U64, 'i64_le', 'f64_le', 'f32_le')
                assert k['formats'] == tuple(formats.index(f) for f in d['binding_format'])
                assert k['aligns'] == tuple(d['binding_min_align'])
                assert not set(k['aliases']).difference(map(tuple, d['in_place_pairs']))
                assert k['block'] == tuple(d['fixed_block_dim'])
                assert k['shared'] <= d['max_dynamic_shared_bytes']
    sites = _hds(section(plan['dispatch_table_id'], 'RODATA'), execs)
    readers, writers = [], []
    for name, init, _, bindings in sites:
        for r, off, size, rw in bindings:
            if r == PERSISTENT:
                assert off+size <= persistent and (not rw or init), name
                if init and rw:
                    writers.append((off, off+size))
                elif not init:
                    readers.append((off, off+size))
    assert writers and readers
    initialized = []
    for start, end in sorted(writers):
        if initialized and initialized[-1][1] >= start:
            initialized[-1][1] = max(initialized[-1][1], end)
        else:
            initialized.append([start, end])
    for start, end in readers:
        assert any(a <= start <= end <= b for a, b in initialized), 'read of uninitialized persistent table'
    entries = report_plan['param_index']['entries'] if report_plan['param_index'] is not None else []
    return res, entries, section(plan['imports_id'], 'IMPORTS'), sites


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR, no CUDA toolkit')
@pytest.mark.parametrize('fused', [False, True])
def test_offline_hck_hds_and_slot_reuse(tmp_path, monkeypatch, fused):
    """Audit the actual compiler's wire bytes. Substitute ONLY the offline toolkit;
    the structural ELF returned by this fixture must never reach a device.
    """
    from hefra.stage2 import compile_stage2
    from _cuda_fixtures import cubin_fixture
    fields = _catalog(U64)
    s1 = _stage1(tmp_path, 'weighted', U64, fields)
    cubin = tmp_path / 'tool-output.fixture'
    cubin.write_bytes(cubin_fixture(80, 7, [(k['entry_name'], k['binding_count'] + k['constant_count'])
                                           for k in _static_contracts().values()]))
    nvcc = tmp_path / 'nvcc'
    nvcc.write_text(f'#!{sys.executable}\n' + '''
from pathlib import Path
import shutil, sys
if '--version' in sys.argv:
    print('test-only structural ELF fixture')
else:
    assert '--cubin' in sys.argv or '-cubin' in sys.argv
    assert '-arch=sm_80' in sys.argv
    shutil.copyfile(Path(__file__).with_name('tool-output.fixture'), sys.argv[sys.argv.index('-o')+1])
''')
    nvcc.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('HEFRA_NVCC', str(nvcc))
    monkeypatch.delenv('HEFRA_PTXAS', raising=False)
    # Exercise the exact second-image handshake without a target backend or
    # ptxas. The native profile's own tests exercise the real assembler.
    from hefra import mlir
    def pointwise(module, sm, width, *, entry_names):
        assert fused and entry_names and sm == 80 and width == 8
        meta = []
        for name in entry_names:
            exe = mlir.ir.SymbolTable(module.operation)[name]
            fn, = [op for op in exe.regions[0].blocks[0].operations if op.operation.name == 'func.func']
            b = 1 + len(fn.regions[0].blocks[0].arguments)
            meta.append(dict(entry_name=name, binding_count=b, binding_access=[0]*(b-1)+[1], binding_format=[2]*b,
                             constant_count=0, fixed_block_dim=[256, 1, 1], max_dynamic_shared_bytes=0,
                             binding_min_align=[8]*b, in_place_pairs=[]))
        return cubin_fixture(sm, 7, [(k['entry_name'], k['binding_count']) for k in meta]), meta
    monkeypatch.setattr(mlir, 'has_nvptx_codegen', lambda: fused, raising=False)
    monkeypatch.setattr(mlir, 'compile_flow_pointwise_cubin', pointwise, raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    path = compile_stage2(s1, tmp_path/'model.hefra', hw_query=TARGET[80], residue_format=U64,
                          evk_content_ids={'ks0.rot.13': 'ab'*32, 'ks0.conj.15': 'cd'*32},
                          encode_route='pt', num_slots=1, param_store_dir=tmp_path/'params')
    resources, entries, imports, sites = _wire_contract(path, 80, U64)
    assert any(name not in _static_contracts() for name, *_ in sites) == fused
    assert len(resources['slot_bytes']) == 1 < len(entries) and b'param.load_slot' in imports
    assert {r for _, _, _, bs in sites for r, *_ in bs if 2 <= r < PERSISTENT} == {2}


@pytest.fixture(scope='module')
def gpu():
    """No compiler-host auto-placement: select exact SM and deployment UUID independently."""
    driver = ct.CDLL('libcuda.so.1')
    assert driver.cuInit(0) == 0
    count = ct.c_int()
    assert driver.cuDeviceGetCount(ct.byref(count)) == 0
    requested = os.environ.get('HEFRA_CUDA_ARCH')
    for i in range(count.value):
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        assert driver.cuDeviceGet(ct.byref(device), i) == 0
        assert driver.cuDeviceGetAttribute(ct.byref(major), 75, device) == 0
        assert driver.cuDeviceGetAttribute(ct.byref(minor), 76, device) == 0
        sm = 10 * major.value + minor.value
        if sm in TARGET and requested in (None, str(sm)):
            uuid = (ct.c_ubyte * 16)()
            assert driver.cuDeviceGetUuid_v2(uuid, device) == 0 and any(uuid)
            return sm, bytes(uuid)
    pytest.fail(f'CUDA Stage 2 explicitly enabled but no supported visible GPU (required SM: {requested})')


@GPU
@pytest.mark.parametrize('kind,fmt,route,n,slots', [
    ('x4', U32, 'auto', 8, 1), ('x4', U64, 'auto', 8, 1),
    ('weighted', U64, 'pt', 8, 1), ('weighted', U64, 'coeff', 8, None),
    ('weighted', U64, 'raw', 8, None), ('x4', U64, 'auto', 4096, 1),
], ids=['x4-u32', 'x4-u64', 'rotate-conj-pt-slot-reuse', 'rotate-conj-coeff', 'rotate-conj-raw', 'ntt-N4096'])
def test_gpu_oracle(tmp_path, gpu, kind, fmt, route, n, slots):
    from hefra.stage2 import compile_stage2_cuda, run_cuda_bundle
    from test_cpu_multicore import _context, _oracle as large_oracle
    sm, uuid = gpu
    fields = _catalog(fmt) if n == 8 else _context(n, fmt)
    bottom = _bottom(kind, fields[3])
    if n == 8:
        inputs, want, evks = _oracle(kind, fmt)
        keys = evks.values()
    else:
        vector, want, keys = large_oracle(OracleContext(*fields), kind, bottom)
        inputs = [vector]
    s1, store = _stage1(tmp_path, kind, fmt, fields), tmp_path/'params'
    mounts, ids = {}, {}
    for key in keys:
        blob = _evk_blob(key, fmt)
        digest = sha256(blob).hexdigest()
        ids['ks0.' + key.kind + ('' if key.galois_elt is None else f'.{key.galois_elt}')] = digest
        mount = mounts['evk', digest] = tmp_path / digest
        mount.write_bytes(blob)
    path = compile_stage2_cuda(s1, tmp_path/'program.hefra', hw_query=TARGET[sm], residue_format=fmt,
                               encode_route=route, evk_content_ids=ids, param_store_dir=store, num_slots=slots)
    shutil.rmtree(s1)
    res, params, imports, sites = _wire_contract(path, sm, fmt)
    expected_scopes = {'evk', route} if kind == 'weighted' else {'evk'}
    assert {p['scope'] for p in params} == expected_scopes
    if slots == 1 and kind == 'weighted':
        assert len(params) > 1 and len(res['slot_bytes']) == 1 and b'param.load_slot' in imports
        assert {r for _, _, _, bs in sites for r, *_ in bs if 2 <= r < PERSISTENT} == {2}
    if n >= 4096:
        names = {name for name, _, shared, _ in sites if shared > 0}
        assert {'hefra_ntt_cols_u64', 'hefra_ntt_rows_u64', 'hefra_intt_rows_u64', 'hefra_intt_cols_u64'} <= names
        assert int(res['workspace_bytes']) > 0
    out, stats = run_cuda_bundle(path, *inputs, cuda_uuid=uuid, bundle_sha256=sha256(path.read_bytes()).digest(),
                                          allowlist=(*BUILTINS, 'param.load_slot'), residue_format=fmt,
                                          output_words=len(want), mounts=mounts, param_store_dir=store)
    assert out == want  # every canonical residue, component/limb/coefficient order
    assert stats.invocations_completed == 1 and stats.device_kind == 2
    assert min(stats.h2d_bytes, stats.d2h_bytes, stats.reserved_vram_bytes) > 0
    assert stats.dispatch_submissions == len(sites) and stats.parameter_loads >= len(params)
    assert stats.live_allocations == stats.validation_bytes_read == stats.current_vram_bytes == 0
