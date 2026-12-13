"""M1 golden handoff: trace -> reload/AOT -> mounts-only HVM1 (three interpreters).

GPU tests: HEFRA_TEST_M1_GPU=1 HEFRA_RUNTIME_LIB=/absolute/libhefra_runtime.so
Optionally pin HEFRA_CUDA_ARCH=70|80; the driver honors CUDA_VISIBLE_DEVICES.
For the hybrid test HEFRA_TEST_WHEEL can name a wheel built with both extensions.

Export on the compiler host (no GPU/driver needed):
  python tests/test_m1_gpu_golden.py --export-bundles DIR --target-sm 70 --wrong-sm 80
Copy DIR and this script. On the deployment host, trust the manifest and files
as publisher inputs (not executable code from an untrusted third party):
  CUDA_VISIBLE_DEVICES=1 python3 -IS test_m1_gpu_golden.py --verify-exported DIR \
      --runtime-lib /absolute/libhefra_runtime.so
"""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
TARGET = {sm: ROOT / 'targets' / name for sm, name in
          [(70, '1x_v100_pcie.toml'), (80, '1x_a800_pcie.toml')]}
U32, U64 = 'canonical_u32_le', 'canonical_u64_le'
LARGE = 'large_n32768_slot1'
EXPORT = ('x4_u64', 'x4_u32', 'weighted_raw_slot1', LARGE)
SUMMARY = 'ext_hefra_host_summary_l2_stats'
EXTENSIONS = 'benchmarks/single_track_neg_opt,extensions/hefra_host_summary'


# Standalone reader of the public v1 C ABI (runtime.h, vm.h). Nothing above
# or on the --verify-exported path requires the source tree or site-packages.
U, L, I64, H, P = ct.c_uint32, ct.c_uint64, ct.c_int64, ct.c_void_p, ct.POINTER
B = P(ct.c_uint8)


class _Status(ct.Structure):
    _fields_ = [('code', ct.c_int), ('message', ct.c_char * 256)]


class _Mount(ct.Structure):
    _fields_ = [('path', ct.c_char_p), ('manifest_entry', U), ('binding_format', U)]


class _Deployment(ct.Structure):
    _fields_ = [('plan_id', U), ('exec_count', U), ('executables', H), ('cpu_target_hash', L),
                ('cuda_uuid', ct.c_uint8 * 16), ('manifest_bytes', B), ('manifest_size', ct.c_size_t),
                ('manifest_id', U), ('mount_count', U), ('mounts', P(_Mount))]


class _Options(ct.Structure):
    _fields_ = [('abi_version', U), ('struct_size', U), ('enabled_features', L), ('force_plan_id', U),
                ('allow_count', U), ('allowlist', P(ct.c_char_p)), ('bundle_sha256', B),
                ('deployment_count', U), ('reserved', U), ('deployments', P(_Deployment)),
                ('domain_count', U), ('reserved2', U), ('domains', H)]


class _View(ct.Structure):
    _fields_ = [('struct_size', U), ('dtype', U), ('data', H), ('byte_length', L), ('rank', U),
                ('writable', ct.c_uint8), ('reserved', ct.c_uint8 * 3), ('shape', I64 * 8)]


class _Args(ct.Structure):
    _fields_ = [('i64_args', P(I64)), ('num_i64_args', U), ('ref_args', P(H)), ('num_ref_args', U),
                ('i64_rets', P(I64)), ('num_i64_rets', U), ('ref_rets', P(H)), ('num_ref_rets', U)]


class _Inspection(ct.Structure):
    _fields_ = ([(k, U) for k in ('plan_id', 'candidates_tried', 'device_kind', 'quarantined')]
                + [(k, L) for k in ('invocations_completed', 'arena_bytes', 'workspace_bytes', 'slot_bytes',
                                    'staging_bytes', 'file_bytes_read', 'live_allocations', 'free_events',
                                    'dispatch_submissions', 'parameter_loads', 'invocation_wall_ns', 'h2d_bytes',
                                    'd2h_bytes', 'validation_bytes_read', 'reserved_vram_bytes', 'current_vram_bytes',
                                    'collective_cpu_copy_bytes', 'collective_local_d2d_bytes', 'collective_p2p_bytes',
                                    'collective_d2h_bytes', 'collective_h2d_bytes')]
                + [('rank_count', U), ('transport', U)])


def _abi_check():
    sizes = (H, _Mount, _Deployment, _Options, _View, _Args, _Inspection)
    assert sys.byteorder == 'little' and tuple(map(ct.sizeof, sizes)) == (8, 16, 72, 72, 96, 64, 192)


def _library(path):
    _abi_check()
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    for name, result, args in (
        ('runtime_abi_version', U, []), ('session_open', _Status, [B, ct.c_size_t, P(_Options), P(H)]),
        ('session_invoke', _Status, [H, U, P(_Args)]), ('session_close', _Status, [H]),
        ('session_destroy', None, [H]), ('session_inspect_full', _Status, [H, P(_Inspection)]),
        ('vm_alloc_host_view', H, [U, U, P(I64), P(_View)]), ('vm_inspect_host_view', ct.c_int32, [H, P(_View)]),
        ('vm_ref_release', None, [H]),
    ):
        fn = getattr(lib, 'hefra_' + name)
        fn.restype, fn.argtypes = result, args
    assert lib.hefra_runtime_abi_version() == 1
    return lib


def _gpu(target=None):
    driver = ct.CDLL('libcuda.so.1')

    def call(symbol, *args):
        err = getattr(driver, symbol)(*args)
        if err:
            raise RuntimeError(f'{symbol}: CUDA error {err}')

    call('cuInit', 0)
    count, device, major, minor = (ct.c_int() for _ in range(4))
    call('cuDeviceGetCount', ct.byref(count))
    arch = os.environ.get('HEFRA_CUDA_ARCH')
    for i in range(count.value):
        call('cuDeviceGet', ct.byref(device), i)
        call('cuDeviceGetAttribute', ct.byref(major), 75, device)
        call('cuDeviceGetAttribute', ct.byref(minor), 76, device)
        sm = 10 * major.value + minor.value
        if sm in TARGET and target in (None, sm) and arch in (None, str(sm)):
            uuid = (ct.c_uint8 * 16)()
            call('cuDeviceGetUuid_v2', ct.byref(uuid), device)
            assert any(uuid)
            return sm, bytes(uuid)
    raise RuntimeError(f'no supported visible CUDA GPU (bundle SM={target}, HEFRA_CUDA_ARCH={arch!r})')


def _ptr(data):
    return ct.cast(ct.c_char_p(data), B)  # ctypes retains the backing bytes


def _check(status, name):
    if status.code:
        raise RuntimeError(f'{name}: [{status.code}] {status.message.decode(errors="replace")}')


def _options(root, row, uuid, digest, allow):
    # All pointers refer to independently published deployment records; no
    # executable contracts, ordinals, or approvals inferred at open time.
    manifest = (root / row['catalog']).read_bytes()
    mounts = (_Mount * len(row['mounts']))(*[
        _Mount(os.fsencode(root / path), i, fmt) for path, i, fmt in row['mounts']])
    dep = _Deployment(plan_id=2, manifest_id=9, manifest_bytes=_ptr(manifest), manifest_size=len(manifest),
                      mount_count=len(mounts), mounts=mounts)
    dep.cuda_uuid[:] = uuid
    assert not dep.exec_count and not dep.executables and len(digest) == 32
    return _Options(abi_version=1, struct_size=ct.sizeof(_Options), force_plan_id=2,
                    enabled_features=int(row['residue_format'] == U32), bundle_sha256=_ptr(digest),
                    allow_count=len(allow), allowlist=(ct.c_char_p * len(allow))(*(s.encode('ascii') for s in allow)),
                    deployment_count=1, deployments=ct.pointer(dep))


def _inspect(lib, session):
    info = _Inspection()
    _check(lib.hefra_session_inspect_full(session, ct.byref(info)), 'inspect_full')
    assert info.device_kind == 2 and info.validation_bytes_read == 0 and not info.quarantined
    return info


def _check_view(v, tag, size, width):
    assert v.struct_size == ct.sizeof(_View) and v.data and v.rank == 1 and v.dtype == tag
    assert v.byte_length == size == v.shape[0] * width


def _twice(lib, session, root, row):
    """Inspect open, after each invoke, and after close (before destroy)."""
    tag, width = {U32: (7, 4), U64: (2, 8)}[row['residue_format']]
    vectors = [(root / path).read_bytes() for path in row['inputs']]
    expected = (root / row['expected']).read_bytes()
    assert expected == (root / row['cpu_expected']).read_bytes()
    assert len(expected) == row['output_words'] * width
    if all(len(v) != len(expected) for v in vectors):
        vectors.append(bytes(len(expected)))  # hal.download_like shape template
    inputs, out = (H * len(vectors))(), (H * 1)()
    info = _inspect(lib, session)
    def memory(s):
        return s.reserved_vram_bytes, s.current_vram_bytes, s.live_allocations

    before = memory(info)
    roots = row['root_bytes']  # arena, workspace, persistent, then physical slots
    assert len(roots) == 3 + row['expected_slot_count'] and roots[2] > 0
    assert before == (sum(roots), sum(roots), sum(n > 0 for n in roots)) and info.invocations_completed == 0
    assert (info.arena_bytes, info.workspace_bytes, info.slot_bytes) == (roots[0], roots[1], sum(roots[3:]))
    assert info.dispatch_submissions == row['init_sites'] > 0
    try:
        for i, data in enumerate(vectors):
            view = _View()
            inputs[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(I64(len(data) // width)), ct.byref(view))
            assert inputs[i] and view.writable
            _check_view(view, tag, len(data), width)
            ct.memmove(view.data, data, len(data))
        args = _Args(ref_args=inputs, num_ref_args=len(inputs), ref_rets=out, num_ref_rets=1)
        for n in (1, 2):
            _check(lib.hefra_session_invoke(session, row['export_ordinal'], ct.byref(args)), 'invoke')
            result = _View()
            assert out[0] and lib.hefra_vm_inspect_host_view(out[0], ct.byref(result))
            _check_view(result, tag, len(expected), width)
            actual = ct.string_at(result.data, result.byte_length)
            assert actual == expected, (row['name'], n, 'residue mismatch')
            lib.hefra_vm_ref_release(out[0])
            out[0] = None
            after = _inspect(lib, session)
            assert memory(after) == before and after.invocations_completed == n
            assert after.dispatch_submissions == info.dispatch_submissions + n * row['infer_sites']
            assert after.parameter_loads >= n * len(row['mounts']) and min(after.h2d_bytes, after.d2h_bytes) > 0
    finally:
        for ref in (*inputs, *out):
            if ref:
                lib.hefra_vm_ref_release(ref)
    _check(lib.hefra_session_close(session), 'close')
    closed = _inspect(lib, session)
    assert closed.live_allocations == closed.current_vram_bytes == 0 and closed.invocations_completed == 2
    return actual


def _open_case(lib, root, row, uuid, fault=None):
    data = (root / row['bundle']).read_bytes()
    digest, allow = bytes.fromhex(row['bundle_sha256']), list(row['allowlist'])
    assert sha256(data).digest() == digest, f"transfer corrupted {row['bundle']}"
    if fault == 'tamper':
        data = data[:-1] + bytes([data[-1] ^ 1])
    elif fault == 'digest':
        digest = bytes([digest[0] ^ 1]) + digest[1:]
    elif fault == 'uuid':
        uuid = bytes([uuid[0] ^ 1]) + uuid[1:]
    elif fault == 'allowlist':
        allow.remove('hal.upload')
    opts, session = _options(root, row, uuid, digest, allow), H()
    try:
        st = lib.hefra_session_open(_ptr(data), len(data), ct.byref(opts), ct.byref(session))
        if fault:
            reason = {'tamper': b'hash mismatch', 'digest': b'SHA-256', 'uuid': b'UUID is not visible',
                      'allowlist': b'unauthorized', 'wrong_sm': b'SM mismatch'}[fault]
            assert st.code and not session and reason in st.message, (fault, st.code, st.message)
            print(f"PASS {row['name']} / {fault}: open rejected ({st.message.decode()})", flush=True)
        else:
            _check(st, 'open ' + row['name'])
            assert session
            actual = _twice(lib, session, root, row)
            print(f"PASS {row['name']}: 2 invocations, {row['output_words']} words == CPU == Oracle, "
                  f"{row['exec_meta_count']} EXEC_META, no VRAM growth/leak", flush=True)
            return actual
    finally:
        if session:
            lib.hefra_session_destroy(session)


def _verify(root, runtime_lib, *, exported):
    manifest = json.loads((root / 'manifest.json').read_bytes())
    rows = manifest['cases']
    assert manifest['version'] == 1 and rows
    if exported:
        assert [row['name'] for row in rows] == list(EXPORT) and 'wrong_sm' in manifest
    sm, uuid = _gpu(manifest['target_sm'])
    lib = _library(runtime_lib)
    print(f'Verifying sm_{sm} UUID {uuid.hex()} using {runtime_lib}', flush=True)
    parity = {}
    for row in rows:
        assert row['target_sm'] == sm
        actual = _open_case(lib, root, row, uuid)
        if row['name'] in ('x4_static', 'x4_fused'):
            parity[row['name']] = actual
    if parity and manifest['nvptx']:
        assert parity['x4_fused'] == parity['x4_static'], 'NVPTX/static GPU mismatch'
    if 'wrong_sm' in manifest:
        assert manifest['wrong_sm']['target_sm'] != sm
        _open_case(lib, root, manifest['wrong_sm'], uuid, 'wrong_sm')
        for fault in ('tamper', 'digest', 'uuid', 'allowlist'):
            _open_case(lib, root, rows[0], uuid, fault)
    assert not any(name.partition('.')[0] in ('hefra', 'pytest', 'numpy', 'oracle') for name in sys.modules)


# Compiler/publisher side only. Keep imports local: the V100 host need not
# even have a hefra package, another tests/ file, or a matching Python ABI.
def _group(case):
    if case.startswith('weighted'):
        return 'weighted'
    if case in ('parity', 'negative', 'cli'):
        return 'x4_u64'
    return case


def _fields(group):
    from test_m0_golden import _catalog
    if group == LARGE:
        # Actual 60-bit primes below 2**60 (cli._PRIMES['single'] are ~40-bit).
        q = (1152921504606584833, 1152921504598720513, 1152921504597016577, 1152921504595968001)
        p = (1152921504595640321, 1152921504593412097)
        return 32768, q, p, (q[:3], q), (q[:2], q[2:])
    return _catalog(U32 if group == 'x4_u32' else U64)


def _scale(group, fields):
    from test_m0_golden import _bottom
    # Fixed point of one rounded square/rescale: rotate(x) needs only mod_drop.
    return float(fields[1][-1]) if group == LARGE else _bottom(group, fields[3])


def _large_oracle():
    from dataclasses import replace
    from random import Random
    from oracle import ckks
    from oracle.crypto_context import CryptoContext
    from oracle.rns_math import Poly, ntt
    from test_m0_golden import _flatten

    fields = _fields(LARGE)
    ctx = CryptoContext(*fields)
    lo, hi = ctx.basis_at_level
    scale = _scale(LARGE, fields)
    sk = ckks.keygen(ctx, 17)
    # Encrypt a small nonconstant coefficient polynomial directly. This skips
    # a quadratic slot encoder, NOT the full-size RLWE sample or key switches.
    plain = (int(scale / 8), int(-scale / 16)) + (0,) * (ctx.N - 2)
    pt = ntt(Poly.from_coeffs(plain, hi, ctx))
    secret = ntt(Poly.from_coeffs(sk.coeffs, hi, ctx))
    x = ckks.Ciphertext(ckks._rlwe(pt, secret, Random(23)), scale, sk.keyset)
    rk, rot = ckks.evk_gen_relin(sk, ctx, 31), ckks.evk_gen_rot(-1, sk, ctx, 37)
    sq = ckks.rescale_next(ckks.relin(ckks.mul(x, x), rk))
    z = ckks.mod_drop(ckks.rotate(x, -1, rot), lo)
    assert abs(sq.scale - z.scale) <= 8 * 2**-52 * z.scale
    out = ckks.add(sq, replace(z, scale=sq.scale))
    return [_flatten(x.components)], _flatten(out.components), [rk, rot]


def _words(fmt, values):
    assert sys.byteorder == 'little'
    return array('I' if fmt == U32 else 'Q', values).tobytes()


def _prepare(root, work, groups):
    """Publisher supplies exact expected vectors and full test keys, independent of AOT."""
    from test_m0_golden import _evk_blob, _oracle
    (root / 'vectors').mkdir()
    (work / 'keys').mkdir()
    fixtures = {}
    for group in groups:
        fmt = U32 if group == 'x4_u32' else U64
        if group == LARGE:
            inputs, want, keys = _large_oracle()
        else:
            inputs, want, by_level = _oracle(group, fmt)
            keys = by_level.values()
        ids = {}
        for key in keys:
            name = 'ks0.' + key.kind + ('' if key.galois_elt is None else f'.{key.galois_elt}')
            if name not in ids:
                blob = _evk_blob(key, fmt)
                ids[name] = sha256(blob).hexdigest()
                (work / 'keys' / ids[name]).write_bytes(blob)
        def save(label, words):
            rel = f'vectors/{group}.{label}.bin'
            (root / rel).write_bytes(_words(fmt, words))
            return rel
        fixtures[group] = dict(inputs=[save(f'in{i}', v) for i, v in enumerate(inputs)],
                               expected=save('oracle', want), output_words=len(want), ids=ids, residue_format=fmt)
    (work / 'fixtures.json').write_text(json.dumps(fixtures))


def _stage1(work, groups):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from test_m0_golden import FOLD, WEIGHTS, _models
    source = work / 'external-weights.f64'
    source.write_bytes(struct.pack('<4d', *WEIGHTS))
    models, hybrid, _ = _models(source)

    @fhe_func(logN=15, input_bounds={'x': .5})
    def large(x: fhe.Ciphertext):
        return x**2 + fhe.rotate(x, -1)

    for group in groups:
        fields = _fields(group)
        ctx = CryptoContext(*fields, catalog='dual' if group == 'x4_u32' else 'single',
                            security_profile='128-bit-ternary' if group == LARGE else 'test-only-ternary')
        profile = Profile(bottom_scale=_scale(group, fields))
        options = {}
        if group == 'activation':
            from hefra.bench.single_track_neg_opt import register_passes
            register_passes()
            compile_stage1(models[group], work / 'baseline.s1', context=ctx, profile=profile, host_pipeline=hybrid)
            options.update(host_pipeline=hybrid, extra_passes=(FOLD,))
        model = large if group == LARGE else models[group.replace('_', '-')]
        compile_stage1(model, work / group / 'model.s1', context=ctx, profile=profile, **options)
    source.unlink()


def _rns_ops(s1):
    from hefra.stage1.native import verify_rns_artifact
    art = verify_rns_artifact(s1)
    fn, = art.module.body.operations
    return [op.operation.name for op in fn.regions[0].blocks[0].operations], art.manifest


def _hds_sites(table):
    magic, version, flags, n, cpu = struct.unpack_from('<4sIIIQ', table)
    assert (magic, version, flags, cpu) == (b'HDS1', 2, 0, 0) and n > 0
    pos = 24
    for _ in range(n):
        fields = struct.unpack_from('<14I', table, pos)
        pos += 56
        roots = [struct.unpack_from('<I', table, pos + 48 * i)[0] for i in range(fields[12])]
        pos += 48 * len(roots)
        end = pos + 1 + table[pos]
        yield fields[0], fields[-1], table[pos+1:end].decode('ascii'), roots
        pos = end
    assert pos == len(table)


def _wire_policy(path, sm, fmt, exec_count, group, route):
    from hefra.stage2 import inspect_bundle
    data = path.read_bytes()
    report = inspect_bundle(path)
    records = {r['id']: r for r in report['toc']}

    def section(i, kind):
        r = records[i]
        assert r['kind'] == kind
        return data[r['offset']:r['offset'] + r['length']]

    plan = report['plans']['2']['metadata']
    res = plan['resources']
    assert (res['target_sm'], res['device_kind'], plan['residue_format']) == (sm, 'cuda', fmt)
    assert int(plan['feature_bits']) == (fmt == U32)
    ids = plan['exec_meta_ids']
    assert len(ids) == exec_count == sum(r['kind'] == 'EXEC_META' for r in records.values())
    images = set()
    for i in ids:
        meta = json.loads(section(i, 'EXEC_META'))
        elf = section(meta['image_id'], 'CUDA_CUBIN')
        images.add(sha256(elf).digest())
        assert elf[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<HH', elf, 16) == (2, 190)
        assert struct.unpack_from('<4sIII', section(meta['cuda_meta_id'], 'RODATA')) == (b'HCK1', 1, 0, sm)
    assert len(images) == exec_count
    sites = list(_hds_sites(section(plan['dispatch_table_id'], 'RODATA')))
    assert {eid for eid, init, _, _ in sites if not init} == set(ids), 'unused inference image'
    sidecar = ROOT / 'runtime/cuda/rns_dispatch_kernels.meta.json'
    static = {k['entry_name'] for k in json.loads(sidecar.read_bytes())['kernels']}
    assert all((eid == ids[0]) == (name in static) for eid, _, name, _ in sites)
    entries = report['plans']['2']['param_index']['entries']
    imports = section(plan['imports_id'], 'IMPORTS')
    assert b'param.load_slot' in imports and len(res['slot_bytes']) == 1
    assert {r for _, _, _, roots in sites for r in roots if 2 <= r < 0xffffffff} == {2}
    if group == 'weighted':
        assert len(entries) > 1 and {e['scope'] for e in entries} == {'evk', route}
    if group == LARGE:
        assert len(entries) == 2 and all(e['scope'] == 'evk' for e in entries)
        names = {name for _, init, name, _ in sites if not init}
        assert {'hefra_' + op + '_u64' for op in ('ntt_cols', 'ntt_rows', 'intt_rows', 'intt_cols',
                'garner', 'mod_up', 'rescale_last', 'key_switch_inner')} <= names
        if exec_count == 1:  # NVPTX can fuse the automorphism into a pointwise executable
            assert 'hefra_automorphism_ntt_u64' in names
        assert {'hefra_mod_down_u64', 'hefra_mod_down_add_u64'} & names
        assert int(res['workspace_bytes']) > 0
    code = section(plan['vm_code_id'], 'VM_CODE')
    assert code[:5] == b'HVM1\x02' and code[5] in (0, 1) and int(res['persistent_bytes']) > 0
    init = sum(flag for _, flag, _, _ in sites)
    assert 0 < init < len(sites)
    roots = [int(res[k]) for k in ('arena_bytes', 'workspace_bytes', 'persistent_bytes')]
    roots.extend(map(int, res['slot_bytes']))
    return dict(export_ordinal=1-code[5], exec_meta_count=exec_count, expected_slot_count=1,
                root_bytes=roots, init_sites=init, infer_sites=len(sites)-init), entries


def _attach_keys(store, work, ids):
    (store / 'evk').mkdir(parents=True, exist_ok=True)
    for digest in set(ids.values()):
        os.link(work / 'keys' / digest, store / 'evk' / (digest + '.bin'))


def _input_words(root, row):
    code = 'I' if row['residue_format'] == U32 else 'Q'
    return [array(code, (root / p).read_bytes()) for p in row['inputs']]


def _record_catalog(root, path, store, fmt, entries):
    from hefra.stage2 import _native_runtime as rt
    manifest, ordinals = rt._catalog(rt._library(), store, path.read_bytes(), entries, 9, fmt)
    file = store / 'catalog.hfr'  # native PARAM_INDEX serialized from publisher's manifest.json
    file.write_bytes(manifest)
    mounts = []
    for e, ordinal in zip(entries, ordinals, strict=True):
        scope, key = e['scope'], e['content_id']
        p = store / scope / (key + '.bin')
        assert p.stat().st_size == int(e['byte_length']) and sha256(p.read_bytes()).hexdigest() == key
        mounts.append([str(p.relative_to(root)), ordinal, rt.wire.binding_format(e, fmt)])
    assert len(mounts) == len(ordinals)
    return str(file.relative_to(root)), mounts


def _cli(*args, env=None):
    import subprocess
    return subprocess.check_output([sys.executable, '-m', 'hefra.cli', *map(str, args)], env=env, text=True)


def _stage2(root, work, sm, cases, wrong_sm):
    from hefra import mlir
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda, run_cpu_bundle
    from test_m0_golden import BUILTINS
    fixtures = json.loads((work / 'fixtures.json').read_bytes())
    nvptx = mlir.has_nvptx_codegen()
    if os.environ.get('HEFRA_PROFILE') == 'aot-cuda':
        assert nvptx, 'aot-cuda requested but this compiler has no NVPTX backend'
    manifest = dict(version=1, target_sm=sm, cases=[], nvptx=nvptx)
    for case in cases:
        group = _group(case)
        s1 = work / group / 'model.s1'
        ops, meta = _rns_ops(s1)
        if group == 'activation':
            base, _ = _rns_ops(work / 'baseline.s1')
            assert base.count('rns.poly_neg') == 6 and 'rns.poly_neg' not in ops
            assert ops.count('rns.poly_sub') == base.count('rns.poly_sub') + 2
            assert len(meta['recipes']) == 1 and meta['host_pipeline']['ops'][-1]['callee'] == SUMMARY
        elif group.startswith('x4'):
            assert ('rns.rescale_basis' if group == 'x4_u32' else 'rns.rescale_last') in ops
        elif group == LARGE:
            assert 'rns.automorphism' in ops
        row = fixtures[group].copy()
        ids, fmt = row.pop('ids'), row['residue_format']
        route = case.split('_')[1] if group == 'weighted' else 'auto'
        options = dict(residue_format=fmt, encode_route=route, evk_content_ids=ids)
        cpu_store = work / case / 'cpu-params'
        _attach_keys(cpu_store, work, ids)
        cpu = compile_stage2_cpu(s1, work / 'cpu.hefra', param_store_dir=cpu_store, **options)
        inputs = _input_words(root, row)
        shape = row['output_words'] if all(len(v) != row['output_words'] for v in inputs) else None
        hybrid = group == 'activation'
        if hybrid:
            from hefra.ext.hefra_host_summary import register_ext_funcs
            register_ext_funcs()
        allow = BUILTINS + ((SUMMARY,) if hybrid else ())
        words, summary, stats = run_cpu_bundle(cpu, *inputs, output_words=shape, param_store_dir=cpu_store,
                                               summary=[-7.25, 3., .75] if hybrid else None, allowlist=allow,
                                               residue_format=fmt, bundle_sha256=sha256(cpu.read_bytes()).digest())
        assert summary == ([3., -3.5, 7.25] if hybrid else None)
        assert stats.invocations_completed == 1 and stats.validation_bytes_read == stats.live_allocations == 0
        cpu_data = _words(fmt, words)
        assert cpu_data == (root / row['expected']).read_bytes(), (case, 'CPU != Oracle')
        row['cpu_expected'] = f'vectors/{case}.cpu.bin'
        (root / row['cpu_expected']).write_bytes(cpu_data)

        variants = [(case, sm, nvptx)]
        if case == 'parity':
            variants = [('x4_static', sm, False)] + ([('x4_fused', sm, True)] if nvptx else [])
        if wrong_sm and group == 'x4_u64':
            variants.append(('wrong_sm', wrong_sm, nvptx))
        for name, target, fused in variants:
            store = root / 'params' / name
            _attach_keys(store, work, ids)
            path = root / (name + '.hefra')
            if case == 'cli':
                keyfile = work / 'ids.json'
                keyfile.write_text(json.dumps(ids))
                _cli('compile', s1, '--plan', TARGET[target], '--param-store', store, '--num-slots', 1,
                     '--evk-content-ids', keyfile, '-o', path)
                plan, = json.loads(_cli('inspect', path, '--json'))['plans'].values()
                assert plan['vm_format'] == 'HVM1' and plan['metadata']['resources']['target_sm'] == sm
            else:
                compile_stage2_cuda(s1, path, hw_query=TARGET[target], fuse_pointwise_nvptx=fused,
                                    param_store_dir=store, num_slots=1, **options)
            wire, entries = _wire_policy(path, target, fmt, 1 + fused, group, route)
            catalog, mounts = _record_catalog(root, path, store, fmt, entries)
            record = dict(row, **wire, name=name, bundle=path.name, bundle_sha256=sha256(path.read_bytes()).hexdigest(),
                          target_sm=target, store=str(store.relative_to(root)), catalog=catalog, mounts=mounts,
                          allowlist=[*allow, 'param.load_slot'])
            if name == 'wrong_sm':
                manifest[name] = record
            else:
                manifest['cases'].append(record)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def _run_host(root, lib):
    from hefra.ext.hefra_host_summary import register_ext_funcs
    from hefra.stage2 import run_cuda_bundle
    register_ext_funcs()
    sm, uuid = _gpu()
    row, = json.loads((root / 'manifest.json').read_bytes())['cases']
    assert row['target_sm'] == sm and not os.environ['PATH']
    words, summary, info = run_cuda_bundle(root / row['bundle'], *_input_words(root, row), runtime_lib=lib,
                                           cuda_uuid=uuid, summary=[-7.25, 3., .75], output_words=row['output_words'],
                                           residue_format=row['residue_format'], allowlist=tuple(row['allowlist']),
                                           param_store_dir=root / row['store'], bundle_sha256=bytes.fromhex(row['bundle_sha256']))
    assert summary == [3., -3.5, 7.25]  # extension ABI: count, sum, max(abs)
    actual = _words(row['residue_format'], words)
    assert actual == (root / row['cpu_expected']).read_bytes() == (root / row['expected']).read_bytes()
    assert info.invocations_completed == 1 and info.dispatch_submissions == row['init_sites'] + row['infer_sites']
    assert info.device_kind == 2 and info.validation_bytes_read == info.live_allocations == info.current_vram_bytes == 0
    maps = [Path(line.split(None, 5)[-1]) for line in Path('/proc/self/maps').read_text().splitlines()]
    mapped = {p.resolve() for p in maps if p.name.startswith('libhefra_runtime.so') or p == Path(lib)}
    assert mapped == {Path(lib).resolve()}, f'duplicate host registry: {mapped}'


def _cli_trace(work, env):
    import subprocess
    fields = _fields('x4_u64')
    source = work / 'model.py'
    source.write_text(f'''from hefra import dsl
from hefra.dsl import fhe
from hefra.stage1 import CryptoContext, Profile
ctx = CryptoContext(*{fields!r}, security_profile='test-only-ternary')
@dsl.fhe_func(logN=3, context=ctx, profile=Profile(bottom_scale={_scale('x4_u64', fields)!r}), input_bounds={{'x': .5}})
def graph(x: fhe.Ciphertext):
    return x**4 + x
''')
    s1 = work / 'x4_u64' / 'model.s1'
    subprocess.run([sys.executable, '-m', 'hefra.cli', 'compile', source, '--stage1-only', '-o', s1,
                    '--cache-dir', work / 'cache'], env=env, check=True)
    assert (s1 / 'program.rns.mlirbc').is_file()
    source.unlink()


def _cli_serve(root, lib, env):
    import subprocess
    row, = json.loads((root / 'manifest.json').read_bytes())['cases']
    sm, uuid = _gpu()
    assert row['target_sm'] == sm
    inputs = [v.tolist() for v in _input_words(root, row)]
    request = {k: row[k] for k in ('allowlist', 'residue_format', 'bundle_sha256', 'output_words')}
    request.update(inputs=inputs, runtime_lib=lib, cuda_uuid=uuid.hex(), param_store_dir=str(root / row['store']))
    path = root / 'request.json'
    path.write_text(json.dumps(request))
    # Observe imports in the actual `-m` process, not in the pytest parent.
    proc = subprocess.run([sys.executable, '-X', 'importtime', '-m', 'hefra.cli', 'run', root / row['bundle'],
                           '--plan', 'cuda', '--params', path], env=env, capture_output=True, text=True)
    assert not proc.returncode, proc.stderr
    modules = {line.rsplit('|', 1)[-1].strip() for line in proc.stderr.splitlines() if line.startswith('import time:')}
    assert 'hefra.stage2._native_runtime' in modules and not {'hefra._mlir', 'hefra.mlir'} & modules
    words, = json.loads(proc.stdout)
    assert _words(row['residue_format'], words) == (root / row['expected']).read_bytes()


def _extension_env(tmp, env):
    """An editable extension import would try to run CMake in the PATH-less server.

    Reuse a suitable installed wheel, or stage one opt-in wheel for all three
    children, as in M0. Never build anything in the execution process.
    """
    import subprocess
    import zipfile
    from hefra._native.loader import installed_bundle_root
    from hefra._native.manifest import read_bundle_manifest_raw
    env = dict(env, HEFRA_EXTENSIONS=EXTENSIONS)
    wheel = os.environ.get('HEFRA_TEST_WHEEL')
    if not wheel:
        base = installed_bundle_root()
        if base and set(EXTENSIONS.split(',')) <= read_bundle_manifest_raw(base)['extensions'].keys():
            return env
        # build_wheel must import *this checkout*, even if the caller is using
        # an installed compiler wheel that doesn't contain the optional pass.
        source_site = tmp / 'source'
        source_site.mkdir()
        (source_site / 'hefra').symlink_to(ROOT / 'python-core', target_is_directory=True)
        build_env = dict(env, PYTHONPATH=str(source_site) + os.pathsep + env.get('PYTHONPATH', ''))
        subprocess.run([sys.executable, ROOT / 'scripts/build_wheel.py', '--extensions', EXTENSIONS,
                        '--allow-non-packaged', '--dialects', 'func,arith', '--passes', 'none',
                        '--output-dir', tmp], env=build_env, check=True)
        wheel, = tmp.glob('*.whl')
    site = tmp / 'site'
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    return dict(env, PYTHONPATH=str(site) + os.pathsep + env.get('PYTHONPATH', ''))


def _child(action, payload, env, *, bare=False):
    import subprocess
    subprocess.run([sys.executable, *(['-IS'] if bare else []), SCRIPT, '--worker', action],
                   env=env, input=json.dumps(payload), text=True, check=True)


def _handoff(root, cases, sm, *, wrong_sm=None, runtime_lib=None):
    import tempfile
    root = Path(root).resolve()
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise ValueError(f'use an empty output directory: {root}')
    groups = list(dict.fromkeys(map(_group, cases)))
    env = os.environ.copy()
    env.setdefault('HEFRA_CUDA_KERNEL_DIR', str(ROOT / 'runtime/cuda'))
    env.setdefault('HEFRA_CUDA_ARCH', str(sm))
    with tempfile.TemporaryDirectory(prefix='m1-profile-') as profile:
        if 'activation' in cases:
            env = _extension_env(Path(profile), env)
        offline = dict(env, CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory(prefix='.compiler-', dir=root) as tmp:
            work = Path(tmp)
            _prepare(root, work, groups)
            payload = dict(work=tmp, root=str(root), sm=sm, cases=cases, groups=groups, wrong_sm=wrong_sm)
            if cases == ['cli']:
                _cli_trace(work, offline)
            else:
                _child('trace', payload, offline)
            assert not (work / 'external-weights.f64').exists()
            _child('aot', payload, offline)
        # The trace, raw sources, secrets/compile sidecars, CPU .hefra and
        # every model.s1 have gone away before *any* serving interpreter starts.
        assert not list(root.rglob('*.s1')) and not list(root.rglob('*.f64'))
        if runtime_lib is None:
            return
        env.update(PATH='')
        payload = dict(root=str(root), runtime_lib=runtime_lib)
        if cases == ['activation']:
            env['LD_PRELOAD'] = ' '.join(filter(None, (runtime_lib, env.get('LD_PRELOAD'))))
            _child('host', payload, env)
        elif cases == ['cli']:
            _cli_serve(root, runtime_lib, env)
        else:
            env.pop('PYTHONPATH', None)
            _child('serve', payload, env, bare=True)


def _worker(action):
    args = json.load(sys.stdin)
    root = Path(args['root'])
    if action == 'trace':
        _stage1(Path(args['work']), args['groups'])
    elif action == 'aot':
        _stage2(root, Path(args['work']), args['sm'], args['cases'], args['wrong_sm'])
    elif action == 'host':
        _run_host(root, args['runtime_lib'])
    else:
        assert action == 'serve' and os.environ['PATH'] == ''
        _verify(root, args['runtime_lib'], exported=False)


def _main():
    if not __debug__:
        raise RuntimeError('do not disable verification assertions with -O')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export-bundles', '--export-v100', type=Path, metavar='DIR', help='publish to an empty directory')
    mode.add_argument('--verify-exported', type=Path, metavar='DIR', help='verify using only the standalone CUDA runtime')
    mode.add_argument('--worker', choices=('trace', 'aot', 'serve', 'host'), help=argparse.SUPPRESS)
    parser.add_argument('--target-sm', type=int, choices=(70, 80), default=70)
    parser.add_argument('--wrong-sm', type=int, choices=(70, 80), default=80)
    parser.add_argument('--runtime-lib', default=os.environ.get('HEFRA_RUNTIME_LIB'))
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker)
    elif args.export_bundles:
        if args.wrong_sm == args.target_sm:
            parser.error('--wrong-sm must differ from --target-sm')
        _handoff(args.export_bundles, EXPORT, args.target_sm, wrong_sm=args.wrong_sm)
        print(f'Published sm_{args.target_sm} golden handoff in {args.export_bundles}')
    elif not args.runtime_lib:
        parser.error('provide --runtime-lib or HEFRA_RUNTIME_LIB')
    else:
        os.environ['PATH'] = ''
        _verify(args.verify_exported.resolve(), args.runtime_lib, exported=True)


def pytest_generate_tests(metafunc):
    # No pytest import at module scope, even if a deployer imports this file.
    if 'case' in metafunc.fixturenames:
        metafunc.parametrize('case', ['x4_u64', 'x4_u32', 'weighted_pt_slot1', 'weighted_coeff_slot1',
                                      'weighted_raw_slot1', 'activation', LARGE, 'negative', 'parity', 'cli'])


def test_m1_gpu_golden(case, tmp_path):
    if os.environ.get('HEFRA_TEST_M1_GPU') != '1':
        import pytest
        pytest.skip('set HEFRA_TEST_M1_GPU=1 for isolated sm_70/sm_80 hardware verification')
    runtime_lib = os.environ.get('HEFRA_RUNTIME_LIB')
    assert runtime_lib, 'set HEFRA_RUNTIME_LIB to the standalone CUDA DSO'
    sm, _ = _gpu()
    _handoff(tmp_path, [case], sm, wrong_sm=150-sm if case == 'negative' else None,
             runtime_lib=str(Path(runtime_lib).resolve(strict=True)))


def test_offline_large_rns_handoff(tmp_path):
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        import pytest
        pytest.skip('set HEFRA_TEST_NATIVE=1 for native offline trace (no GPU or nvcc needed)')
    _stage1(tmp_path, [LARGE])
    ops, _ = _rns_ops(tmp_path / LARGE / 'model.s1')
    assert {'rns.mod_up', 'rns.mod_down', 'rns.key_switch_inner', 'rns.rescale_last', 'rns.ntt',
            'rns.intt', 'rns.automorphism'} <= set(ops)


def test_standalone_abi_and_large_catalog():
    from oracle.crypto_context import CryptoContext
    _abi_check()
    ctx = CryptoContext(*_fields(LARGE))
    assert ctx.N == 32768 and all(p.bit_length() == 60 and p % 65536 == 1 for p in ctx.extended_basis)
    assert len(ctx.digit_partition) == 2


if __name__ == '__main__':
    _main()
