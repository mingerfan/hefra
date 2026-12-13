"""Large-ring S2-0 tests: real HDS1 bytes, independent CKKS oracle and native workers."""
from array import array
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
import platform
import struct

import pytest

from oracle import ckks
from oracle.crypto_context import CryptoContext as OracleContext
from oracle.rns_math import poly_add
from test_m0_golden import BUILTINS, SLOTS, U32, U64, WEIGHTS, _bottom, _divisor, _evk_blob, _flatten

native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native CPU AOT')
_CRT = {'rns.mod_up', 'rns.mod_down', 'rns.rescale_basis', 'rns.rescale_last'}


def test_tile_policy():
    from hefra.hw import DeviceLimits
    from hefra.stage2._native_geometry import plan_geometry
    host = DeviceLimits(8 << 30, 16, 1)

    def geometry(n, hw=None):
        return plan_geometry('flow.executable', n, 5, 8, hw=hw)

    assert geometry(64, host).grid == (1, 5, 1)
    assert geometry(256, host).grid == (2, 5, 1)
    assert geometry(4096).tile_n > geometry(4096, host).tile_n >= 256


@native
def test_static_launch_reader():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_mlir import _constant
    from hefra.stage2._native_geometry import read_launch_geometry
    with create_context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            ty = ir.IntegerType.get_signless(64)

            def read(dims):
                return read_launch_geometry([_constant(d, ty) for d in dims])

            assert read((2, 3, 4, 1, 1, 1, 0)) == ((2, 3, 4), (1, 1, 1), 0)
            for dims in ((1,)*6, (1,)*7, (0, 1, 1, 1, 1, 1, 0), (2**32, 1, 1, 1, 1, 1, 0),
                         (2**31, 2**31, 4, 1, 1, 1, 0), (1, 1, 1, 2**31, 2**31, 4, 0)):
                with pytest.raises(ValueError):
                    read(dims)


def _context(n, fmt):
    # All primes are 1 mod 16384. Keep two bottom limbs and drop one or
    # two real primes per level; the full EVKs each span multiple digits.
    if fmt == U64:
        q = (562949952847873, 562949952798721, 1099511480321, 1099510890497)
        p, sizes = (36028797018652673, 36028797017571329), (2, 3, 4)
    else:
        q = (268369921, 268271617, 268238849, 268189697, 268091393, 268042241)
        p, sizes = (267943937, 267550721, 267436033), (2, 4, 6)
    levels = tuple(q[:m] for m in sizes)
    return n, q, p, levels, tuple(q[i:i+2] for i in range(0, len(q), 2))


def _model(kind, log_n, source):
    from hefra.dsl.native import fhe, fhe_func

    @fhe_func(logN=log_n, input_bounds={'x': .5})
    def x4(x: fhe.Ciphertext):
        return x**4 + x

    @fhe_func(logN=log_n, input_bounds={'x': .5})
    def weighted(x: fhe.Ciphertext):
        w = fhe.const_raw('weights', path=source, shape=(len(WEIGHTS),))
        return fhe.add_plain(fhe.conjugate(fhe.mul_plain(fhe.rotate(x, -1), w)), w)

    return x4 if kind == 'x4' else weighted


def _oracle(ctx, kind, bottom):
    levels = ctx.basis_at_level
    scales = [bottom]
    for level in (1, 2):
        scales.append(math.sqrt(_divisor(levels, level) * scales[-1]))
    sk = ckks.keygen(ctx, 17)
    x = ckks.encrypt(SLOTS, levels[2], scales[2], sk, ctx, 23)
    if kind == 'x4':
        key = ckks.evk_gen_relin(sk, ctx, 31)
        z = x
        for _ in range(2):
            z = ckks.rescale_next(ckks.relin(ckks.mul(z, z), key))
        assert math.isclose(z.scale, x.scale, rel_tol=8*2**-52)
        z = ckks.add(z, replace(ckks.mod_drop(x, z.basis), scale=z.scale))
        keys = [key]
    else:
        rot, conj = ckks.evk_gen_rot(-1, sk, ctx, 37), ckks.evk_gen_conj(sk, ctx, 41)
        z = ckks.rotate(x, -1, rot)
        s = _divisor(levels, 2)*scales[1]/z.scale
        z = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt(WEIGHTS, z.basis, s, ctx=ctx), s))
        z = ckks.conjugate(z, conj)
        w = ckks.encode_pt(WEIGHTS, z.basis, z.scale, ctx=ctx)
        z = replace(z, components=(poly_add(z.components[0], w), z.components[1]))
        keys = [rot, conj]
    return _flatten(x.components), _flatten(z.components), keys


def _flow_sites(s1):
    """Identify sites independently from the wire geometry, in program order."""
    from hefra.mlir import inspect_type, ir, passmanager, selected_components
    from hefra.stage1.native import verify_rns_artifact
    flow = verify_rns_artifact(s1).module
    sites = []
    with flow.context, ir.Location.unknown():
        flow.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@cpu, [0]>')
        # These nonzero inputs need no constant folding. Account for the
        # shared ct_unpack in x**4 + x before counting actual hardware sites.
        if 'cse' in selected_components()['passes']:
            passmanager.PassManager.parse('builtin.module(cse)').run(flow.operation)
        passmanager.PassManager.parse('builtin.module(hefra-flow-fuse-pointwise)').run(flow.operation)
        fn, = (op for op in flow.body.operations if op.operation.name == 'func.func')
        for op in fn.regions[0].blocks[0].operations:
            name = op.operation.name
            if name in ('rns.raw_ref', 'rns.evk_ref') or not (name == 'flow.dispatch' or name.startswith('rns.')):
                continue
            t = op.results[0].type
            if isinstance(t, ir.RankedTensorType):
                t = t.element_type
            sites.append((name, len(inspect_type(t)['basis'])))
    return sites


def _check_hds(path, sites, *, serial, raw):
    data = path.read_bytes()
    _, _, _, _, toc, count = struct.unpack_from('<4sHHQQI', data)
    sections = {}
    for i in range(count):
        _, ident, off, n = struct.unpack_from('<IIQQ', data, toc+64*i)
        sections[ident] = data[off:off+n]
    plan = json.loads(sections[2])
    assert (int(plan['resources']['workspace_bytes']) > 0) == raw
    table = sections[plan['dispatch_table_id']]
    baseline, machine = {'x86_64': (0xf5f1722889ca197a, 62),
                         'aarch64': (0x23afebea58df38d8, 183)}[platform.machine()]
    assert struct.unpack_from('<4sIIIQ', table) == (b'HDS1', 1, 0, len(sites), baseline)
    eid, = plan['exec_meta_ids']
    elf = sections[json.loads(sections[eid])['image_id']]
    assert elf[:6] == b'\x7fELF\x02\x01'  # ELF64, little-endian
    assert struct.unpack_from('<HH', elf, 16) == (3, machine)  # ET_DYN
    pos = 24
    for name, limbs in sites:
        fields = struct.unpack_from('<14I', table, pos)
        gx, gy, gz, bx, by, bz, shared = fields[4:11]
        assert (gz, bx, by, bz, shared) == (1, 1, 1, 1, 0)
        if serial or name == 'rns.encode_ckks':
            assert (gx, gy) == (1, 1)
        elif name in ('rns.ntt', 'rns.intt'):
            assert (gx, gy) == (1, limbs)
        else:
            assert gx > 1 and gy == (1 if name in _CRT else limbs), (name, fields)
        pos += 56
        for _ in range(fields[12]):
            resource, = struct.unpack_from('<I', table, pos)
            assert resource != 1 or (raw and name == 'rns.encode_ckks')
            pos += 48
        pos += 1 + table[pos]
    assert pos == len(table)


def _repeat(path, fmt, words, expected, mounts, store, nsites):
    """Invoke twice *without* reopening the session, reusing workers, arena and slots."""
    from hefra.stage2 import _native_runtime as rt
    lib, data = rt._library(), path.read_bytes()
    digest = sha256(data).digest()
    opts = rt._options(digest, BUILTINS)
    opts.enabled_features, opts.force_plan_id = rt.wire.features(fmt), rt.wire.PLAN
    rt._attach_mounts(opts, lib, data, digest, fmt, mounts, store)
    tag, code = rt._RESIDUES[fmt]
    vectors = [array(code, words), array(code, [0])*len(expected)]
    args, out = (rt._Handle*2)(), (rt._Handle*1)()
    with rt._session(lib, data, opts) as session:
        try:
            for i, vec in enumerate(vectors):
                shape, view = rt._I64(len(vec)), rt._View()
                args[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(shape), ct.byref(view))
                assert args[i] and view.byte_length == len(vec)*vec.itemsize
                ct.memmove(view.data, vec.buffer_info()[0], view.byte_length)
            call = rt._Args(ref_args=args, num_ref_args=2, ref_rets=out, num_ref_rets=1)
            for _ in range(2):
                rt._check(lib.hefra_session_invoke(session, 0, ct.byref(call)), 'invoke')
                assert rt._read_result(lib, out[0], tag, code, len(expected)) == expected
                lib.hefra_vm_ref_release(out[0])
                out[0] = None
        finally:
            for ref in (*args, *out):
                if ref:
                    lib.hefra_vm_ref_release(ref)
        rt._check(lib.hefra_session_close(session), 'close')
        stats = rt.HefraSessionInspection()
        rt._check(lib.hefra_session_inspect_full(session, ct.byref(stats)), 'inspect')
        assert stats.invocations_completed == 2 and stats.dispatch_submissions == 2*nsites
        assert stats.validation_bytes_read == stats.live_allocations == 0


@native
@pytest.mark.parametrize('n,fmt', [(4096, U64), (4096, U32), (8192, U64)])
@pytest.mark.parametrize('kind', ['x4', 'weighted'])
def test_multicore_oracle(tmp_path, n, fmt, kind):
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from hefra.stage2.native import compile_stage2_cpu, run_cpu_bundle
    fields = _context(n, fmt)
    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    bottom = _bottom(kind, ctx.basis_at_level)
    source, s1, store = (tmp_path / name for name in ('weights.f64', 'model.s1', 'params'))
    source.write_bytes(struct.pack('<4d', *WEIGHTS))
    model = _model(kind, n.bit_length()-1, source)
    compile_stage1(model, s1, context=ctx, profile=Profile(bottom_scale=bottom))
    source.unlink()
    sites = _flow_sites(s1)
    assert {name for name, _ in sites} >= {'flow.dispatch', 'rns.ntt', 'rns.intt', 'rns.mod_up',
                                           'rns.mod_down', 'rns.rescale_basis' if fmt == U32 else 'rns.rescale_last'}
    inputs, expected, keys = _oracle(OracleContext(*fields), kind, bottom)
    key_ids, mounts = {}, {}
    for key in keys:
        blob = _evk_blob(key, fmt)
        digest = sha256(blob).hexdigest()
        name = 'ks0.' + key.kind + ('' if key.galois_elt is None else '.' + str(key.galois_elt))
        key_ids[name] = digest
        mount = mounts['evk', digest] = tmp_path / digest
        mount.write_bytes(blob)
    raw = kind == 'weighted' and n == 4096 and fmt == U64
    # Compare one full CRT + relin circuit against the single-workgroup specialization too.
    differential = (kind, n, fmt) == ('x4', 4096, U64)
    for serial in ((False, True) if differential else (False,)):
        path = compile_stage2_cpu(s1, tmp_path / f'{serial}.hefra', residue_format=fmt, evk_content_ids=key_ids,
                                  param_store_dir=store, encode_route='raw' if raw else 'coeff',
                                  force_single_workgroup=serial)
        _check_hds(path, sites, serial=serial, raw=raw)
        _repeat(path, fmt, inputs, expected, mounts, store, len(sites))
        if differential and not serial:
            bad = inputs.copy()
            bad[-1] = fields[1][-1]  # second component, last limb, last coefficient tile
            with pytest.raises(RuntimeError, match=r'hefra_session_invoke failed \(5\)'):
                run_cpu_bundle(path, bad, output_words=len(expected), residue_format=fmt, mounts=mounts,
                               param_store_dir=store, bundle_sha256=sha256(path.read_bytes()).digest(), allowlist=BUILTINS)
