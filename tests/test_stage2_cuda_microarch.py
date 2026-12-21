"""R1/R2a: static-image audit, exact CRT arithmetic and real CUDA site expansion."""
from collections import Counter
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
from itertools import islice
import json
from math import prod
import os
from random import Random
import re
import struct
import subprocess
from types import SimpleNamespace

import pytest

from oracle import rns_math as rns
from oracle.crypto_context import _is_prime
from test_region_c2s_exec import build_signed
from test_stage2_cuda import GPU, PERSISTENT, ROOT, SIDECAR, U32, U64, _catalog, _stage1
from test_stage2_multigpu import OFFLINE, _require_sm70
from test_stage2_ntt_crt_cuda import _compile


@pytest.mark.parametrize('mode', ['off', 'auto', 'on'])
def test_basis_conv_policy(mode):
    from hefra.stage2._native_fusion import FusionPolicy, resolve_fusions
    assert FusionPolicy().basis_conv == 'off'
    for spec in (FusionPolicy(basis_conv=mode), {'basis_conv': mode}, [f'basis_conv={mode}']):
        p = resolve_fusions(spec, backend='cuda', ranks=1)
        key = dict(p.cache_key())
        assert bool(key.pop('basis_conv_selector', None)) == (mode == 'auto')
        assert p.basis_conv == mode and key == p.to_dict()
        assert ('basis_conv' in p.to_dict()) == (mode != 'off')
        for backend, ranks in [('cuda', 2), ('cpu', 1)]:
            assert resolve_fusions(spec, backend=backend, ranks=ranks).basis_conv == 'off'
    with pytest.raises(ValueError, match='invalid mode'):
        resolve_fusions(FusionPolicy(basis_conv='12'), backend='cpu', ranks=1)


def test_basis_conv_auto_profile():
    from hefra.stage2._native_fusion import basis_conv_auto
    for d in (1, 2, 3, 8, 10, 11, 12, 13, 64):
        for limbs in (1, 8, 23, 24, 37, 54, 55, 65535):
            expected = d == 11 and 24 <= limbs <= 54
            assert basis_conv_auto(70, 65536, 4, 32, d, limbs) == expected
    for target in ((80, 65536, 4, 32), (None, 65536, 4, 32), (70, 32768, 4, 32),
                   (70, 65536, 8, 32), (70, 65536, 4, 30), (70, 65536, 4, 31)):
        assert not basis_conv_auto(*target, 11, 48)


@pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
@pytest.mark.parametrize('mode', ['auto', 'on'])
def test_basis_conv_old_sdk(tmp_path, mode):
    from hefra.stage2._native_fusion import LEGACY_FUSION_POLICY
    from hefra.stage2.native import _static_fusions
    meta = json.loads(SIDECAR.read_bytes())
    meta['kernels'] = [k for k in meta['kernels'] if k['entry_name'] != 'hefra_basis_conv_u32']
    (tmp_path/SIDECAR.name).write_text(json.dumps(meta))
    policy = replace(LEGACY_FUSION_POLICY, basis_conv=mode)
    assert _static_fusions(policy, tmp_path, 4) == LEGACY_FUSION_POLICY
    assert _static_fusions(policy, tmp_path, 8) == policy


def _primes(bits, n, count):
    candidates = range((1 << bits) - 2*n + 1, 2, -2*n)
    result = tuple(islice(filter(_is_prime, candidates), count))
    assert len(result) == count
    return result


@pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
def test_basis_conv_lift_shapes():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_stream import _basis_conv_shape
    qs = _primes(32, 65536, 33)
    work, p = qs[:2]+qs[11:22], qs[22:]
    ctx = dict(working_prime_universe=qs[:22], ordered_P=p)
    with create_context():
        m = ir.Module.parse(f'''!base = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(work[:2])}>, domain=coeff>
            !src = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(work)}>, domain=coeff>
            !dst = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(work+p)}>, domain=coeff>
            module {{ func.func @lift(%x: !base) -> !dst {{
              %r = rns.mod_raise %x : (!base) -> !src
              %u = rns.mod_up %r {{digit_idx=1:i32, hefra.digit_width=11:i64}} : (!src) -> !dst
              return %u : !dst }} }}''')
        assert m.operation.verify()
        lift, up, _ = (v.operation for v in m.body.operations[0].regions[0].blocks[0].operations)
        assert _basis_conv_shape(lift, ctx) == (2, 13)
        assert _basis_conv_shape(up, ctx) == (11, 24)  # not the last two rows of the active basis
        up.attributes['digit_idx'] = ir.Attribute.parse('0:i32')
        assert _basis_conv_shape(up, ctx) == (2, 24)


def _vectors(qs, n, d):
    # Scrambled, non-contiguous gather. Include both tiny primes and the
    # largest legal prime in each triangular solve and in the output basis.
    selection = (0, 2, *range(d, 2, -1))
    moduli = tuple(qs[i] for i in selection)
    p, rng = prod(moduli), Random(123+d)
    xs = [0, p-1, 1, p//2-1, p//2, p//2+1, p//2+2]
    xs.extend(rng.randrange(p) for _ in range(n-len(xs)))
    rows = [[x % q for x in xs] for q in qs[:d+1]]
    rows[1] = [0]*n  # must not influence the conversion
    expected = [(x if x <= p//2 else x-p) % q for q in qs for x in xs]
    return rows, selection, moduli, expected


@pytest.mark.parametrize('width,bits', [(4, 30), (4, 31), (4, 32), (8, 60)])
def test_register_garner_integer_replay(width, bits):
    # Replay the device word operations (including the full-width REDC carry)
    # against the signed, arbitrary-precision joint representative, not a
    # per-limb centering or floating point quotient.
    n = 16
    qs = list(_primes(bits, n, 54))
    qs[1:4] = [193, 97, 257]
    R = 1 << (8*width)
    negative_inv = {q: -pow(q, -1, R) % R for q in qs}

    def mont(x, y, q, *, lazy=False):
        assert 0 <= x < R and 0 <= y < q
        ab = x*y
        k = (ab*negative_inv[q]) % R
        total = ab + k*q
        assert total < 2*q*R and total % R == 0
        high = (total // R) % R
        if lazy:
            assert total < R*R
            return high
        return (high-q) % R if total >= R*R or high >= q else high

    mu = {q: mont(1, R*R % q, q)*negative_inv[q] % R for q in qs}
    assert all(mu[q] == R//q for q in qs)

    def reduce_word(x, q):
        r = x-(x*mu[q]//R)*q
        assert 0 <= r < 2*q
        return r-q if r >= q else r

    for d in range(2, 13):
        rows, selection, rad, expected = _vectors(qs, n, d)
        inverse = [[pow(t, -1, q)*R % q for t in rad[:i]] for i, q in enumerate(rad)]
        for j in range(n):
            digits, neg = [0]*12, False
            for i, q in enumerate(rad):
                z = rows[selection[i]][j]
                for t in range(i):
                    diff = z-digits[t]
                    y = mont(abs(diff), inverse[i][t], q)
                    z = q-y if diff < 0 and y else y
                digits[i] = z
                if z != q//2:
                    neg = z > q//2
            for limb, q in enumerate(qs):
                x = q-1 if neg else 0
                for t in reversed(range(d)):
                    a = mont(x, rad[t]*R % q, q, lazy=bits in (30, 60))
                    s = (a+digits[t]) % R
                    x = (s-q) % R if bits == 32 and s < a else s
                assert reduce_word(x, q) == expected[limb*n+j]


@pytest.mark.parametrize('width', [4, 8])
@pytest.mark.parametrize('n', [8, 1024])
def test_basis_conv_scratch_and_fallback(width, n):
    from hefra.stage2._native_cuda_kernels import _Planner
    qs = _primes(32 if width == 4 else 60, n, 67)
    ctx = dict(ring={'N': n}, working_prime_universe=qs, ordered_P=[])
    for d in (1, 2, 12, 13, 64):
        b, row = 3, n*width
        src, dst = (0, width//4, 0, (d+b)*row), (0, width//4, (d+b)*row, b*row)
        site = SimpleNamespace(dst_basis=qs[:b], removed_basis=qs[b:b+d])
        before, after = _Planner(ctx, width), _Planner(ctx, width)
        before.ntt_crt(site, [src], dst)
        after.ntt_crt(site, [src], dst, basis_conv=True)
        assert before.init == after.init and after.scratch.end == 0
        assert after.scratch.peak <= before.scratch.peak
        if d == 1 or d > 12:
            assert before.group == after.group
            continue
        assert len(after.group)+1 == len(before.group)
        conv, = (x for x in after.group if 'basis_conv' in x.name)
        u, indices, ms, ps, m, pairs, c = conv.bindings
        assert (u[0], c[0], u[3], c[3]) == (1, 1, d*row, b*row)
        assert c[2]+c[3] <= u[2] and after.scratch.peak == max(b*2, max(b, d)+d)*row
        assert conv.constants == (n, d, b) and conv.grid == ((n+255)//256, 1, 1)
        assert [s[3] for s in (indices, ms, ps, m, pairs)] == [4*d, 4*d*width, 2*d*d*width, 4*b*width, 2*b*d*width]


@pytest.mark.parametrize('width', [4, 8])
def test_warp_exchange_and_shared_banks(width):
    # Include the eight-column layout without compiling a large-ring model.
    # Symbolically track word ownership, independently of the butterfly math.
    cycle = 128//width
    for depth, cols in [(k, 0) for k in range(1, 10)] + [(10, 3), (10, 4), (10, 5)]:
        size, top = 1 << depth, min(5, depth-1)
        fold = (1 << cols) if 1 << cols < cycle else 0

        def pair(b, s):
            i = b+((b >> s) << s)
            return i, i+(1 << s)

        for s in {cols, *range(top, depth)}:
            for first in range(0, size//2, cycle):
                lanes = range(first, min(first+cycle, size//2))
                for side in zip(*(pair(b, s) for b in lanes)):
                    assert len({(i ^ (fold if i & cycle else 0)) % cycle for i in side}) == len(lanes)
        for first, last in [(cols, top), (top, cols)]:
            for s in range(first, last, 1 if first < last else -1):
                nxt = s+1 if first < last else s-1
                step = 1 << min(s, nxt)
                for b in range(size//2):
                    u, v = pair(b, s)
                    other = pair(b ^ step, s)
                    assert ((other[1], v) if b & step else (u, other[0])) == pair(b, nxt)


@pytest.mark.parametrize('bits', [30, 31, 60])
def test_shoup_from_montgomery_roots(bits):
    R = 1 << (64 if bits == 60 else 32)
    for q in (97, *_primes(bits, 8, 3)):
        for w in (1, q//2, q-1, *rns._twiddles(q, 8, False), *rns._twiddles(q, 8, True)):
            factor = (w*R % q) * -pow(q, -1, R) % R
            assert factor == w*R//q and factor*q//R+1 == w
            for x in (0, 1, q-1, q, 2*q-1, R-1):
                y = (x*w-(x*factor//R)*q) % R
                assert y < 2*q and y % q == x*w % q


def _build(tmp_path, sm, bits):
    if sm == 70:
        _require_sm70()
    source = SIDECAR.with_name('rns_dispatch_kernels.cu')
    nvcc, assembler = os.getenv('HEFRA_NVCC', 'nvcc'), os.getenv('HEFRA_PTXAS')
    cubin, ptx = tmp_path/'static.cubin', tmp_path/'static.ptx'
    flags = [f'-DHEFRA_U32_BITS={bits}']
    if sm == 70 and bits == 32:
        flags.append('-DHEFRA_NTT_64K=1')
    flags.append(source)
    if assembler:
        subprocess.run([nvcc, '--ptx', '-O3', f'-arch=compute_{sm}', *flags, '-o', ptx], check=True)
        cmd = [assembler, '-v', ptx]
    else:
        cmd = [nvcc, '--cubin', '-Xptxas=-v', *flags]
    report = subprocess.run([*cmd, '-O3', f'-arch=sm_{sm}', '-o', cubin], capture_output=True, text=True, check=True)
    return cubin, report.stdout + report.stderr


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
@pytest.mark.parametrize('bits', [30, 31, 32])
def test_static_image_audit(tmp_path, sm, bits):
    from hefra._native.cuda_image import audit_cuda_cubin, validate_cuda_sidecar
    cubin, report = _build(tmp_path, sm, bits)
    assert not audit_cuda_cubin(cubin, sm, SIDECAR, expected_source='rns_dispatch_kernels.cu')
    meta = validate_cuda_sidecar(SIDECAR, expected_source='rns_dispatch_kernels.cu')
    entries = {k['entry_name']: k for k in meta['kernels']}
    usage = subprocess.check_output(['cuobjdump', '--dump-resource-usage', cubin], text=True)
    resources = {name: tuple(map(int, stats)) for name, *stats in re.findall(
        r'Function (hefra_\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)', usage)}
    assert len(entries) == 89 and entries.keys() == resources.keys()
    for name, (regs, stack, local) in resources.items():
        assert 0 < regs <= 64 and not stack and not local, (name, regs, stack, local)
        assert re.search(rf'Function properties for {name}\s+0 bytes stack frame, 0 bytes spill stores, '
                         '0 bytes spill loads', report), name
        if re.match(r'hefra_(basis_conv|i?ntt_(rows|cols))_', name):
            print(sm, bits, name, regs)
    for w, fmt in ((4, U32), (8, U64)):
        k = entries[f'hefra_basis_conv_u{8*w}']
        assert (k['constant_count'], k['binding_count']) == (3, 7)
        assert k['binding_format'] == [fmt] + ['raw_bytes']*5 + [fmt]
        assert k['binding_access'] == ['RO']*6 + ['RW']
        assert k['binding_min_align'] == [w, 4, w, w, w, w, w]
        assert k['fixed_block_dim'] == [256, 1, 1] and not k['in_place_pairs'] and not k['max_dynamic_shared_bytes']


@OFFLINE
@pytest.mark.parametrize('fmt', [U32, U64])
def test_single_queue_basis_conv(tmp_path, fmt, monkeypatch):
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    artifact = _stage1(tmp_path, 'x4', fmt, _catalog(fmt))
    auto = _compile(tmp_path, artifact, fmt, 80, {'basis_conv': 'auto'}, queues=False)
    assert auto == _compile(tmp_path, artifact, fmt, 80, None, queues=False)
    assert not any('basis_conv' in name for name, *_ in auto[0])
    sites, _, _ = _compile(tmp_path, artifact, fmt, 80, {'basis_conv': 'on'}, queues=False)
    assert any(name == f'hefra_basis_conv_{fmt.split("_")[1]}' for name, *_ in sites)
    assert not any('mod_up' in name and 1 < cs[1] <= 12 for name, _, cs in sites)


@OFFLINE
@pytest.mark.parametrize('queues', [False, True])
def test_auto_basis_conv_real_sites(tmp_path, monkeypatch, queues):
    """Both Stream builders, both queue paths, real image and verified HDS bindings."""
    _require_sm70()
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from hefra.stage2 import _cpp_physical

    @fhe_func(logN=16, input_bounds={'x': .5})
    def powers(x: fhe.Ciphertext):
        for _ in range(12):
            x = x**2
        return x

    # Only P needs 32 bits. A working-only image test would miss this case.
    n, row = 65536, 65536*4
    q, p = _primes(30, n, 26), _primes(32, n, 11)
    ctx = CryptoContext(n, q, p, tuple(q[:i] for i in range(2, 27, 2)),
                        (q[:11], q[11:22], q[22:]), 'dual', 'test-only-ternary')
    artifact = tmp_path/'powers.s1'
    compile_stage1(powers, artifact, context=ctx, profile=Profile(bottom_scale=2.**59))
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    old, init, before = _compile(tmp_path, artifact, U32, 70, None, queues=queues)
    policy = {'basis_conv': 'auto'}
    sites, now, peak = _compile(tmp_path, artifact, U32, 70, policy, queues=queues)
    image = (tmp_path/'cuda').read_bytes()
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    assert _cpp_physical.backend() == 'native'
    assert _compile(tmp_path, artifact, U32, 70, policy, queues=queues) == (sites, now, peak)
    assert (tmp_path/'cuda').read_bytes() == image and init == now and peak <= before
    selected = Counter()
    for name, ports, cs in sites:
        if name == 'hefra_mod_up_u32':
            assert cs[1] != 11 or ports[-1][3]//row < 24
        if name != 'hefra_basis_conv_u32':
            continue
        a, *_, out = ports
        assert cs == (n, 11, out[3]//row) and 24 <= cs[2] <= 54
        selected[a[0], cs[2]] += 1
        if a[0] == 1:
            assert out[0] == 1 and out[2]+out[3] <= a[2] and a[3] == 11*row
    assert len(old)-len(sites) == selected.total() == 14
    assert selected[1, 24] == selected[1, 26] == selected[0, 37] == 2
    assert selected[0, 25] == 1  # second digit is only three active rows


@OFFLINE
@pytest.mark.parametrize('fmt', [U32, U64])
def test_signed512_d3_basis_conv(tmp_path, monkeypatch, fmt):
    monkeypatch.syspath_prepend(str(ROOT))
    from hefra.stage2 import _cpp_physical, _native_params
    artifact = build_signed(tmp_path, layers=3)
    assert artifact.context.N == 512
    monkeypatch.setattr(_native_params, 'SLAB_MAX_BYTES', 512 << 10)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    suffix, row = ('u32', 2048) if fmt == U32 else ('u64', 4096)
    old, init, before = _compile(tmp_path, artifact, fmt, 80, None, allow_research=True)
    sites, now, peak = _compile(tmp_path, artifact, fmt, 80, {'basis_conv': 'on'}, allow_research=True)
    image = (tmp_path/'cuda').read_bytes()
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    assert _cpp_physical.backend() == 'native'
    assert _compile(tmp_path, artifact, fmt, 80, {'basis_conv': 'on'}, allow_research=True) == (sites, now, peak)
    assert (tmp_path/'cuda').read_bytes() == image
    assert now == init and peak <= before
    # Replay the substitution in issue order, including exact persistent
    # table selection, original source gather and NTT-CRT scratch lifetimes.
    counts = Counter()
    j = 0
    for i, (name, bs, cs) in enumerate(old):
        if name == 'hefra_mod_up_'+suffix and 1 < cs[1] <= 12:
            continue
        new, ports, args = sites[j]
        j += 1
        if name == 'hefra_garner_'+suffix and 1 < cs[1] <= 12 and old[i+1][0] == 'hefra_mod_up_'+suffix:
            _, (work, m, pairs, out), dims = old[i+1]
            assert bs[-1] == work and dims == cs and new == 'hefra_basis_conv_'+suffix
            assert args == (*cs, out[3]//row) and ports[1:] == [*bs[1:4], m, pairs, out]
            assert all(s[0] == PERSISTENT for s in ports[1:-1])
            if bs[0][0] == 1:
                assert sites[j-2][0] == 'hefra_intt_rows_'+suffix and sites[j-2][1][-1] == ports[0]
                assert out[2]+out[3] <= ports[0][2] and ports[0][3] == cs[1]*row
            else:
                assert ports[0] == bs[0]
            counts[bs[0][0], cs[1]] += 1
        else:
            assert (name, cs) == (new, args)
    assert j == len(sites) == len(old)-counts.total()
    assert counts[1, 11] == 132 and counts[1, 2] == 2 and counts[0, 11] > 0
    assert len(old) == 2631 and counts.total() == 342
    print('SIGNED512 D3', suffix, len(old), '->', len(sites), counts, 'workspace', before, '->', peak,
          sha256(image).hexdigest())


class _Device:
    """Execute the exact Launch recipes without requiring a deployment UUID."""
    def __init__(self, cubin):
        self.lib = ct.CDLL('libcuda.so.1')
        self.ctx, self.module = ct.c_void_p(), ct.c_void_p()
        self.call('cuInit', 0)
        self.call('cuCtxCreate_v2', ct.byref(self.ctx), 0, 0)
        self.call('cuModuleLoad', ct.byref(self.module), os.fsencode(cubin))

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        assert rc == 0, (name, rc)

    def run(self, plan, data, offset, size):
        addresses = {}
        try:
            for r, cap in [(0, max(len(data), offset+size)), (1, plan.scratch.peak), (PERSISTENT, plan.persist.peak)]:
                if cap:
                    addresses[r] = ct.c_uint64()
                    self.call('cuMemAlloc_v2', ct.byref(addresses[r]), ct.c_size_t(cap))
            self.call('cuMemcpyHtoD_v2', addresses[0], data, ct.c_size_t(len(data)))
            for launch in (*plan.init, *plan.group):
                fn = ct.c_void_p()
                self.call('cuModuleGetFunction', ct.byref(fn), self.module, launch.name.encode())
                values = [addresses[r].value+off for r, _, off, _ in launch.bindings] + list(launch.constants)
                args = (ct.c_uint64*len(values))(*values)
                ptrs = (ct.c_void_p*len(values))(*(ct.addressof(args)+8*i for i in range(len(args))))
                self.call('cuLaunchKernel', fn, *launch.grid, *launch.block, launch.shared, None, ptrs, None)
            output = ct.create_string_buffer(size)
            self.call('cuMemcpyDtoH_v2', output, ct.c_uint64(addresses[0].value+offset), ct.c_size_t(size))
            return output.raw
        finally:
            for address in addresses.values():
                self.call('cuMemFree_v2', address)

    def close(self):
        self.call('cuModuleUnload', self.module)
        self.call('cuCtxDestroy_v2', self.ctx)


@GPU
def test_device_basis_conv_suffix(tmp_path):
    """Real two-pass inverse/forward scratch, including both fast-path boundaries."""
    from hefra._native.cuda_image import audit_cuda_cubin
    from hefra.stage2._native_cuda_kernels import _Planner
    sm = int(os.environ.get('HEFRA_CUDA_ARCH', 80))
    cubin, _ = _build(tmp_path, sm, 32)
    assert not audit_cuda_cubin(cubin, sm, SIDECAR, expected_source='rns_dispatch_kernels.cu')
    device = _Device(cubin)
    try:
        n, d = 65536, 11
        qs = _primes(32, n, 54+d)
        ctx = dict(ring={'N': n}, working_prime_universe=qs[:-d], ordered_P=qs[-d:])
        p = prod(qs[-d:])
        for b, add in [(23, False), (24, True), (54, False)]:
            # Constant polynomials have a flat NTT. Centering p//2+1 is
            # negative, so the quotient is 5, not 4, in every retained row.
            site = SimpleNamespace(dst_basis=qs[:b], removed_basis=qs[-d:])
            data = b''.join(struct.pack('<I', (4*p+p//2+1) % q)*n for q in qs[:b]+qs[-d:])
            reads = [(0, 1, 0, len(data))]
            if add:
                reads.append((0, 1, len(data), b*n*4))
                data += struct.pack('<I', 7)*(b*n)
            want = struct.pack('<I', 12 if add else 5)*(b*n)
            dst = (0, 1, len(data), len(want))
            for fused in (False, True):
                plan = _Planner(ctx, 4)
                plan.ntt_crt(site, reads, dst, basis_conv=fused)
                assert device.run(plan, data, dst[2], dst[3]) == want, (b, fused)
    finally:
        device.close()


@GPU
@pytest.mark.parametrize('width,bits,q', [(4, 30, 1073479681), (4, 31, 2147352577), (4, 32, 4293918721),
                                         (8, 60, 1152921504606584833)])
def test_device_words(tmp_path, width, bits, q):
    from hefra.stage2._native_cuda_kernels import _Planner
    cubin, _ = _build(tmp_path, int(os.environ.get('HEFRA_CUDA_ARCH', 80)), min(32, bits))
    device = _Device(cubin)
    fmt, code = width//4, 'I' if width == 4 else 'Q'

    def pack(xs):
        return struct.pack(f'<{len(xs)}{code}', *xs)

    try:
        rng = Random(789)
        for log_n in range(1, 17):
            n = 1 << log_n
            qs = (q, 786433)
            rows = tuple(tuple([0, p-1]+[rng.randrange(p) for _ in range(n-2)]) for p in qs)
            ctx = dict(ring={'N': n}, working_prime_universe=qs, ordered_P=[])
            for inverse in (False, True):
                poly = rns.Poly(qs, rows, 'ntt' if inverse else 'coeff')
                expected = (rns.intt if inverse else rns.ntt)(poly)
                data = b''.join(map(pack, rows))
                for off in (0, width):  # vector and word-only alignment
                    p = _Planner(ctx, width)
                    src = (0, fmt, off, len(data))
                    dst = (0, fmt, off+len(data), len(data))
                    p.ntt(src, dst, qs, inverse)
                    if off:
                        # Exercise the declared exact in-place alias on both phases.
                        p.group = [replace(s, bindings=(src, *s.bindings[1:3], src)) for s in p.group]
                        dst = src
                    got = device.run(p, bytes(off)+data, dst[2], dst[3])
                    assert got == b''.join(map(pack, expected.limbs)), (n, inverse, off)
        n = 512
        qs = list(_primes(bits, n, 54))
        qs[1:4] = [12289, 13313, 15361]
        ctx = dict(ring={'N': n}, working_prime_universe=qs, ordered_P=[])
        for d in range(2, 14):
            rows, selection, rad, expected = _vectors(qs, n, d)
            data, want = b''.join(map(pack, rows)), pack(expected)
            for fused in (False, True):
                p = _Planner(ctx, width)
                src, dst = (0, fmt, 0, len(data)), (0, fmt, len(data), len(want))
                p.crt_rows('rns.mod_up', src, selection, rad, qs, dst, basis_conv=fused)
                assert device.run(p, data, dst[2], dst[3]) == want, (d, fused)

        # The suffix INTT borrows C as its tile before U and C must coexist.
        for n, b, d in [(8, 3, 12), (1024, 3, 12), (1024, 11, 2)]:
            qs = _primes(bits, n, b+d)
            p = _Planner(dict(ring={'N': n}, working_prime_universe=qs, ordered_P=[]), width)
            poly = rns.Poly(qs, tuple(tuple(rng.randrange(m) for _ in range(n)) for m in qs), 'ntt')
            expected = rns.ntt(rns.rescale_basis(rns.intt(poly), qs, qs[:b]))
            data, want = b''.join(map(pack, poly.limbs)), b''.join(map(pack, expected.limbs))
            site = SimpleNamespace(dst_basis=qs[:b], removed_basis=qs[b:])
            p.ntt_crt(site, [(0, fmt, 0, len(data))], (0, fmt, len(data), len(want)), basis_conv=True)
            assert device.run(p, data, len(data), len(want)) == want
    finally:
        device.close()


@GPU
def test_device_shared_certificate(tmp_path):
    """Force ambiguous FFT endpoints so all active lanes need the exact enclosure."""
    from hefra.stage1._native_encoding import _encode_binary64
    from hefra.stage2._native_cuda_kernels import _Planner
    cubin, _ = _build(tmp_path, int(os.environ.get('HEFRA_CUDA_ARCH', 80)), 32)
    device = _Device(cubin)
    try:
        # Maximal top bound and a zero approximate FFT: opposite overflow
        # edges force the slow path even away from ties. Reference uses the
        # actual padded real slots, including the Pell and cancellation cases.
        for values in ([0.5], [4217293152016490., -4217293152016490.],
                       [2.**62, 2., -2.**62, 2.**-400], [2.**62, 2., -2.**62, -2.**-400],
                       [(-1.)**i * (i+.5) for i in range(32)]):
            n = 2*len(values)
            expected = _encode_binary64(values, 1., n)
            data = bytes(64*n) + struct.pack(f'<{n//2}dI', *values, 2046)
            p = _Planner(dict(ring={'N': n}, working_prime_universe=[786433], ordered_P=[]), 4)
            reads = [(0, 0, 0, 32*n), (0, 0, 32*n, 32*n), (0, 4, 64*n, 4*n), (0, 0, 68*n, 4)]
            offset = len(data)+4
            p.static('online_encode', reads, [(0, 3, offset, 8*n)], (n, 0x3ff0000000000000), raw=True,
                     aligns=(16, 16, 8, 4, 8))
            assert device.run(p, data, offset, 8*n) == struct.pack(f'<{n}q', *expected)
    finally:
        device.close()
