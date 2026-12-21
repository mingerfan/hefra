"""Standalone exact MAC/KS checks and optional same-context CUDA event comparison.

Run on one GPU selected by full UUID, with trusted, audited CUBINs for its SM:
    python tests/test_inference_mac_ks.py old.cubin new.cubin --rounds 16
Compile both as in runtime/cuda/rns_dispatch_kernels.cu. Pass --bits 30/31 for
specialized images. No model, external keys, MLIR bindings or CUDA Python needed.
"""
import argparse
from array import array
import ctypes as ct
from itertools import islice
from math import isqrt
import os
from random import Random
from statistics import median
from uuid import UUID


class _Device:
    """Just the CUDA driver calls needed to run the static ABI on one GPU."""

    def __init__(self, paths):
        visible = os.environ['CUDA_VISIBLE_DEVICES']
        if not visible.startswith('GPU-') or str(UUID(visible[4:])) != visible[4:]:
            raise ValueError('select exactly one device by full GPU UUID')
        self.lib = ct.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        count, uid = ct.c_int(), (ct.c_ubyte*16)()
        self.call('cuDeviceGetCount', ct.byref(count))
        self.call('cuDeviceGetUuid', ct.byref(uid), 0)
        if count.value != 1 or UUID(bytes=bytes(uid)) != UUID(visible[4:]):
            raise RuntimeError('wrong visible device')
        self.ctx = ct.c_void_p()
        self.call('cuCtxCreate_v2', ct.byref(self.ctx), 0, 0)
        self.modules = [ct.c_void_p() for _ in paths]
        self.events = [ct.c_void_p(), ct.c_void_p()]
        try:
            for handle, path in zip(self.modules, paths):
                self.call('cuModuleLoad', ct.byref(handle), os.fsencode(path))
            for handle in self.events:
                self.call('cuEventCreate', ct.byref(handle), 0)
        except BaseException:
            self.call('cuCtxDestroy_v2', self.ctx)
            raise
        self.allocations = []

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(name, rc)

    def put(self, data, offset=0):
        addr = ct.c_uint64()
        self.call('cuMemAlloc_v2', ct.byref(addr), ct.c_size_t(len(data)+offset))
        self.allocations.append(addr)
        ptr = addr.value+offset
        self.call('cuMemcpyHtoD_v2', ct.c_uint64(ptr), data, ct.c_size_t(len(data)))
        return ptr

    def get(self, addr, size):
        buf = ct.create_string_buffer(size)
        self.call('cuMemcpyDtoH_v2', buf, ct.c_uint64(addr), ct.c_size_t(size))
        return buf.raw

    def free(self):
        while self.allocations:
            self.call('cuMemFree_v2', self.allocations.pop())

    def kernels(self, name, n, limbs, params):
        values = (ct.c_uint64*len(params))(*params)
        args = (ct.c_void_p*len(params))(*(ct.addressof(values)+8*i for i in range(len(params))))
        args._keepalive = values  # CUDA takes a pointer to each argument, not its value.
        for module in self.modules:
            fn = ct.c_void_p()
            self.call('cuModuleGetFunction', ct.byref(fn), module, f'hefra_{name}'.encode())
            yield fn, (n+255)//256, limbs, 1, 256, 1, 1, 0, None, args, None

    def timed(self, kernel, repeat):
        start, stop = self.events
        ms = ct.c_float()
        self.call('cuEventRecord', start, None)
        for _ in range(repeat):
            self.call('cuLaunchKernel', *kernel)
        self.call('cuEventRecord', stop, None)
        self.call('cuEventSynchronize', stop)
        self.call('cuEventElapsedTime', ct.byref(ms), start, stop)
        return 1000*ms.value/repeat


def _mods(qs, n, code):
    r = 1 << (8*array(code).itemsize)
    return array(code, (x for q in qs for x in (q, -pow(q, -1, r) % r, r*r % q, r*pow(n, -1, q) % q))).tobytes()


def _check(gpu, code, bits, n):
    # Compare every output byte of each image to ordinary Python integer
    # arithmetic, independently of Montgomery reduction and EVK indexing.
    high = {30: 1073479681, 31: 2147352577, 32: 4293918721, 60: 1152921504606584833}
    qs = (high[bits], 786433, 998244353)
    width, limbs = array(code).itemsize, len(qs)
    total, end = n*limbs, bytes([0xa5])*128
    rng = Random(123+n)

    def vector():
        data = array(code)
        for q in qs:
            edge = [q-1] if n == 2 else [q-1, 0, 1, q//2, q-2]
            data.extend(edge)
            data.extend(rng.randrange(q) for _ in range(n-len(edge)))
        return data

    # The ABI only guarantees word alignment. Start the two outputs with
    # nonzero values and guard their tails, including partial blocks.
    inputs = [vector() for _ in range(17)]
    ptrs = [gpu.put(v.tobytes(), width) for v in inputs]
    outs = [gpu.put(v.tobytes()+end, width) for v in inputs[-2:]]
    mods = gpu.put(_mods(qs, n, code), width)

    def check(label, calls, expected):
        for image, launches in enumerate(zip(*calls, strict=True)):
            # An image that accidentally skips a store must not inherit the
            # preceding image's correct answer, even on an acc=0 launch.
            for addr, src in zip(outs, ptrs[-2:]):
                gpu.call('cuMemcpyDtoD_v2', ct.c_uint64(addr), ct.c_uint64(src), ct.c_size_t(width*total))
            for launch in launches:
                gpu.call('cuLaunchKernel', *launch)
            for component, (addr, want) in enumerate(zip(outs, expected)):
                if gpu.get(addr, width*total+len(end)) != want.tobytes()+end:
                    raise AssertionError((label, bits, n, image, component))

    suffix = f'_u{8*width}'
    for k in (4, 8):
        for acc in (0, 1):
            c = ptrs[-1] if acc else ptrs[0]
            args = [*ptrs[:2*k], c, mods, outs[0], n, acc]
            want = array(code)
            for i in range(total):
                dot = sum(inputs[t][i]*inputs[t+1][i] for t in range(0, 2*k, 2))
                want.append((acc*inputs[-1][i]+dot) % qs[i//n])
            check(f'MAC{k} acc={acc}', [gpu.kernels(f'poly_mac{k}'+suffix, n, limbs, args)], [want])

    # Place logical EVK rows at scattered coordinates; the oracle below
    # uses the original vectors, not the mapped device address formula.
    full, columns = 7, (4, 0, 6)
    positions = (5, 0, 2, 65535 if n == 2 else 7, 4, 1, 6, 3)
    row = n*width
    key = bytearray((max(positions)+1)*full*2*row)
    factors = [[inputs[8+(d+3*c) % 8] for d in range(8)] for c in (0, 1)]
    for d, pos in enumerate(positions):
        for limb, col in enumerate(columns):
            for c in (0, 1):
                start = ((pos*full+col)*2+c)*row
                key[start:start+row] = factors[c][d][limb*n:(limb+1)*n].tobytes()
    evk = gpu.put(bytes(key), width)
    ix = gpu.put(array('I', columns).tobytes(), 4)
    # Each prefix starts with acc=0. Suffixes of widths 1..4 accumulate
    # both components in place, including the unsuffixed single-digit tail.
    want = [array(code, [0])*total for _ in range(2)]
    for d in range(8):
        for c in (0, 1):
            for i in range(total):
                want[c][i] = (want[c][i]+inputs[d][i]*factors[c][d][i]) % qs[i//n]
        calls = []
        for start in range(0, d+1, 4):
            chunk = positions[start:min(start+4, d+1)]
            packed = sum(pos << (t*16) for t, pos in enumerate(chunk))
            tag = f'_d{len(chunk)}' if len(chunk) > 1 else ''
            args = [*ptrs[start:start+len(chunk)], evk, ix, mods, *outs, n, full, packed, int(start != 0)]
            calls.append(gpu.kernels('key_switch_inner'+tag+suffix, n, limbs, args))
        check(f'KS digits={d+1}', calls, want)
    gpu.free()
    print(f'PASS u{width*8} bits={bits} N={n}: MAC4/8 acc=0/1, KS prefixes 1..8, {len(gpu.modules)} image(s)')


def _bench(gpu, bits, rounds, repeat, extra):
    # Rounded mean active row counts of the D3 trace, NOT a replay. Each
    # measured launch streams far more than L2, even for the smallest case.
    n, full = 65536, 54
    candidates = range((1 << bits)-2*n+1, 2, -2*n)
    qs = list(islice((q for q in candidates if all(q % p for p in range(3, isqrt(q)+1, 2))), full))
    rng = Random(42)
    limit = min(qs)
    spans = [array('I', (rng.randrange(limit) for _ in range(n))).tobytes() for _ in range(17)]
    polys = [gpu.put(s*full) for s in spans]
    evk = gpu.put(b''.join((spans[2*t]+spans[2*t+1])*full for t in range(4)))
    out = [gpu.put(bytes(4*n*full)) for _ in range(2)]
    shapes = [('poly_mac4', 4, 14), ('poly_mac8', 8, 18), ('key_switch_inner_d2', 2, 24),
              ('key_switch_inner_d3', 3, 40), ('key_switch_inner_d4', 4, 51)]
    if extra:
        shapes += [(name, k, rows) for name, k, _ in shapes for rows in (8, 54)]
    for name, k, rows in shapes:
        # Active rows skip the unused middle of the mounted EVK.
        indices = list(range(rows//2)) + list(range(full-rows+rows//2, full))
        ix = gpu.put(array('I', indices).tobytes())
        mods = gpu.put(_mods([qs[i] for i in indices], n, 'I'))
        for acc in (0, 1):
            if name.startswith('poly'):
                args = [*polys[:2*k], polys[-1] if acc else polys[0], mods, out[0], n, acc]
                words = 2*k+1+acc
            else:
                packed = sum(i << (16*i) for i in range(k))
                args = [*polys[:k], evk, ix, mods, *out, n, full, packed, acc]
                words = 3*k+2+2*acc
            launches = list(gpu.kernels(name+'_u32', n, rows, args))
            samples = [[] for _ in launches]
            size = 4*n*rows
            dests = out[:1] if name.startswith('poly') else out

            def run(launch, count):
                if acc and len(dests) == 2:
                    for addr in dests:
                        gpu.call('cuMemsetD8_v2', ct.c_uint64(addr), 0, ct.c_size_t(size))
                return gpu.timed(launch, count)

            for i, launch in enumerate(launches):
                for addr in dests:
                    gpu.call('cuMemsetD8_v2', ct.c_uint64(addr), 0, ct.c_size_t(size))
                gpu.timed(launch, 8)
                result = [gpu.get(addr, size) for addr in dests]
                if i == 0:
                    reference = result
                elif result != reference:
                    raise AssertionError((name, rows, acc, i))
            for r in range(rounds):
                order = range(len(launches))
                for i in (reversed(order) if r % 2 else order):
                    samples[i].append(run(launches[i], repeat))
            times = [median(series) for series in samples]
            ratio = [median(100*(1-b/a) for a, b in zip(samples[0], s)) for s in samples[1:]]
            wins = [sum(b < a for a, b in zip(samples[0], s)) for s in samples[1:]]
            gbps = [size*words/t/1000 for t in times]
            print(f'{name} L={rows} acc={acc}', 'us', [round(t, 2) for t in times],
                  'logical GB/s', [round(x) for x in gbps], 'paired Δ%', [round(x, 2) for x in ratio],
                  'wins', wins, '/', rounds)
    gpu.free()


def _run(images, bits, rounds=0, repeat=30, extra=False):
    gpu = _Device(images)
    try:
        for code, bound in [('I', bits), ('Q', 60)]:
            for n in (2, 128, 65536):
                _check(gpu, code, bound, n)
        if rounds:
            _bench(gpu, bits, rounds, repeat, extra)
    finally:
        gpu.call('cuCtxDestroy_v2', gpu.ctx)


def test_mac_ks_device(tmp_path):
    import pytest
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if os.environ.get('HEFRA_TEST_CUDA_STAGE2') != '1' or not visible.startswith('GPU-') or ',' in visible:
        pytest.skip('opt in to CUDA Stage 2 tests and select one GPU by full UUID')
    from hefra._native.cuda_image import audit_cuda_cubin
    from test_stage2_cuda_microarch import SIDECAR, _build
    sm = int(os.environ.get('HEFRA_CUDA_ARCH', 80))
    image, _ = _build(tmp_path, sm, 32)
    assert not audit_cuda_cubin(image, sm, SIDECAR, expected_source='rns_dispatch_kernels.cu')
    _run([image], 32)


def _main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images', nargs='+')
    p.add_argument('--bits', type=int, choices=(30, 31, 32), default=32)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--repeat', type=int, default=30)
    p.add_argument('--extra', action='store_true')
    args = p.parse_args()
    if args.rounds < 0 or args.repeat < 1:
        p.error('rounds must be nonnegative and repeat must be positive')
    _run(args.images, args.bits, args.rounds, args.repeat, args.extra)


if __name__ == '__main__':
    _main()
