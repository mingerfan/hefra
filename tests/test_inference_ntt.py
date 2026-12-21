"""Direct CUDA NTT check and pair microbenchmark; no plan, model, or runtime needed.

After offline static-image audit (test_stage2_cuda_microarch.test_static_image_audit),
select one GPU by full UUID. Use matching HEFRA_U32_BITS for both cubins.
Compile the 32-bit 64K candidate with -DHEFRA_NTT_64K=1; omit that define for
production-style smaller-size probes. The baseline is always unmodified:

    python tests/test_inference_ntt.py base.cubin next.cubin --check 32
    python tests/test_inference_ntt.py base.cubin next.cubin --d3 --rounds 10 --repeat 32
    python tests/test_inference_ntt.py base.cubin next.cubin --probe 32768 39 --repeat 48

Both timing modes require 32-bit images. --probe checks a single two-pass
(N, limbs) shape in both directions, e.g. to monitor generic-path overhead.
They take 3 warm-up pairs/image/shape, then alternating AB, BA rounds.
Each sample is CUDA event time per pair in a repeated-buffer batch, including
launch gaps. JSONL contains every shape and sample; stderr reports count-weighted
sums of shape medians. --phases additionally times isolated rows and columns;
these have different cache states and must not be summed as pair timings.
Synthetic residues and primes, not a model invocation or end-to-end estimate.
"""
import argparse
import ctypes as ct
from itertools import islice
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from uuid import UUID

from oracle import rns_math as oracle
from oracle.crypto_context import _is_prime


# ResNet-20 D3, 0652bea, Q43/P11, basis_conv=off, one CUPTI-aligned trace.
# detail.ntt_rows: ntt_cols / intt_rows are FIRST passes; each count is one
# complete two-pass transform. Keys are grid.y (limbs), not prime values.
_D3 = {
    False: {2: 72, 4: 414, 5: 540, 6: 517, 7: 603, 8: 8421, 10: 77, 11: 77, 12: 79, 13: 38, 14: 40,
            15: 180, 16: 252, 17: 252, 18: 62, 19: 411, 21: 19, 23: 76, 24: 40, 25: 322, 27: 72, 28: 72,
            30: 72, 31: 144, 33: 288, 34: 504, 36: 1035, 38: 54, 39: 162, 41: 126, 42: 126, 43: 108,
            44: 162, 45: 360, 47: 648, 50: 144, 52: 576, 53: 576, 54: 360},
    True: {1: 597, 2: 90, 4: 198, 5: 252, 6: 270, 7: 57, 8: 416, 10: 57, 11: 4184, 12: 57, 14: 57,
           25: 15, 27: 54, 28: 18, 30: 54, 31: 18, 33: 162, 34: 90, 36: 486, 39: 630, 41: 54, 42: 18,
           43: 36, 52: 126, 53: 126, 54: 54},
}


def test_ntt_64k_layout():
    # At each layer compare the physical register pairs with the logical
    # butterflies, including both directions of the shuffle permutation.
    def lower(b, s):
        return b + ((b >> s) << s)

    for columns in (False, True):
        size = 1024 if columns else 512
        for high in (False, True):
            def pairs(s):
                result = []
                for t in range(256):
                    if high:
                        b = (t & 7) | ((t & 24) << 3) | ((t >> 5) << 3)
                    else:
                        b = lower(t, 4) if columns else t
                    lanes = (b, b+(256 if high else 16)) if columns else (b,)
                    words = []
                    for lane in lanes:
                        i = lower(lane, s)
                        assert lane >> s == i >> (s+1)  # same twiddle within the tile
                        words.extend((i, i+(1 << s)))
                    result.append(words)
                assert sorted(w for row in result for w in row) == list(range(size))
                return result

            stages = range(6, 9) if high else range(3 if columns else 0, 6)
            for s in stages[:-1]:
                left, right = pairs(s), pairs(s+1)
                for src, dst in ((left, right), (right, left)):
                    for t, row in enumerate(src):
                        if columns and s == 4:
                            assert [row[0], row[2], row[1], row[3]] == dst[t]
                        else:
                            step = 1 << (s-3 if high else s)
                            peer = src[t ^ step]
                            assert [peer[j ^ 1] if bool(t & step) != bool(j & 1) else x
                                    for j, x in enumerate(row)] == dst[t]
            shared = pairs(6 if high else 5)
            for start in range(0, 256, 32):
                for words in zip(*shared[start:start+32]):
                    assert len({(i ^ ((i >> 4) & 24) ^ (columns * ((i >> 2) & 16))) % 32 for i in words}) == 32


class _Device:
    def __init__(self, images):
        from hefra._native.cuda_image import audit_cuda_cubin
        self.lib = ct.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        count, uuid = ct.c_int(), ct.create_string_buffer(16)
        self.call('cuDeviceGetCount', ct.byref(count))
        if count.value != 1:
            raise RuntimeError('select exactly one GPU by full UUID')
        self.call('cuDeviceGetUuid', uuid, 0)
        if os.getenv('CUDA_VISIBLE_DEVICES') != 'GPU-' + str(UUID(bytes=uuid.raw)):
            raise RuntimeError('wrong device or incomplete UUID')
        major, minor = ct.c_int(), ct.c_int()
        self.call('cuDeviceComputeCapability', ct.byref(major), ct.byref(minor), 0)
        sidecar = Path(__file__).resolve().parents[1]/'runtime/cuda/rns_dispatch_kernels.meta.json'
        for image in images:
            errors = audit_cuda_cubin(image, 10*major.value+minor.value, sidecar,
                                      expected_source='rns_dispatch_kernels.cu')
            if errors:
                raise ValueError(errors)
        self.context = ct.c_void_p()
        self.call('cuCtxCreate_v2', ct.byref(self.context), 0, 0)
        self.modules = [ct.c_void_p() for _ in images]
        for image, module in zip(images, self.modules):
            self.call('cuModuleLoad', ct.byref(module), os.fsencode(image))
        self.events = [ct.c_void_p(), ct.c_void_p()]
        for event in self.events:
            self.call('cuEventCreate', ct.byref(event), 0)
        # All test buffers include space for a non-vector-aligned subspan.
        self.buffers = []
        for _ in range(6):
            ptr = ct.c_uint64()
            self.call('cuMemAlloc_v2', ct.byref(ptr), ct.c_size_t(54*65536*8+32))
            self.buffers.append(ptr.value)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(name, rc)

    def close(self):
        self.call('cuCtxDestroy_v2', self.context)

    def launch(self, module, name, width, x, y, shared, *args):
        func = ct.c_void_p()
        entry = f'hefra_{name}_u{8*width}'.encode()
        self.call('cuModuleGetFunction', ct.byref(func), module, entry)
        slots = (ct.c_uint64*len(args))(*args)
        params = (ct.c_void_p*len(args))(*(ct.addressof(slots)+8*i for i in range(len(args))))
        launch = self.lib.cuLaunchKernel
        config = func, x, y, 1, 256, 1, 1, shared, None, params, None

        def run(keepalive=slots):
            rc = launch(*config)
            if rc:
                raise RuntimeError(entry, rc)
        return run

    def setup(self, n, qs, width, offset=0):
        self.a, self.tmp, self.out, self.m, self.f, self.i = [p+offset for p in self.buffers]
        self.n, self.width = n, width
        for j, q in enumerate(qs):
            mod = self.m+4*j*width
            tw = n*j*width
            psi = oracle.primitive_2nth_root(q, n)
            self.launch(self.modules[0], 'init_mod', width, 1, 1, 0, mod, n, q)()
            self.launch(self.modules[0], 'init_twiddles', width, (n+255)//256, 1, 0,
                        mod, self.f+tw, self.i+tw, n, psi)()

    def pair(self, module, limbs, inverse, inplace=False):
        k, w = self.n.bit_length()-1, self.width
        a = min(9, k)
        b, c = k-a, min(5, 10-(k-a))
        phases = [('rows', 1 << b, w << a)]
        if b:
            phases.append(('cols', 1 << (a-c), w << (b+c)))
        if not inverse:
            phases.reverse()
        src, runs = self.a, []
        for j, (axis, grid, shared) in enumerate(phases):
            dst = src if inplace else self.out if j == len(phases)-1 else self.tmp
            name = ('intt_' if inverse else 'ntt_')+axis
            runs.append(self.launch(module, name, w, grid, limbs, shared,
                                    src, self.i if inverse else self.f, self.m, dst, self.n))
            src = dst
        return runs

    def put(self, data):
        self.call('cuMemcpyHtoD_v2', ct.c_uint64(self.a), data, ct.c_size_t(len(data)))

    def poison(self, size):
        # No valid prime has 0xff..ff as a canonical residue. A missing
        # store must not inherit correct output from the preceding image.
        for ptr in (self.tmp, self.out):
            self.call('cuMemsetD8_v2', ct.c_uint64(ptr), 255, ct.c_size_t(size))

    def get(self, ptr, size):
        data = ct.create_string_buffer(size)
        self.call('cuMemcpyDtoH_v2', data, ct.c_uint64(ptr), ct.c_size_t(size))
        return data.raw

    def timed(self, runs, repeat):
        start, end = self.events
        self.call('cuEventRecord', start, None)
        for _ in range(repeat):
            for launch in runs:
                launch()
        self.call('cuEventRecord', end, None)
        self.call('cuEventSynchronize', end)
        ms = ct.c_float()
        self.call('cuEventElapsedTime', ct.byref(ms), start, end)
        return ms.value*1000/repeat


def _primes(bits, n, count):
    return tuple(islice(filter(_is_prime, range((1 << bits)-2*n+1, 2, -2*n)), count))


def _words(rows, width):
    typ = ct.c_uint32 if width == 4 else ct.c_uint64
    return b''.join(bytes((typ*len(row))(*row)) for row in rows)


def _check(device, bits):
    rng = Random(773)
    for width, bound in [(4, bits), (8, 60)]:
        qs = (*_primes(bound, 65536, 1), 786433)
        for k in range(1, 17):
            n = 1 << k
            rows = [[0, p-1]+[rng.randrange(p) for _ in range(n-2)] for p in qs]
            data = _words(rows, width)
            for inverse in (False, True):
                poly = oracle.Poly(qs, rows, 'ntt' if inverse else 'coeff')
                expected = _words((oracle.intt if inverse else oracle.ntt)(poly).limbs, width)
                for off in range(0, 16, width):
                    device.setup(n, qs, width, off)
                    # Vary alignment independently of the row vector endpoint.
                    device.tmp += width
                    for inplace in (False, True):
                        for j, module in enumerate(device.modules):
                            device.put(data)
                            if not inplace:
                                device.poison(len(data))
                            runs = device.pair(module, len(qs), inverse, inplace)
                            runs[0]()
                            if len(runs) == 2:
                                tmp = device.get(device.a if inplace else device.tmp, len(data))
                                if not j:
                                    reference = tmp
                                elif tmp != reference:
                                    raise AssertionError(('first pass', width, n, inverse, off, inplace))
                                runs[1]()
                            actual = device.get(device.a if inplace else device.out, len(data))
                            if actual != expected:
                                raise AssertionError(('oracle', j, width, n, inverse, off, inplace))
        print('PASS', width, bound, qs, 'N=2^1..2^16, both directions, all word offsets, both aliases')


def _bench(device, rounds, repeat, phases, probe):
    if probe:
        n, limit = probe
        shapes = [(inv, limit, 1) for inv in (False, True)]
    else:
        n, limit = 65536, 54
        shapes = [(inv, limbs, count) for inv, counts in _D3.items() for limbs, count in counts.items()]
    rng = Random(773)
    qs = _primes(32, n, limit)
    device.setup(n, qs, 4)
    device.put(_words(([rng.randrange(q) for _ in range(n)] for q in qs), 4))
    pairs = {(i, limbs): [device.pair(m, limbs, i) for m in device.modules] for i, limbs, _ in shapes}
    for (inv, limbs), pair in pairs.items():
        for j, runs in enumerate(pair):
            if limbs == len(qs):
                device.poison(n*limbs*4)
            device.timed(runs, 3)
            if limbs == len(qs):
                data = [device.get(p, n*limbs*4) for p in (device.tmp, device.out)]
                if not j:
                    reference = data
                elif data != reference:
                    raise AssertionError(('benchmark', inv, limbs))
    total_ms = [0., 0.]
    for inv, limbs, count in sorted(shapes):
        pair = pairs[inv, limbs]
        for axis in (['pair', 'rows', 'cols'] if phases else ['pair']):
            samples = [[], []]
            for r in range(rounds):
                for j in ((1, 0) if r%2 else (0, 1)):
                    runs = pair[j] if axis == 'pair' else [pair[j][int((axis == 'rows') != inv)]]
                    samples[j].append(device.timed(runs, repeat))
            us = list(map(median, samples))
            if axis == 'pair':
                for j in (0, 1):
                    total_ms[j] += count*us[j]/1000
            print(json.dumps(dict(n=n, inverse=inv, limbs=limbs, count=count, axis=axis,
                                  us=us, samples=samples)), flush=True)
    print('weighted pair ms:', *total_ms, file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, nargs=2)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', type=int, choices=(30, 31, 32))
    modes.add_argument('--d3', action='store_true')
    modes.add_argument('--probe', nargs=2, type=int, metavar=('N', 'LIMBS'))
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=32)
    parser.add_argument('--phases', action='store_true')
    args = parser.parse_args()
    if args.probe and (args.probe[0] not in [1 << k for k in range(10, 17)] or not 1 <= args.probe[1] <= 54):
        parser.error('probe requires a two-pass N=2^10..2^16 and 1..54 limbs')
    if args.rounds <= 0 or args.rounds % 2 or args.repeat <= 0:
        parser.error('use positive repeat and positive even rounds for balanced AB/BA')
    dev = _Device(args.images)
    try:
        if args.check:
            _check(dev, args.check)
        else:
            _bench(dev, args.rounds, args.repeat, args.phases, args.probe)
    finally:
        dev.close()
