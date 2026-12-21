"""Opt-in SM70 conversion-only holdout probe. See the Stage 2 spec for the build and GPU checks.

Run against trusted HEFRA_U32_BITS=32 images from a clean baseline and the candidate.
Nothing is launched until the full sidecar audit and single-device checks pass.
"""
import ctypes as ct
from hashlib import sha256
from itertools import islice, permutations
import json
from math import prod
import os
from pathlib import Path
from random import Random
import re
from statistics import median
import struct
import sys
from uuid import UUID

from hefra._native.cuda_image import audit_cuda_cubin
from hefra.stage2._native_cuda_kernels import _Planner, _PERSISTENT
from oracle.crypto_context import _is_prime


N = 65536
# These eleven D=11 buckets were absent from the discovery trace. Include
# small-D and short-output controls, not just the proposed winning region.
HOLDOUT = (24, 26, 29, 32, 35, 37, 40, 46, 48, 49, 51)


def fixtures():
    qs = tuple(islice(filter(_is_prime, range(2**32-2*N+1, 2, -2*N)), 66))
    ctx = dict(ring={'N': N}, working_prime_universe=qs, ordered_P=[])
    for d, lengths in [(3, (45,)), (8, (48,)), (12, (46,)), (11, (9, 22, *HOLDOUT))]:
        # A scrambled gather and overlapping outputs (lift), then contiguous
        # removed rows and disjoint outputs (suffix projection, no NTT timing).
        for suffix in (False, True):
            selection = tuple(range(d)) if suffix else (0, 2, *range(d, 2, -1))
            radices = tuple(qs[i] for i in selection)
            p, rng = prod(radices), Random(177+d)
            xs = [0, 1, p-1, p//2-1, p//2, p//2+1, p//2+2]
            xs.extend(rng.randrange(p) for _ in range(N-len(xs)))
            centered = [x if x <= p//2 else x-p for x in xs]
            pack = struct.Struct(f'<{N}I').pack
            rows = [pack(*(x % q for x in centered)) for q in qs]
            data = b''.join(rows[:max(selection)+1])
            src = (0, 1, 0, len(data))
            for limbs in lengths:
                start = d if suffix else 0
                want = b''.join(rows[start:start+limbs])
                dst = (0, 1, len(data), len(want))
                plans = [_Planner(ctx, 4), _Planner(ctx, 4)]
                for fused, plan in enumerate(plans):
                    plan.crt_rows('rns.mod_up', src, selection, radices, qs[start:start+limbs], dst,
                                  basis_conv=bool(fused))
                assert plans[0].init == plans[1].init and not plans[1].scratch.peak
                assert [s.name for s in plans[0].group] == ['hefra_garner_u32', 'hefra_mod_up_u32']
                assert [s.name for s in plans[1].group] == ['hefra_basis_conv_u32']
                yield (d, limbs, 'suffix' if suffix else 'lift'), data, want, plans


def run(images):
    lib = ct.CDLL('libcuda.so.1')

    def call(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f'{name} failed: {status}')

    call('cuInit', 0)
    count, uuid = ct.c_int(), ct.create_string_buffer(16)
    call('cuDeviceGetCount', ct.byref(count))
    if count.value != 1:
        raise RuntimeError('expected one visible CUDA device')
    call('cuDeviceGetUuid', uuid, 0)
    major, minor = ct.c_int(), ct.c_int()
    call('cuDeviceComputeCapability', ct.byref(major), ct.byref(minor), 0)
    if (major.value, minor.value) != (7, 0) or os.environ['CUDA_VISIBLE_DEVICES'] != f'GPU-{UUID(bytes=uuid.raw)}':
        raise RuntimeError('expected the explicitly selected SM70 UUID')
    ctx = ct.c_void_p()
    call('cuCtxCreate_v2', ct.byref(ctx), 0, 0)
    try:
        modules = [ct.c_void_p(), ct.c_void_p()]
        for module, path in zip(modules, images, strict=True):
            call('cuModuleLoad', ct.byref(module), os.fsencode(path))
        begin, end, elapsed = ct.c_void_p(), ct.c_void_p(), ct.c_float()
        for event in (begin, end):
            call('cuEventCreate', ct.byref(event), 0)
        for shape, data, want, (split, fused) in fixtures():
            addresses = {}
            for r, size in ((0, len(data)+len(want)), (1, split.scratch.peak), (_PERSISTENT, split.persist.peak)):
                addresses[r] = ct.c_uint64()
                call('cuMemAlloc_v2', ct.byref(addresses[r]), ct.c_size_t(size))
            call('cuMemcpyHtoD_v2', addresses[0], data, ct.c_size_t(len(data)))

            def bind(module, launch):
                fn = ct.c_void_p()
                call('cuModuleGetFunction', ct.byref(fn), module, launch.name.encode())
                args = [addresses[r].value+off for r, _, off, _ in launch.bindings] + list(launch.constants)
                slots = (ct.c_uint64*len(args))(*args)
                ptrs = (ct.c_void_p*len(args))(*(ct.addressof(slots)+8*i for i in range(len(args))))

                def issue(_storage=slots):  # ptrs holds only addresses, not the backing scalar storage
                    call('cuLaunchKernel', fn, *launch.grid, *launch.block, launch.shared, None, ptrs, None)
                return issue

            for launch in split.init:
                bind(modules[0], launch)()
            groups = {key: [bind(module, launch) for launch in plan.group] for key, module, plan in (
                ('off', modules[0], split), ('on', modules[0], fused), ('candidate', modules[1], fused))}
            output = ct.c_uint64(addresses[0].value+len(data))
            got = ct.create_string_buffer(len(want))
            samples = {key: [] for key in groups}
            for key, launches in groups.items():
                call('cuMemsetD8_v2', output, 0xff, ct.c_size_t(len(want)))
                for issue in launches:
                    issue()
                call('cuMemcpyDtoH_v2', got, output, ct.c_size_t(len(want)))
                if got.raw != want:
                    raise AssertionError((shape, key, 'centered integer oracle mismatch'))
            # Warm each route, then balance all six execution orders twice.
            for order in [tuple(groups)] + list(permutations(groups))*2:
                for key in order:
                    call('cuEventRecord', begin, None)
                    for _ in range(64):
                        for issue in groups[key]:
                            issue()
                    call('cuEventRecord', end, None)
                    call('cuEventSynchronize', end)
                    call('cuEventElapsedTime', ct.byref(elapsed), begin, end)
                    samples[key].append(round(elapsed.value*1000/64, 4))
            for values in samples.values():
                values.pop(0)
            print(json.dumps(dict(shape=shape, us={k: median(v) for k, v in samples.items()}, samples=samples)), flush=True)
            for addr in addresses.values():
                call('cuMemFree_v2', addr)
    finally:
        call('cuCtxDestroy_v2', ctx)


if __name__ == '__main__':
    full_uuid = r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
    if len(sys.argv) != 3 or not re.fullmatch(full_uuid, os.environ.get('CUDA_VISIBLE_DEVICES', '')):
        raise SystemExit('CUDA_VISIBLE_DEVICES=GPU-<uuid> python tests/basis_conv_probe.py baseline.cubin candidate.cubin')
    sidecar = Path(__file__).resolve().parents[1]/'runtime/cuda/rns_dispatch_kernels.meta.json'
    paths = list(map(Path, sys.argv[1:]))
    for path in paths:
        errors = audit_cuda_cubin(path, 70, sidecar, expected_source='rns_dispatch_kernels.cu')
        if errors:
            raise ValueError(errors)
        print(path, sha256(path.read_bytes()).hexdigest(), file=sys.stderr)
    run(paths)
