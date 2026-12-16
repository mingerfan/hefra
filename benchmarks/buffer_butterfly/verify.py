"""Integer oracle and standalone verifier. Only stdlib and the deployed Runtime."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

N = 8
MODULI = {
    32: (4255252481, 4267442177, 4266393601),
    64: (1152921504606830593, 1152921504606791681, 1152921504606748673),
}
SYMBOL = 'bench_buffer_butterfly_run'
CPU_IMPORTS = (SYMBOL, 'hal.upload', 'hal.download_results', 'hal.dispatch', 'hal.dispatch_range', 'hal.copy')
CUDA_IMPORTS = (SYMBOL, 'hal.upload_rank', 'hal.download_results', 'hal.dispatch_async',
                'hal.dispatch_range_async', 'hal.fence_join', 'hal.fence_await', 'hal.copy_rank', 'hal.fill_rank')


def vectors(bits, seed=0):
    """Two CT2s, then six ordered model results; use unbounded Python integers."""
    x, y, plus, minus, twice_y, repeated = [], [], [], [], [], []
    for c in range(2):
        for j, q in enumerate(MODULI[bits]):
            t = 1 + 17 * c + 43 * j + 71 * seed
            a = (0, 1, q-1, q-1, 1, 0, t, q-t)
            b = (1, q-1, q-1, 0, 1, q-1, q-2*t, 3*t)
            for u, v in zip(a, b):
                x.append(u)
                y.append(v)
                plus.append((u + v) % q)
                minus.append((u - v) % q)
                twice_y.append(2 * v % q)
                repeated.append(2 * (u - v) % q)
    return (x, y), (plus, minus, twice_y, repeated, plus, minus)


def check_results(actual, expected):
    for p, (got, want) in enumerate(zip(actual, expected, strict=True)):
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            if a != b:
                c, j = divmod(i // N, 3)
                raise AssertionError(f'output {p}[{c},{j},{i % N}]: got {a}, expected {b}')


@contextmanager
def callbacks(fail=False):
    """Serial benchmark only: record calls, not selectors or dispatch counts."""
    trace, inject = 'HEFRA_BUTTERFLY_TRACE', 'HEFRA_BUTTERFLY_FAIL'
    saved = {key: os.environ.get(key) for key in (trace, inject)}
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / 'calls'
        try:
            os.environ[trace] = str(log)
            os.environ.pop(inject, None)
            if fail:
                os.environ[inject] = '1'
            yield
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            if calls != ([{'site': 0}] if fail else [{'site': 0}, {'site': 1}]):
                raise AssertionError(f'unexpected host callbacks: {calls}')
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


# Minimal public session ABI v1 (hefra_rt/runtime.h, hefra_rt/vm.h). No Python
# package, compiler, CUDA toolkit, original image or callback registration.
U32, U64, I64, Ptr = ct.c_uint32, ct.c_uint64, ct.c_int64, ct.c_void_p
Uuid = ct.c_uint8 * 16


class Status(ct.Structure):
    _fields_ = [('code', ct.c_int), ('message', ct.c_char * 256)]

    def check(self, where):
        if self.code:
            raise RuntimeError(f'{where}: {self.message.decode(errors="replace")}')


class View(ct.Structure):
    _fields_ = [('size', U32), ('dtype', U32), ('data', Ptr), ('length', U64), ('rank', U32),
                ('writable', ct.c_uint8), ('reserved', ct.c_uint8 * 3), ('shape', I64 * 8)]

    def words(self, dtype, word, count):
        if (not self.data or self.size != ct.sizeof(View) or self.dtype != dtype or self.rank != 1
                or self.shape[0] != count or self.length != count * ct.sizeof(word)):
            raise RuntimeError('invalid HOST_VIEW')
        return (word * count).from_address(self.data)


class Args(ct.Structure):
    _fields_ = [('ints', Ptr), ('ni', U32), ('inputs', ct.POINTER(Ptr)), ('ninputs', U32),
                ('int_rets', Ptr), ('nr', U32), ('outputs', ct.POINTER(Ptr)), ('noutputs', U32)]


class Deployment(ct.Structure):
    _fields_ = [('plan', U32), ('exec_count', U32), ('execs', Ptr), ('cpu_hash', U64), ('uuid', Uuid),
                ('manifest', Ptr), ('size', ct.c_size_t), ('id', U32), ('mount_count', U32), ('mounts', Ptr)]


class Rank(ct.Structure):
    _fields_ = [('logical', U32), ('uuid', Uuid)]


class Domain(ct.Structure):
    _fields_ = [('plan', U32), ('count', U32), ('ranks', ct.POINTER(Rank)), ('collective_count', U32),
                ('reserved', U32), ('collectives', Ptr)]


class Options(ct.Structure):
    _fields_ = [('version', U32), ('size', U32), ('features', U64), ('plan', U32), ('count', U32),
                ('allowlist', ct.POINTER(ct.c_char_p)), ('digest', ct.c_char_p), ('ndeploy', U32),
                ('reserved', U32), ('deploy', ct.POINTER(Deployment)), ('ndomain', U32),
                ('reserved2', U32), ('domain', ct.POINTER(Domain))]


def options(job, uuids):
    cuda = job['backend'] == 'cuda'
    if len(uuids) != (len(job['ranks']) if cuda else 0) or len(set(uuids)) != len(uuids):
        raise ValueError('supply one distinct --cuda-uuid per logical GPU in plan order')
    names = CUDA_IMPORTS if cuda else CPU_IMPORTS
    if len(uuids) > 1:
        names += ('hal.collective_async', 'hal.transfer_async')
    allow = (ct.c_char_p * len(names))(*(s.encode() for s in names))
    opts = Options(version=1, size=ct.sizeof(Options), features=(1 << 2) | int(job['bits'] == 32),
                   plan=job['plan'], count=len(names), allowlist=allow, digest=bytes.fromhex(job['sha256']))
    if cuda:
        deploy = Deployment(plan=opts.plan)
        if len(uuids) == 1:
            deploy.uuid[:] = uuids[0]
        else:
            ranks = (Rank * len(uuids))()
            for item, logical, uuid in zip(ranks, job['ranks'], uuids, strict=True):
                item.logical, item.uuid[:] = logical, uuid
            opts.ndomain, opts.domain = 1, ct.pointer(Domain(opts.plan, len(ranks), ranks))
        opts.ndeploy, opts.deploy = 1, ct.pointer(deploy)
    return opts


def shards(values, ranks):
    # Public I/O is cyclic and padded per component. The callback must instead
    # consult each actual descriptor, including for internal arena values.
    limbs = len(values) // (2 * N)
    rows = (limbs + ranks - 1) // ranks
    for r in range(ranks):
        shard = [0] * (2 * rows * N)
        for c in range(2):
            for i, j in enumerate(range(r, limbs, ranks)):
                src, dst = (c * limbs + j) * N, (c * rows + i) * N
                shard[dst:dst+N] = values[src:src+N]
        yield shard


def invoke(lib, session, job, seed, fail=False):
    inputs, expected = vectors(job['bits'], seed)
    dtype, word = (7, U32) if job['bits'] == 32 else (2, U64)
    parts = [s for x in inputs for s in shards(x, len(job['ranks']))]
    src, dst = (Ptr * len(parts))(), (Ptr * len(expected))()
    args = Args(inputs=src, ninputs=len(src), outputs=dst, noutputs=len(dst))
    try:
        for i, values in enumerate(parts):
            view, n = View(), I64(len(values))
            src[i] = lib.hefra_vm_alloc_host_view(dtype, 1, ct.byref(n), ct.byref(view))
            if not src[i] or not view.writable:
                raise RuntimeError('cannot allocate input')
            view.words(dtype, word, len(values))[:] = values
        with callbacks(fail):
            status = lib.hefra_session_invoke(session, job['ordinal'], ct.byref(args))
            if fail:
                if not status.code or b'injected butterfly failure' not in status.message or any(dst):
                    raise AssertionError('expected author failure and all result slots still NULL')
                return
            status.check('invoke')
        actual = []
        for ref, want in zip(dst, expected, strict=True):
            view = View()
            if not ref or not lib.hefra_vm_inspect_host_view(ref, ct.byref(view)):
                raise RuntimeError('missing ciphertext result')
            actual.append(view.words(dtype, word, len(want))[:])
        check_results(actual, expected)
    finally:
        for ref in (*dst, *src):
            if ref:
                lib.hefra_vm_ref_release(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True, help='independently trusted publisher record')
    parser.add_argument('--cuda-uuid', action='append', default=[], help='repeat in plan rank order')
    parser.add_argument('--allow-research', action='store_true', required=True)
    args = parser.parse_args()
    job = json.loads(args.approval.read_text())
    data = Path(__file__).with_name('model.hefra').read_bytes()
    if sha256(data).hexdigest() != job['sha256']:
        raise ValueError('model differs from trusted approval')
    opts = options(job, [UUID(s.removeprefix('GPU-')).bytes for s in args.cuda_uuid])
    lib = ct.CDLL(str(args.runtime_lib.resolve(strict=True)))

    def bind(name, result, *types):
        fn = getattr(lib, 'hefra_' + name)
        fn.restype, fn.argtypes = result, types

    bind('runtime_abi_version', U32)
    bind('session_open', Status, ct.c_char_p, ct.c_size_t, ct.POINTER(Options), ct.POINTER(Ptr))
    bind('session_invoke', Status, Ptr, U32, ct.POINTER(Args))
    bind('session_close', Status, Ptr)
    bind('session_destroy', None, Ptr)
    bind('vm_alloc_host_view', Ptr, U32, U32, ct.POINTER(I64), ct.POINTER(View))
    bind('vm_inspect_host_view', ct.c_int, Ptr, ct.POINTER(View))
    bind('vm_ref_release', None, Ptr)
    if lib.hefra_runtime_abi_version() != 1 or ct.sizeof(Options) != 72:
        raise RuntimeError('incompatible Runtime ABI')
    session = Ptr()
    lib.hefra_session_open(data, len(data), ct.byref(opts), ct.byref(session)).check('open')
    try:
        invoke(lib, session, job, 0)
        invoke(lib, session, job, 1)
        invoke(lib, session, job, 2, fail=True)  # failed invocations quarantine the session
        lib.hefra_session_close(session).check('close')
    finally:
        lib.hefra_session_destroy(session)
    print(f"PASS {job['backend']} u{job['bits']}: two input sets, ordered outputs, call counts, failure atomicity")


if __name__ == '__main__':
    main()
