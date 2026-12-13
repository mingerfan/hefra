"""Standalone verifier for trusted sync-buffer packs. Run python3 -IS, never -O."""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':  # -I omits even the trusted script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_m2_multigpu_golden as m2

SYMBOL = 'ext_test_sync_buffers'
REGISTERED = 'ext_hefra_host_summary_test_sync_buffers'
TRACE = 'HEFRA_TEST_BUFFER_TRACE'


def vectors(row, iteration=0):
    """Independent integer oracle, including each actual callback's expected input."""
    qs, n = row['moduli'], row['N']
    limbs = len(qs)
    indices = [(c, j, k) for c in range(2) for j in range(limbs) for k in range(n)]
    x = []
    for c, j, k in indices:
        v = (1 + c * 100003 + j * 1031 + k * 23 + iteration * 17) % qs[j]
        x.append(qs[j] - 1 - v if (k + j) % 3 else v)
    if dropped := row.get('dropped'):
        # A constant last NTT row is a DC coefficient. Its centered lift is
        # the same at every evaluation point, so the exact rescale needs no FFT.
        tails = [-31 - iteration, 29 + iteration]
        y = [(a - tails[c]) * pow(dropped, -1, qs[j]) % qs[j] for a, (c, j, _) in zip(x, indices)]
        x = [v for c in range(2) for v in x[c*limbs*n:(c+1)*limbs*n] + [tails[c] % dropped]*n]
    else:
        y = [(a + a) % qs[j] for a, (_, j, _) in zip(x, indices)] if row['mixed'] else x
    inputs = []
    for _ in range(row['sites']):
        inputs.append(y)
        y = [(a + y[(c * limbs + (j + 1) % limbs) * n + k]) % qs[j]
             for a, (c, j, k) in zip(y, indices)]
    if row['mixed']:
        y = [(a + b) % qs[j] for a, b, (_, j, _) in zip(y if dropped else x, y, indices)]
    return x, y, inputs


def check_trace(path, row, uuids, inputs):
    ranks = len(uuids)
    expected = []
    for r, uuid in enumerate(uuids):
        count = len(row['moduli'][r::ranks])
        expected.append(f'{r}:{count}:{(uuid if count else bytes(16)).hex()}')
    lines = path.read_text().splitlines()
    assert len(lines) == len(inputs), ('author calls', len(lines), len(inputs))
    for line, want in zip(lines, inputs):
        fields = line.split()
        assert fields[:ranks] == expected, (fields[:ranks], expected)
        assert list(map(int, fields[ranks:])) == want, 'wrong callback input or ordering'
    path.unlink()


def register(lib, path):
    """Register the fixture's sole entry, keeping the trusted DSO alive in the caller."""
    class Entry(ct.Structure):
        _fields_ = [('name', ct.c_char_p), ('fn', m2.H), ('signature', ct.c_byte * 32),
                    ('dtype', m2.U), ('reserved', m2.U)]

    class Table(ct.Structure):
        _fields_ = [('abi', m2.U), ('size', m2.U), ('count', m2.U), ('reserved', m2.U),
                    ('entries', ct.POINTER(Entry))]

    fixture = ct.CDLL(str(path))
    query = fixture.hefra_host_executable_query_v2
    query.restype, query.argtypes = ct.POINTER(Table), []
    table = query().contents
    assert (table.abi, table.size, table.count) == (2, ct.sizeof(Table), 1)
    entry = table.entries[0]
    assert entry.name == b'run' and entry.fn
    reg = lib.hefra_register_buffer_fn
    reg.restype, reg.argtypes = ct.c_char_p, [ct.c_char_p, m2.H, m2.U, m2.H]
    error = reg(REGISTERED.encode(), entry.fn, entry.dtype, None)
    assert not error, error
    return fixture


def _invoke(lib, session, row, layout, iteration):
    code, tag = m2._WORD[row['residue_format']]
    x, expected, inputs = vectors(row, iteration)
    refs, out = (m2.H * layout.ranks)(), (m2.H * layout.ranks)()
    args = m2._Args(ref_args=refs, num_ref_args=len(refs), ref_rets=out, num_ref_rets=len(out))
    try:
        source = m2._ShardLayout(layout.limbs + bool(row.get('dropped')), layout.degree, layout.ranks)
        assert source.shard_words == layout.shard_words
        for r, part in enumerate(source.split(array(code, x))):
            view = m2._View()
            refs[r] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(m2.I64(len(part))), ct.byref(view))
            assert refs[r] and view.writable
            m2._check_view(view, tag, len(part), part.itemsize)
            ct.memmove(view.data, part.buffer_info()[0], view.byte_length)
        status = lib.hefra_session_invoke(session, row['export_ordinal'], ct.byref(args))
        if status.code:
            assert not any(out), 'failed invocation committed model outputs'
        m2._check(status, 'invoke')
        # Compare even the padding (including all bytes of empty ranks), not
        # just the words remaining after _ShardLayout.join drops those rows.
        for r, want in enumerate(layout.split(array(code, expected))):
            view = m2._View()
            assert out[r] and lib.hefra_vm_inspect_host_view(out[r], ct.byref(view))
            m2._check_view(view, tag, len(want), want.itemsize)
            actual = array(code, ct.string_at(view.data, view.byte_length))
            for i, (a, b) in enumerate(zip(actual, want)):
                assert a == b, (row['bundle'], iteration, 'rank', r, 'word', i, a, b)
        return inputs
    finally:
        for handle in (*out, *refs):
            if handle:
                lib.hefra_vm_ref_release(handle)


def _run(lib, root, row, uuids, repeat, trace):
    data = m2._pack_path(root, row['bundle']).read_bytes()
    digest = bytes.fromhex(row['bundle_sha256'])
    assert sha256(data).digest() == digest, row['bundle']
    symbol = REGISTERED if row['registered'] else SYMBOL
    # Only rescale uses collectives. No RNS transfer import is authorized.
    builtins = m2.MULTIGPU_BUILTINS if row.get('dropped') else m2.CUDA_ASYNC_BUILTINS
    opts = m2._options(root, row, uuids, digest, (*builtins, symbol), {})
    opts.enabled_features |= 1 << 2
    layout = m2._ShardLayout(len(row['moduli']), row['N'], len(uuids))
    public_bytes = layout.shard_words * layout.ranks * array(m2._WORD[row['residue_format']][0]).itemsize
    session = m2.H()
    try:
        m2._check(lib.hefra_session_open(m2._ptr(data), len(data), ct.byref(opts), ct.byref(session)), 'open')
        previous = m2._inspect(lib, session, row, 0)
        for i in range(repeat + 1):  # same session, different inputs on warm repeats
            inputs = _invoke(lib, session, row, layout, i)
            check_trace(trace, row, uuids, inputs)
            after = m2._inspect(lib, session, row, i + 1)
            traffic = (after.h2d_bytes - previous.h2d_bytes, after.d2h_bytes - previous.d2h_bytes)
            assert traffic == (public_bytes, public_bytes), ('unexpected framework copies', traffic)
            assert (after.dispatch_submissions > previous.dispatch_submissions) == row['mixed']
            assert (after.collective_p2p_bytes > previous.collective_p2p_bytes) == bool(row.get('dropped'))
            previous = after
        if row['mixed'] and row['sites'] > 1:
            # The author completes its CUDA writes, then fails at the FIRST
            # site. No second callback, following dispatch or download is legal.
            os.environ['HEFRA_TEST_BUFFER_FAIL'] = '1'
            try:
                _invoke(lib, session, row, layout, repeat + 1)
            except RuntimeError as exc:
                assert 'injected buffer author failure' in str(exc), exc
            else:
                raise AssertionError('author error did not stop the VM')
            finally:
                del os.environ['HEFRA_TEST_BUFFER_FAIL']
            check_trace(trace, row, uuids, vectors(row, repeat + 1)[2][:1])
            failed = m2._Inspection()
            m2._check(lib.hefra_session_inspect_full(session, ct.byref(failed)), 'inspect failure')
            assert failed.quarantined and failed.invocations_completed == repeat + 1
            assert failed.d2h_bytes == previous.d2h_bytes
            assert failed.dispatch_submissions == previous.dispatch_submissions + row['prefix_dispatches']
            print('PASS injected failure: one author call, no downstream dispatch or download', flush=True)
        m2._check(lib.hefra_session_close(session), 'close')
        closed = m2._Inspection()
        m2._check(lib.hefra_session_inspect_full(session, ct.byref(closed)), 'inspect closed')
        assert not closed.live_allocations and not closed.current_vram_bytes
    finally:
        if session:
            lib.hefra_session_destroy(session)
    print(f"PASS {row['bundle']}: {len(row['moduli'])} limbs, {repeat + 1} invokes, "
          f"{(repeat + 1) * row['sites']} author calls, H2D/D2H {traffic}, bit-exact", flush=True)


def main():
    if not __debug__:
        raise RuntimeError('verification requires enabled assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, required=True)
    parser.add_argument('--runtime-lib', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=1, help='checked invocations after warmup (minimum 1)')
    args = parser.parse_args()
    root = args.verify.resolve(strict=True)
    manifest = json.loads((root / 'manifest.json').read_bytes())
    assert manifest['version'] == 1 and manifest['cases'] and args.repeat >= 1
    lib = m2._library(args.runtime_lib)
    uuids = m2._gpus(manifest['sm'], manifest['ranks'])
    fixture = None
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / 'calls'
        os.environ[TRACE] = str(trace)
        for row in manifest['cases']:
            if row['registered'] and not fixture:
                path = root / 'registered.so'
                assert sha256(path.read_bytes()).hexdigest() == manifest['registered_sha256']
                fixture = register(lib, path)
            for binding in (uuids, uuids[::-1]) if len(uuids) > 1 else (uuids,):
                print('rank UUIDs:', *(u.hex() for u in binding), flush=True)
                _run(lib, root, row, binding, args.repeat, trace)
    assert not {'hefra', 'numpy', 'pytest', 'oracle'}.intersection(sys.modules)


if __name__ == '__main__':
    main()
