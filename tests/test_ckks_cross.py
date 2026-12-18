"""Small-ring cross-keyset fixtures, independent of the compiler and its plans."""
from array import array
from contextlib import closing
from dataclasses import replace
from hashlib import sha256, shake_256
from itertools import count, islice
import json
from math import prod
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import _ckks_client as client
from oracle import rns_math as rns
from oracle.crypto_context import CryptoContext, canonical_json


native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires CPU RNS runtime')
FORMATS = {'canonical_u32_le': 'I', 'canonical_u64_le': 'Q'}
N, SEED = 64, 17
Q = (4294914049, 4294895617, 4294850561, 4294828033, 4294809601)
P = (4294957057, 4294955009, 4294924289)
DIGITS = (Q[1:4], (Q[0], Q[4]))  # irregular fixed scheme, not the inbound partition
CTX = CryptoContext(N, Q, P, (Q[:2], Q[:4], Q), DIGITS)


def _record(inbound, h=32, *, ctx=CTX, q=None, p=None, digits=None):
    sparse = f'boot_sparse_h{h}'
    src, dst = ('ks0', sparse) if inbound else (sparse, 'ks0')
    name = f'{src}.cross.{dst}' + ('.p2.w2' if inbound else '')
    q = q or (Q[:2] if inbound else Q)
    p = p or (ctx.ordered_P[:2] if inbound else ctx.ordered_P)
    digits = digits or ((Q[:2], Q[2:4], Q[4:]) if inbound else ctx.digit_partition)
    scheme = dict(context_id=ctx.context_id, storage_Q=Q, ordered_P=p, digit_partition=digits,
                  gadget='hybrid-crt-idempotent')
    ids = list(replace(ctx, ordered_P=p, digit_partition=digits).active_digits(q))
    st = dict(version=1, context_id=ctx.context_id, scheme_id=sha256(canonical_json(scheme)).hexdigest(),
              storage_Q=list(q), ordered_P=list(p), digit_partition=list(map(list, digits)), digit_ids=ids)
    return dict(ctx='ctx0', keyset=src, key_name=name, kind='cross', src=src, dst=dst, dir=src+'->'+dst,
                galois_elt=None, basis=list(q+p), active_digits=ids.copy(), storage=st)


def _secret(keyset):
    if keyset == 'ks0':
        return tuple(x % 3 - 1 for x in shake_256(f'hefra:ckks:sk:v1:{SEED}:{N}'.encode()).digest(N))
    h = int(keyset.removeprefix('boot_sparse_h'))
    prefix = f'hefra:ckks:sk:sparse:v1:{SEED}:{N}:{keyset}'
    positions = {}
    for block in count():
        raw = shake_256(f'{prefix}:support:{block}'.encode()).digest(4*h)
        positions.update(dict.fromkeys(x % N for x in struct.unpack(f'<{h}I', raw)))
        if len(positions) >= h:
            break
    signs = shake_256(f'{prefix}:signs'.encode()).digest(h)
    signed = dict(zip(positions, (1 if x % 2 else -1 for x in signs)))
    return tuple(signed.get(i, 0) for i in range(N))


def test_exact_weight_tapes_and_keyset_limits():
    for fmt in FORMATS:
        c = client.CkksClient(CTX, fmt, seed=SEED)
        assert c.secret_coefficients() == c.sk == _secret('ks0')
        for h in (2, 4, 8, 16, 32, 48, 64):
            name = f'boot_sparse_h{h}'
            s = c.secret_coefficients(name)
            assert s == _secret(name) and sum(map(abs, s)) == h
            assert s != client.CkksClient(CTX, fmt, seed=SEED+1).secret_coefficients(name)
        for name in ('ks1', 'boot_sparse_h1', 'boot_sparse_h032', 'boot_sparse_h63', 'boot_sparse_h32x', None):
            with pytest.raises(ValueError, match='keyset'):
                c.secret_coefficients(name)
        for n, h in ((16, 32), (1024, 16)):
            with pytest.raises(ValueError, match='keyset'):
                client.CkksClient(replace(CTX, N=n), fmt).secret_coefficients(f'boot_sparse_h{h}')


def _check_key(record, blob, code):
    """Reconstruct every row, including the no-signal P limbs, using only Python integers."""
    st = record['storage']
    ctx = replace(CTX, ordered_P=st['ordered_P'], digit_partition=st['digit_partition'])
    basis = tuple(record['basis'])
    src, dst = map(_secret, (record['src'], record['dst']))
    target = rns.ntt(rns.Poly.from_coeffs(dst, basis, ctx))
    words = array(code, blob)
    assert len(words) == 2*N*len(basis)*len(st['digit_ids'])
    limbs = (words[i:i+N] for i in range(0, len(words), N))
    rows = {}
    for d in st['digit_ids']:
        pairs = (tuple(islice(limbs, 2)) for _ in basis)
        b, a = rows[d] = tuple(rns.Poly(basis, parts, 'ntt', ctx) for parts in zip(*pairs))
        label = (f'hefra:ckks:evk:cross:v1:{SEED}:{N}:{CTX.context_id}:{record["src"]}:{record["dst"]}:'
                 f'{st["scheme_id"]}:{record["key_name"]}:{d}')
        error = tuple(x % 3 - 1 for x in shake_256((label+':e').encode()).digest(N))
        lhs = rns.intt(rns.poly_madd(a, target, b))
        for q, row, uniform in zip(basis, lhs.limbs, a.limbs):
            factor = prod(ctx.ordered_P) if q in ctx.digit_partition[d] else 0
            assert row == tuple((factor*s + e) % q for s, e in zip(src, error))
            draws = struct.unpack(f'<{N}Q', shake_256(f'{label}:a:{q}:0'.encode()).digest(8*N))
            assert max(draws) < 2**64 - 2**64 % q  # no rejection on these tapes
            assert uniform == tuple(x % q for x in draws)
    return SimpleNamespace(ctx=ctx, rows=rows)


def _flat(parts):
    return [x for part in parts for row in part.limbs for x in row]


def _switch(c, record, key, parts):
    c0, c1 = parts
    basis = c0.basis
    coeff = rns.intt(c1)
    digits = {d: rns.ntt(rns.mod_up(coeff, basis, d, key.ctx)) for d in key.rows}
    inner = rns.key_switch_inner(digits, key, tuple(key.rows))
    v0, v1 = (rns.ntt(rns.mod_down(rns.intt(u), basis, key.ctx)) for u in inner)
    switched = rns.poly_add(c0, v0), v1
    src, dst = record['src'], record['dst']
    x = c.phase(_flat(parts), basis, keyset=src)
    y = c.phase(_flat(switched), basis, keyset=dst)
    s = rns.ntt(rns.Poly.from_coeffs(_secret(dst), basis, key.ctx))
    assert y == list(rns.centered_crt(rns.intt(rns.poly_madd(v1, s, switched[0])), basis))
    # Each centered digit and each rounding remainder has magnitude < P/2.
    bound = (N*len(digits) + 1 + sum(map(abs, _secret(dst)))) // 2
    assert max(abs(a-b) for a, b in zip(x, y)) <= bound
    assert c.phase(_flat(switched), basis, keyset=src) != y
    return switched, y


@native
@pytest.mark.parametrize('fmt', FORMATS)
def test_two_cross_equations_switch_lift_and_exact_phase(tmp_path, fmt):
    records = [_record(inbound, h) for h in (32, 48) for inbound in (True, False)]
    with closing(client.CkksClient(CTX, fmt, seed=SEED)) as c:
        # Prime the main-secret source cache on exactly the exit basis.
        c.evk_blob('rot', 5)
        ids, mounts = c.provision_evks(records, tmp_path, workers=1)
        keys = []
        for r in records:
            digest = ids[r['key_name']]
            blob = Path(mounts['evk', digest]).read_bytes()
            assert sha256(blob).hexdigest() == digest
            keys.append(_check_key(r, blob, FORMATS[fmt]))
        # Encrypt on the true bottom. Lift the two switched components, not
        # the phase: the new decryption may include multiples of the bottom Q.
        low, top = keys[:2]
        words = c.encrypt([.25+.125j, -.5], Q[:2], 2.**42)
        rows = [words[i:i+N] for i in range(0, len(words), N)]
        parts = tuple(rns.Poly(Q[:2], rows[i:i+2], 'ntt', low.ctx) for i in (0, 2))
        switched, y = _switch(c, records[0], low, parts)
        lifted = tuple(rns.ntt(rns.Poly.from_coeffs(rns.centered_crt(rns.intt(v), Q[:2]), Q, top.ctx))
                       for v in switched)
        z = c.phase(_flat(lifted), Q, keyset='boot_sparse_h32')
        assert max(map(abs, z)) > 2**64 and [rns.center(x, prod(Q[:2])) for x in z] == y
        _switch(c, records[1], top, lifted)
        with pytest.raises(ValueError, match='keyset'):
            c.phase(words, Q[:2], keyset='ks1')
        with pytest.raises(ValueError, match='length'):
            c.phase(words[:2*N], Q[:2])
        words[-1] = Q[1]
        with pytest.raises(ValueError, match='noncanonical'):
            c.phase(words, Q[:2])


@native
@pytest.mark.parametrize('fmt', FORMATS)
def test_cross_cache_pins_and_standalone_spawn(tmp_path, fmt, monkeypatch):
    records = [_record(inbound, h) for h in (32, 64) for inbound in (True, False)]
    root = tmp_path/'serial'
    with closing(client.CkksClient(CTX, fmt, seed=SEED)) as c:
        ids, mounts = c.provision_evks(records, root, workers=1)
        assert len(set(ids.values())) == 4
        with monkeypatch.context() as patch:
            patch.setattr(c, '_evk_chunks', lambda *a: pytest.fail('warm key regenerated'))
            assert c.provision_evks(records, root, expected_digests=ids)[0] == ids
        # A pinned file of the correct extent but for another sparse keyset
        # does not establish a cold compact index, including on the fixed exit.
        for r, sibling in zip(records[:2], records[2:]):
            digest = ids[sibling['key_name']]
            cold = tmp_path/'cold'
            cold.mkdir(exist_ok=True)
            shutil.copy(mounts['evk', digest], cold)
            with pytest.raises(ValueError, match='digest mismatch'):
                c.provision_evks([dict(r, expected_sha256=digest)], cold)
        rt = c._runtime().path
    for r in records:
        d = ids[r['key_name']]
        r.update(expected_sha256=d, byte_length=Path(mounts['evk', d]).stat().st_size)
    shutil.copy(client.__file__, tmp_path/'_ckks_client.py')
    script = '''
import json, sys
sys.path.insert(0, sys.argv[1])
from _ckks_client import CkksClient
spec, fmt, seed, records, ids = json.load(sys.stdin)
c = CkksClient(spec, fmt, seed=seed, runtime_lib=sys.argv[2])
assert c.provision_evks(records, 'pool', expected_digests=ids, workers=2)[0] == ids
assert 'hefra' not in sys.modules
'''
    spec = client.context_spec_dict(CTX) | dict(context_id=CTX.context_id)
    subprocess.run([sys.executable, '-IS', '-c', script, str(tmp_path), rt], cwd=tmp_path, check=True,
                   input=json.dumps([spec, fmt, SEED, records, ids]), text=True, timeout=30)


def test_reject_wrong_direction_and_reserved_aliases(tmp_path):
    c = client.CkksClient(CTX, 'canonical_u32_le')
    with pytest.raises(ValueError, match='EVK'):
        c.evk_blob('cross')
    for inbound in (True, False):
        r = _record(inbound)
        for field in ('storage', 'galois_elt', 'keyset', 'dir', 'src', 'dst'):
            with pytest.raises(ValueError, match='EVK'):
                c.provision_evks([{k: v for k, v in r.items() if k != field}], tmp_path)
        for bad in (dict(src=r['dst']), dict(dst=r['src']), dict(dir=r['dst']+'->'+r['src']),
                    dict(keyset=r['dst']), dict(key_name=_record(not inbound)['key_name']),
                    dict(galois_elt=1), dict(ctx='ctx1'), dict(active_digits=[False]), dict(byte_length=1)):
            with pytest.raises(ValueError, match='EVK'):
                c.provision_evks([r, dict(r, **bad)], tmp_path)
        with pytest.raises(ValueError, match='EVK'):
            c.provision_evks([_record(inbound, 31)], tmp_path)
    for name in ('boot_sparse_h32', 'boot_sparse_unrecognized'):
        full = dict(kind='relin', key_name=name+'.relin')
        compact = dict(_record(False), **full, keyset=name, src='s^2', dst='s', dir='s^2->s')
        for r in (full, compact):
            with pytest.raises(ValueError, match='keyset'):
                c.provision_evks([r], tmp_path)
    assert not list(tmp_path.iterdir())


def test_reject_rehashed_wrong_coverage_or_scheme(tmp_path):
    c = client.CkksClient(CTX, 'canonical_u64_le')
    # No enlarged inbound file, nor a partial exit hidden in a full union.
    full = _record(False)
    partial = dict(full, basis=list(Q[:4]+P))
    for bad in ([_record(True, q=Q)], [_record(True, q=Q[:4])], [_record(True, p=P)],
                [_record(True, digits=tuple((q,) for q in Q))], [_record(False, q=Q[:4])],
                [_record(False, p=P[:2], digits=(Q[:2], Q[2:4], Q[4:]))], [full, partial]):
        with pytest.raises(ValueError, match='EVK'):
            c.provision_evks(bad, tmp_path)
    for ctx in (replace(CTX, basis_at_level=(Q[:1], Q[:2], Q)),
                replace(CTX, basis_at_level=(Q[:2], Q, Q[:4])), replace(CTX, ordered_P=P[:2])):
        for inbound in (True, False):
            with pytest.raises(ValueError, match='EVK'):
                client.CkksClient(ctx, 'canonical_u64_le').provision_evks([_record(inbound, ctx=ctx)], tmp_path)
    small = replace(CTX, ordered_P=(4294807553, 4294729729, 4294709249))
    for inbound in (True, False):
        r = _record(inbound, ctx=small)
        p = prod(r['storage']['ordered_P'])
        largest = prod(Q[:2] if inbound else DIGITS[0])
        assert p < largest and p.bit_length() == largest.bit_length()
        with pytest.raises(ValueError, match='P product'):
            client.CkksClient(small, 'canonical_u32_le').provision_evks([r], tmp_path)
    assert not list(tmp_path.iterdir())
