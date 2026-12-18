"""Small-ring EVK wire, sampling and integer-oracle checks, independent of Stage 1/2."""
from array import array
from contextlib import closing
from dataclasses import replace
from hashlib import sha256, shake_256
from math import prod
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import _ckks_client as client
from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext, canonical_json


native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires CPU RNS runtime')
FORMATS = {'canonical_u32_le': 'I', 'canonical_u64_le': 'Q'}
N, SEED = 8, 17
# All limbs exceed 2**31. The first two levels are deliberately non-nested:
# each sees half of two digits, and neither covers the file by itself.
Q = (4294966177, 4294966129, 4294966001, 4294965937, 4294965841, 4294965793)
P = (4294966769, 4294966657, 4294966337)
LEVELS = (Q[0:4:2], Q[1:4:2], Q[:4], (Q[0], Q[4]), Q)
DIGITS = (Q[:2], Q[4:], Q[2:4])
CTX = CryptoContext(N, Q, P, LEVELS, DIGITS)


def _chunks(width):
    return tuple(Q[k:k+width] for k in range(0, len(Q), width))


def _records(kind='rot', g=5, levels=(0, 1), *, p=P, digits=DIGITS, base=CTX, context_id=None):
    context_id = base.context_id if context_id is None else context_id
    scheme = dict(context_id=context_id, storage_Q=Q, ordered_P=p, digit_partition=digits,
                  gadget='hybrid-crt-idempotent')
    ctx = replace(base, ordered_P=p, digit_partition=digits)
    q = [q for q in Q if any(q in LEVELS[i] for i in levels)]
    storage = dict(version=1, context_id=context_id, scheme_id=sha256(canonical_json(scheme)).hexdigest(),
                   storage_Q=q, ordered_P=list(p), digit_partition=list(map(list, digits)),
                   digit_ids=list(ctx.active_digits(q)))
    src, dst = ('s^2', 's') if kind == 'relin' else ('s', 'inv_sigma_s')
    name = 'ks0.' + kind + ('' if g is None else f'.{g}')
    if ctx != base:
        name += f'.p{len(p)}.w{len(digits[0])}'
    return [dict(ctx='ctx0', keyset='ks0', key_name=name, kind=kind, galois_elt=g, src=src, dst=dst,
                 dir=src+'->'+dst, basis=list(LEVELS[i]+p), active_digits=list(ctx.active_digits(LEVELS[i])),
                 storage=storage) for i in levels]


def _slice(full, storage, width, full_basis=Q+P):
    pair = 2 * N * width
    chunks = []
    for d in storage['digit_ids']:
        for q in storage['storage_Q'] + storage['ordered_P']:
            off = (d * len(full_basis) + full_basis.index(q)) * pair
            chunks.append(full[off:off+pair])
    return b''.join(chunks)


def _files(provisioned):
    ids, mounts = provisioned
    result = {name: Path(mounts['evk', digest]).read_bytes() for name, digest in ids.items()}
    assert ids == {name: sha256(blob).hexdigest() for name, blob in result.items()}
    return result


@native
@pytest.mark.parametrize('fmt', FORMATS)
def test_direct_sparse_bytes_and_only_retained_coordinates(tmp_path, fmt, monkeypatch):
    records = _records() + _records('conj', 15, (3,)) + _records('relin', None, (0,))
    seen = []
    sample = client._uniform

    def observe(basis, label):
        seen.append((basis.primes, label))
        return sample(basis, label)

    with closing(client.CkksClient(CTX, fmt, seed=SEED)) as c:
        with monkeypatch.context() as patch:
            patch.setattr(client, '_uniform', observe)
            compact = _files(c.provision_evks(records, tmp_path))
        assert len(compact) == 3
        assert records[0]['storage']['digit_ids'] == [0, 2]
        assert records[0]['storage']['storage_Q'] == list(Q[:4])
        expected = []
        full = _files(c.provision_evks([{k: v for k, v in r.items() if k != 'storage'} for r in records],
                                       tmp_path))
        for name, r in {r['key_name']: r for r in records}.items():
            st, kind, g = r['storage'], r['kind'], r['galois_elt']
            assert full[name] == c.evk_blob(kind, g)
            assert compact[name] == _slice(full[name], st, array(FORMATS[fmt]).itemsize)
            for d in st['digit_ids']:
                expected.append((tuple(st['storage_Q']) + P, f'hefra:ckks:evk:v1:{SEED}:{N}:{kind}:{g}:{d}'))
        assert seen == expected
        # Even an explicitly versioned full layout is the same v0 random tape.
        assert _files(c.provision_evks(_records(levels=(4,)), tmp_path))['ks0.rot.5'] == full['ks0.rot.5']


def _decode_key(record, blob, fmt):
    """Feed sparse, original-ID-indexed rows directly to the existing integer oracle."""
    st = record['storage']
    ctx = replace(CTX, ordered_P=st['ordered_P'], digit_partition=st['digit_partition'])
    basis = tuple(st['storage_Q']) + ctx.ordered_P
    words = array(FORMATS[fmt], blob)
    assert len(words) == 2 * N * len(basis) * len(st['digit_ids'])
    rows = {}
    for slot, d in enumerate(st['digit_ids']):
        parts = [[], []]
        for j in range(len(basis)):
            start = (slot * len(basis) + j) * 2 * N
            for i in (0, 1):
                parts[i].append(words[start+i*N:start+(i+1)*N])
        rows[d] = tuple(rns.Poly(basis, limbs, 'ntt', ctx) for limbs in parts)
    return SimpleNamespace(ctx=ctx, keyset=0, kind=record['kind'], galois_elt=record['galois_elt'], rows=rows)


def _ternary(label):
    return tuple(x % 3 - 1 for x in shake_256(label.encode()).digest(N))


def _check_equation(key, record, sk):
    basis = next(iter(key.rows.values()))[0].basis
    s = rns.ntt(rns.Poly.from_coeffs(sk.coeffs, basis, key.ctx))
    if key.kind == 'relin':
        src, dst = rns.poly_mul(s, s), s
    else:
        src, dst = s, rns.automorphism(s, pow(key.galois_elt, -1, 2*N), 'ntt')
    p = prod(key.ctx.ordered_P)
    for d, (b, a) in key.rows.items():
        digit = key.ctx.digit_partition[d]
        signal = rns.Poly(basis, [tuple(p*x % q for x in limb) if q in digit else (0,)*N
                                  for q, limb in zip(basis, src.limbs)], 'ntt', key.ctx)
        error = rns.intt(rns.poly_sub(rns.poly_madd(a, dst, b), signal))
        if key.ctx == CTX:
            label = f'hefra:ckks:evk:v1:{SEED}:{N}:{key.kind}:{key.galois_elt}:{d}'
        else:
            label = f"hefra:ckks:evk:v2:{SEED}:{N}:{record['storage']['scheme_id']}:{record['key_name']}:{d}"
        # One small, shared error polynomial across *all* limbs (including P).
        assert error == rns.Poly.from_coeffs(_ternary(label+':e'), basis, key.ctx)
        for q, limb in zip(basis, a.limbs):
            raw = shake_256(f'{label}:a:{q}:0'.encode()).digest(8*N)
            samples = struct.unpack(f'<{N}Q', raw)
            assert max(samples) < 2**64 - 2**64 % q  # no rejection in these fixed tapes
            assert limb == tuple(x % q for x in samples)


@native
@pytest.mark.parametrize('fmt', FORMATS)
def test_multiple_schemes_direction_error_and_oracle_switch(tmp_path, fmt):
    cases = [(P, DIGITS, (0, 1)), (P[:2], _chunks(2), (0, 1)), (P, _chunks(1), (0, 1)),
             (P[:1], _chunks(2), (0, 1)), (P[:1], _chunks(1), (3,))]
    # The P1/W2 key is legal per site even though its storage union contains
    # both members of each digit. P1/W1 retains nonconsecutive IDs 0 and 4.
    records = [r for p, digits, levels in cases for kind, g in [('rot', 5), ('relin', None), ('conj', 15)]
               for r in _records(kind, g, levels, p=p, digits=digits)]
    with closing(client.CkksClient(client.context_spec_dict(CTX), fmt, seed=SEED)) as c:
        blobs = _files(c.provision_evks(records, tmp_path, workers=1))
    assert len(blobs) == len(cases) * 3
    slots = (.125+.25j, -.25, .5-.25j, -.1875j)
    for record in records:
        key = _decode_key(record, blobs[record['key_name']], fmt)
        sk = ckks.SecretKey(key.ctx, _ternary(f'hefra:ckks:sk:v1:{SEED}:{N}'), key.keyset)
        _check_equation(key, record, sk)
        basis = tuple(record['basis'][:-len(key.ctx.ordered_P)])
        x = ckks.encrypt(slots, basis, 2.**24, sk, key.ctx, 37)
        # The integer oracle does centered per-digit ModUp, inner product,
        # two independent ModDowns and, where appropriate, switch-first sigma.
        if key.kind == 'relin':
            y, expected = ckks.relin(ckks.mul(x, x), key), [v*v for v in slots]
        elif key.kind == 'rot':
            y, expected = ckks.rotate(x, 1, key), slots[1:]+slots[:1]
        else:
            y, expected = ckks.conjugate(x, key), [v.conjugate() for v in slots]
        assert y.basis == basis and y.scale == (x.scale**2 if key.kind == 'relin' else x.scale)
        assert ckks.decrypt(y, sk, key.ctx) == pytest.approx(expected, abs=2e-6, rel=0)


@native
def test_p_only_change_is_not_truncation(tmp_path):
    ctx = replace(CTX, digit_partition=_chunks(2))
    scheme = dict(base=ctx, p=P[:2], digits=ctx.digit_partition)
    records = _records(**scheme)
    with closing(client.CkksClient(ctx, 'canonical_u32_le', seed=SEED)) as c:
        full = c.evk_blob('rot', 5)
        changed = _files(c.provision_evks(records, tmp_path))['ks0.rot.5.p2.w2']
        wide = _files(c.provision_evks(_records(levels=(4,), **scheme), tmp_path))['ks0.rot.5.p2.w2']
    assert changed != _slice(full, records[0]['storage'], 4)
    assert changed == _slice(wide, records[0]['storage'], 4, Q+P[:2])
    key = _decode_key(records[0], changed, 'canonical_u32_le')
    sk = ckks.SecretKey(key.ctx, _ternary(f'hefra:ckks:sk:v1:{SEED}:{N}'), key.keyset)
    _check_equation(key, records[0], sk)


@native
@pytest.mark.parametrize('fmt', FORMATS)
def test_cache_pins_corruption_layout_and_standalone_pool(tmp_path, monkeypatch, fmt):
    spec = client.context_spec_dict(CTX)
    records = (_records(levels=(0,)) + _records('rot', 13, (0,))
               + _records('conj', 15, (0,), p=P[:2], digits=_chunks(2))
               + _records('relin', None, (0,), digits=_chunks(1)))
    cache = tmp_path/'serial'
    with closing(client.CkksClient(spec, fmt, seed=SEED)) as c:
        ids, mounts = c.provision_evks(records, cache, workers=1)
        other = _records(levels=(1,))  # same name, size, digit IDs and scheme; different Q
        alt = c.provision_evks(other, cache)[0]['ks0.rot.5']
        assert alt != ids['ks0.rot.5']
        with monkeypatch.context() as patch:
            patch.setattr(c, '_evk_chunks', lambda *a: pytest.fail('warm key regenerated'))
            assert c.provision_evks(records, cache)[0] == ids
            assert c.provision_evks(other, cache)[0]['ks0.rot.5'] == alt
        with pytest.raises(ValueError, match='digest mismatch'):
            c.provision_evks(other, cache, expected_digests=ids)
        # A valid sibling digest/file is not enough: the index itself must
        # belong to this exact projection, even when the two lengths match.
        pointers = {p.read_text().split()[0]: p for p in (cache/'.index').iterdir()}
        pointers[ids['ks0.rot.5']].write_bytes(pointers[alt].read_bytes())
        assert c.provision_evks(records, cache)[0] == ids
        target = Path(mounts['evk', ids['ks0.rot.5']])
        original = target.read_bytes()
        for wrong in (bytes(len(original)), original[:-1]):
            target.write_bytes(wrong)
            assert c.provision_evks(records, cache, expected_digests=ids)[0] == ids
            assert target.read_bytes() == original
        rt = c._runtime().path
    # Exercise the real spawn/unpickle path with no project or site-packages on sys.path.
    shutil.copy(client.__file__, tmp_path/'_ckks_client.py')
    for r in records:
        digest = ids[r['key_name']]
        r.update(expected_sha256=digest, byte_length=Path(mounts['evk', digest]).stat().st_size)
    script = '''
import json, sys
sys.path.insert(0, sys.argv[1])
from _ckks_client import CkksClient
spec, fmt, seed, records, expected = json.load(sys.stdin)
c = CkksClient(spec, fmt, seed=seed, runtime_lib=sys.argv[2])
assert c.provision_evks(records, 'pool', expected_digests=expected, workers=2)[0] == expected
assert 'hefra' not in sys.modules
'''
    subprocess.run([sys.executable, '-IS', '-c', script, str(tmp_path), rt], cwd=tmp_path, check=True,
                   input=json.dumps([spec, fmt, SEED, records, ids]), text=True, timeout=30)


@pytest.mark.parametrize('field,bad', [
    ('version', True), ('version', 2), ('context_id', '1'*64), ('scheme_id', 'a'*64), ('extra', 0),
    ('storage_Q', list(Q[3::-1])), ('storage_Q', list(Q[:3])), ('storage_Q', list(Q)),
    ('digit_ids', [0, 1]), ('digit_ids', [2, 0]), ('digit_ids', [False, 2]), ('digit_ids', [0, 0, 2]),
    ('ordered_P', []), ('ordered_P', list(P[::-1])), ('digit_partition', [list(Q[:2]), []]),
    ('digit_partition', DIGITS), ('digit_partition', [list(row) for row in DIGITS[:-1]]),
])
def test_reject_storage_schema_and_coordinates(tmp_path, field, bad):
    records = _records()
    records[0]['storage'][field] = bad
    with pytest.raises(ValueError, match='EVK'):
        client.CkksClient(CTX, 'canonical_u64_le').provision_evks(records, tmp_path)


def test_reject_inconsistent_sites_and_rebound_schemes(tmp_path):
    a, b = _records()
    cases = [[a, dict(b, **bad)] for bad in (
        dict(storage=None), dict(src='s^2'), dict(dst='s'), dict(dir='s->s'), dict(ctx='ctx1'),
        dict(keyset='ks1'), dict(key_name='ks0.rot.5.p3.w2'), dict(galois_elt=1, key_name='ks0.rot.1'),
        dict(galois_elt=9), dict(galois_elt=True), dict(kind='conj'), dict(active_digits=[0, 1]),
        dict(active_digits=[False, 2]), dict(basis=list(LEVELS[1]+P[:2])), dict(basis=list(Q[1:3]+P)),
        dict(expected_sha256='bogus'), dict(byte_length=1))]
    cases.extend([[a], [a, {k: v for k, v in b.items() if k != 'storage'}],
                  [a, {k: v for k, v in b.items() if k != 'active_digits'}],
                  [a, _records(levels=(1,))[0]], _records(p=P[1:], digits=_chunks(1)),
                  _records(digits=DIGITS[::-1]), _records(p=P[:2]),
                  _records(p=P[:1], digits=_chunks(2), levels=(0, 2)),
                  [a, b, *_records('conj', 15, context_id='a'*64)]])
    c = client.CkksClient(client.context_spec_dict(CTX), 'canonical_u64_le')
    for records in cases:
        with pytest.raises(ValueError, match='EVK|identity'):
            c.provision_evks(records, tmp_path)
    # When a full context is available, even a consistently rehashed foreign
    # context is rejected. With only a reduced spec that is Gate 1B's job.
    with pytest.raises(ValueError, match='context ID'):
        client.CkksClient(CTX, 'canonical_u64_le').provision_evks(_records(context_id='a'*64), tmp_path)
    assert not list(tmp_path.iterdir())


@native
def test_unchanged_scheme_does_not_gain_a_product_gate(tmp_path):
    ctx = replace(CTX, ordered_P=P[:1])
    records = _records(base=ctx, levels=(2,), p=ctx.ordered_P)
    assert prod(ctx.ordered_P) < prod(ctx.digit_partition[0])
    with closing(client.CkksClient(ctx, 'canonical_u64_le')) as c:
        assert len(_files(c.provision_evks(records, tmp_path))) == 1
