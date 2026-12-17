"""Retarget a portable NTT plaintext without changing its mathematical type."""
from hashlib import sha256
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native planner')
Q = (97, 113, 4293918721)


def _planner(tmp_path, monkeypatch, *, width=4, basis=Q, store=True):
    from hefra.stage1 import CryptoContext
    from hefra.stage2 import _native_params as params
    ctx = CryptoContext(8, basis, (), (basis,), (basis,), security_profile='test-only-ternary')
    root = tmp_path/'graph.s1'
    (root/'pt').mkdir(parents=True)
    a = SimpleNamespace(context=ctx, root=root, manifest={'crypto_context': ctx.to_dict()})
    monkeypatch.setattr(params, 'inspect_type', lambda ty: ty)
    return params.ParamPlanner(a, width, 'auto', tmp_path/'store' if store else None)


def _ref(p, data, scale=2.**40, *, key=None):
    key = key or sha256(data).hexdigest()
    path = p.artifact.root/'pt'/(key+'.bin')
    path.write_bytes(data)
    ty = dict(basis=p.ctx.working_prime_universe, scale=scale)
    op = SimpleNamespace(name='rns.pt_ref', results=[SimpleNamespace(type=ty)],
                         attributes={'sha256': SimpleNamespace(value=key), 'byte_len': SimpleNamespace(value=len(data))})
    return SimpleNamespace(operation=op), path


def _rows():
    return np.array([[0, 1, q-1, q//2]*2 for q in Q], dtype='<u8')


def test_typed_aliases_and_target_digest(tmp_path, monkeypatch):
    p = _planner(tmp_path, monkeypatch)
    src = _rows().tobytes()
    expected = _rows().astype('<u4').tobytes()
    a, path = _ref(p, src)
    b, _ = _ref(p, src, 2.**41)
    assert [p.external(op) for op in (a, b, a)] == [0, 1, 0]
    assert len(p._narrowed) == 1
    p.publish()
    x, y = p.parameters
    assert x['descriptor']['scale_bits'] != y['descriptor']['scale_bits']
    assert x['descriptor']['residue_format'] == 'canonical_u32_le'
    assert x['descriptor']['ordered_prime_ids'] == [0, 1, 2]
    dest, = (tmp_path/'store/pt').iterdir()
    assert x['key'] == y['key'] == dest.stem == sha256(expected).hexdigest()
    assert dest.read_bytes() == expected and path.read_bytes() == src
    assert p.external(_ref(p, expected)[0]) == 0


@pytest.mark.parametrize('ranks,packed', [(1, False), (1, True), (2, False), (2, True), (4, True)])
def test_cuda_layout(tmp_path, monkeypatch, ranks, packed):
    p = _planner(tmp_path, monkeypatch)
    a, _ = _ref(p, _rows().tobytes())
    i = p.external(a)
    order, slices = p.finalize_cuda([i, i], ranks, packed)
    p.publish()
    item, = p.parameters
    assert order == {i: 0} and item['scope'] == ('pt' if ranks == 1 and not packed else 'raw')
    blob = (tmp_path/'store'/item['scope']/(item['key']+'.bin')).read_bytes()
    assert sha256(blob).hexdigest() == item['key']
    for rank, (off, size) in enumerate(slices[i]):
        assert off % 64 == 0 and blob[off:off+size] == _rows()[rank::ranks].astype('<u4').tobytes()


@pytest.mark.parametrize('attack', ['digest', 'overflow', 'prime', 'short', 'changed', 'wide', 'widen'])
def test_reject_bad_sources(tmp_path, monkeypatch, attack):
    basis = (97, 113, 576460752303422881) if attack == 'wide' else Q
    p = _planner(tmp_path, monkeypatch, width=8 if attack == 'widen' else 4, basis=basis)
    words = _rows()
    if attack in ('overflow', 'prime'):
        words[1, 6] = (1 << 32) + 1 if attack == 'overflow' else Q[1]
    data = words.astype('<u4').tobytes() if attack == 'widen' else words.tobytes()
    op, path = _ref(p, data[:-1] if attack == 'short' else data, key='0'*64 if attack == 'digest' else None)
    with pytest.raises(ValueError, match='pt_ref'):
        p.external(op)
        if attack == 'changed':
            path.write_bytes(bytes(len(data)))
            p.publish()
    assert not (tmp_path/'store/manifest.json').exists()


def test_planning_without_store_and_same_width(tmp_path, monkeypatch):
    src = _rows().tobytes()
    p = _planner(tmp_path, monkeypatch, store=False)
    i = p.external(_ref(p, src)[0])
    p.finalize_cuda([i], 2, True)
    p.publish()
    assert not (tmp_path/'store').exists()
    p = _planner(tmp_path/'same', monkeypatch, width=8)
    op, path = _ref(p, src)
    p.external(op)
    p.publish()
    dest, = (tmp_path/'same/store/pt').iterdir()
    assert dest.samefile(path) and dest.read_bytes() == src
