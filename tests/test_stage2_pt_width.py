"""Retarget a portable NTT plaintext without changing its mathematical type."""
from hashlib import sha256
import json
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
    assert p._slab_tmp is not None  # Narrowed graphs always spool, even below the size threshold.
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


@pytest.mark.parametrize('count,threshold', [(1, 192), (2, 256)], ids=['large-slab', 'aggregate'])
def test_cuda_spools_same_width(tmp_path, monkeypatch, count, threshold):
    from hefra.stage2 import _native_params as params
    # Each u64 PT occupies its own 192 B slab. In the aggregate case neither
    # slab reaches the threshold alone, but even the first must be spooled.
    monkeypatch.setattr(params, 'SLAB_MAX_BYTES', _rows().nbytes)
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', threshold)
    p = _planner(tmp_path, monkeypatch, width=8)
    order, expected = [], []
    for i in range(count):
        rows = np.roll(_rows(), i, axis=1)
        order.append(p.external(_ref(p, rows.tobytes())[0]))
        expected.append(rows[[0, 2, 1]].tobytes())  # rank 0, then rank 1
    p.finalize_cuda(order, 2, True)
    store = tmp_path/'store'
    spool, = store.glob('.pt-*')
    assert not p._narrowed and not (store/'manifest.json').exists()
    for i, data in enumerate(expected):
        key = sha256(data).hexdigest()
        assert p.parameters[i] == dict(scope='raw', key=key, byte_length=len(data), descriptor={})
        assert p._sources[i] == spool/(key+'.bin') and p._sources[i].read_bytes() == data

    p.publish()
    assert p._slab_tmp is None and not spool.exists()
    assert json.loads((store/'manifest.json').read_bytes())['parameters'] == p.parameters
    for i, data in enumerate(expected):
        assert p._sources[i] == store/'raw'/(p.parameters[i]['key']+'.bin')
        assert p._sources[i].read_bytes() == data


def test_small_cuda_aliases_do_not_trigger_spooling(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    p = _planner(tmp_path, monkeypatch, width=8)
    data = _rows().tobytes()
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', len(data) + 1)
    a, b = (p.external(_ref(p, data, scale)[0]) for scale in (2.**40, 2.**41))
    order, _ = p.finalize_cuda([a, b], 2, True)
    assert a != b and order[a] == order[b]
    assert p._slab_tmp is None and not (tmp_path/'store').exists()
    p.publish()
    assert (tmp_path/'store/manifest.json').is_file()


@pytest.mark.parametrize('width', [4, 8])
def test_planning_without_store(tmp_path, monkeypatch, width):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    p = _planner(tmp_path, monkeypatch, width=width, store=False)
    i = p.external(_ref(p, _rows().tobytes())[0])
    p.finalize_cuda([i], 2, True)
    p.publish()
    assert p._slab_tmp is None and not p._sources and not (tmp_path/'store').exists()


def test_same_width_link(tmp_path, monkeypatch):
    src = _rows().tobytes()
    p = _planner(tmp_path, monkeypatch, width=8)
    op, path = _ref(p, src)
    p.external(op)
    p.publish()
    dest, = (tmp_path/'store/pt').iterdir()
    assert dest.samefile(path) and dest.read_bytes() == src
