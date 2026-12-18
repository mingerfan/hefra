"""Independent B4.7.1 witness; no native build, keys or other benchmark imports."""
from dataclasses import replace
from hashlib import sha256
import math
import struct

import numpy as np
import pytest

from benchmarks.resnet20_native import scale_plan as p, simulate as sim


@pytest.fixture(scope='module')
def edges():
    return p.network()


def test_catalogue_and_automatic_failure():
    # Pinned ordered Q43 || P11, little-endian words, not the context hash.
    assert sha256(struct.pack('<54I', *p.Q, *p.P)).hexdigest() == (
        '225177d72b76220811bb7c4568910d077e4bad763110566378f8136e0649effd')
    assert len(set(p.Q+p.P)) == 54
    for q in p.Q+p.P:
        assert q % (2*p.N) == 1 and q < 2**32
        assert all(q % k for k in range(3, math.isqrt(q)+1, 2))
    assert math.prod(p.Q+p.P) < 2**1770
    assert math.prod(p.P) > max(math.prod(p.Q[i:i+11]) for i in range(0, 43, 11))
    assert p.PREFIX == (2, *range(4, 40), 41, 42, 43)
    assert [len(p.BASIS[i]) for i in (0, 3, 5, 21, 22, 39)] == [2, 6, 8, 24, 25, 43]
    assert p.bits(p.divisor(4)) == '43ef79cdcc3f7940'
    assert p.bits(p.divisor(41)) == '43efc759293fc740'
    for q in (2, 3, 40):
        with pytest.raises(ValueError):
            p.divisor(q)
    ladder = p.D
    for q in p.PREFIX[1:21]:
        ladder = math.sqrt(p.divisor(q)*ladder)
    assert math.log2(p.divisor(24)*ladder/p.D) == pytest.approx(20.98970580516722)
    assert math.log2(p.D*p.D/p.divisor(24)) == pytest.approx(48.020083628494085)


def test_refresh_uses_real_input_bits():
    assert p.twice() == ('4270000000000000', '426fffffffffffff', '4270000000000000')
    path = p.refresh_path()
    assert p.refresh_path(math.nextafter(p.D, 0.))[0][3] != path[0][3]
    assert [q for op, q, _, _ in path if op == 'rs'] == [5, 4, 2, 42, 41, *range(39, 23, -1)]
    assert p.bits(path[-3][2]) == '42bfffffffffff4d'  # below, not equal to 2**45
    assert p.bits(path[-2][3]) == '418fd100004000b2'
    assert all(pt is None or pt >= p.MIN_PT for _, _, _, pt in path)
    with pytest.raises(ValueError, match='entry'):
        p.refresh_path(2.**38)


def test_replay_and_budget(edges):
    report = p.verify(edges)
    counts = report['operations']
    assert (counts['boot_real'], counts['residual'], counts['activation']) == (18, 9, 19)
    assert (counts['rs'], counts['partial'], counts['relin']) == (217, 57, 57)
    assert counts['mul_plain'] == 16925 and counts['add'] == 16818
    assert report['max_add_rel'] == 0 and report['min_pt'] == float.fromhex('0x1.ed93372bed680p+25')
    by_name = {e.name: e for e in edges}
    for name, *_ in p.blocks():
        for i in (1, 2):
            boot = by_name[f'{name}.boot{i}']
            before = by_name[boot.inputs[0]]
            assert (before.q, before.scale, boot.q, boot.scale) == (6, p.D, 24, p.D)
        left, right = map(by_name.get, by_name[name+'.residual'].inputs)
        assert (left.q, left.scale) == (right.q, right.scale) == (6, p.D)
        assert right.op == ('rs' if name in ('s2b0', 's3b0') else 'drop')
    for label, q, mid, final in [('u', 13, '444f740000200000', p.B), ('v', 11, '444f6ac000200000', p.B),
                                 ('giant', 9, '446f67c000200000', p.D)]:
        e = by_name['stem.act.'+label+'.mid']
        assert (e.q, p.bits(e.scale)) == (q, mid)
        assert by_name['stem.act.'+label].scale == final
    assert [(by_name[k].q, by_name[k].scale) for k in ('pool', 'fc', 'logits')] == [(7, p.D), (6, p.D), (2, p.D)]
    with pytest.raises(ValueError, match='stem.act.u.mid: post-rescale drift'):
        p.verify(edges, current_gate=True)


@pytest.mark.parametrize('name,changes,reason', [
    ('stem.act.u.unit', dict(pt=2.**24), 'b_min'),
    ('stem.act.u.mid', dict(scale=p.D), 'RN64'),
    ('stem.act.u', dict(scale=math.nextafter(p.B, math.inf)), 'RN64'),
    ('stem.act.c4', dict(pt=p.D), 'add_plain bits'),
    ('stem.act.sum', dict(inputs=('stem.act.lo', 'stem.act.v')), 'level mismatch'),
    ('s1b0.boot1', dict(inputs=('s1b0.conv1.bias',)), 'boot input'),
    ('s1b0.boot2', dict(scale=math.nextafter(p.D, 0.)), 'RN64'),
    ('s1b0.skip', dict(op='reinterpret_scale'), 'unsupported'),
    ('logits', dict(q=3), 'invalid port'),
])
def test_bad_edges_rejected(edges, name, changes, reason):
    corrupted = [replace(e, **changes) if e.name == name else e for e in edges]
    with pytest.raises(ValueError, match=reason):
        p.verify(corrupted)


def test_partial_cannot_escape(edges):
    leak = p.Edge('leak', 'rotate', ('stem.act.u.mid',), 13, p.D)
    with pytest.raises(ValueError, match='drift'):
        p.verify([*edges, leak])


@pytest.mark.parametrize('ulps,reason', [(1, 'scale view'), (32, 'rel_tol')])
def test_add_checks_exact_equality_even_within_tolerance(edges, ulps, reason):
    e = next(x for x in edges if x.name == 'stem.tap.0.pt')
    pt = e.pt + ulps*math.ulp(e.pt)
    changed = replace(e, pt=pt, scale=p.D*pt)
    with pytest.raises(ValueError, match=reason):
        p.verify([changed if x == e else x for x in edges])


@pytest.mark.parametrize('name,h,cin,cout,ntaps', [('s2b0', 32, 16, 32, 1632), ('s3b0', 16, 32, 64, 2565)])
def test_downsample_masks_and_projection(edges, name, h, cin, cout, ntaps):
    layers, _, _ = sim.weights()
    x = np.random.default_rng(8).uniform(-1., 1., size=(cin, h, h))
    slots = np.full(p.SLOTS, 4.)  # deliberately poison inactive inputs
    slots[:x.size] = x.ravel()
    for layer, n in ((name+'.conv1', ntaps), (name+'.skip', h//2)):
        z = layers[layer].slots(slots, h)
        y = layers[layer].chw(x)
        assert y.shape == (cout, h//2, h//2)
        np.testing.assert_allclose(z[:y.size], y.ravel(), rtol=0., atol=1.e-14)
        assert not z[y.size:].any()
        for suffix, count, q in (('.tap.', n, 8), ('.gather.', 512, 7)):
            terms = [e for e in edges if e.op == 'mul_plain' and e.name.startswith(layer+suffix)]
            assert len(terms) == count and all((e.q, e.pt) == (q, p.divisor(q)) for e in terms)


def test_polynomial_domain_projection_and_tails():
    x = np.linspace(-1., 1., 4097)
    y = sim.polynomial(x, x.size)
    assert sim.norm(y-np.maximum(x, 0.)) <= 1/(7*math.pi)+1.e-13
    assert sim.norm(y-np.polynomial.polynomial.polyval(x, sim.C)) < 1.e-15
    assert .5-sim.sine(.5) == pytest.approx(8.02803482e-4)
    r = sim.evalmod(x, np.arange(-16, 17)[:, None])
    assert sim.norm(r-sim.sine(x)) < 9.e-8
    z = np.zeros(p.SLOTS, dtype=complex)
    z[0] = .5+.75j
    noisy = sim.refresh(z, np.random.default_rng(0), dict(curvature=0., d30_residual=0.))
    assert abs(noisy[0]-sim.sine(.5)) < 9.e-6 and 0 < sim.norm(noisy.imag) <= sim.IMAG_NOISE
    assert sim.norm(sim.polynomial(noisy, 1)[1:]) > 0.  # no noisy tail reset
    with pytest.raises(ValueError, match='tail'):
        sim.boundary(noisy, 1)
    with pytest.raises(ValueError, match='domain'):
        sim.boundary(z*2, 1)


def test_seeded_network():
    report = sim.run(3)
    peaks, layers, logits = report['peaks'], report['layers'], report['logits']
    assert peaks['oracle'] < 1.e-12 and peaks['ideal_tail'] == logits['tail'] == 0.
    assert 0 < peaks['imag'] <= sim.IMAG_NOISE and 0 < peaks['tail'] < 2.e-5
    assert len(layers) == 19*2+18+18+2
    assert all(v['ideal'] <= v['bound'] <= 1. for v in layers.values())
    assert peaks['pre']['bound'] < .473 and peaks['post']['bound'] < .525
    assert peaks['entry']['ideal'] == pytest.approx(.1488044288313)
    assert peaks['entry']['bound'] < .473 and peaks['d30_residual'] < 9.e-8
    assert peaks['vs_poly'] < 6.e-5 and 0 < logits['vs_poly'] < 2.e-6
    assert logits['relative_poly'] < 6.e-5 and logits['vs_relu'] == pytest.approx(.02924938, abs=1.e-6)
    assert report['top1_sim_poly_relu'] == [[4, 4, 2]]*3  # not a classification success criterion
