"""B4.6.4 full-slot, two-sided bootstrap contract. No CUDA or extension at reload."""
from dataclasses import replace
from itertools import islice
import math
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from oracle.crypto_context import _is_prime
from oracle.rns_math import primitive_2nth_root

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _ctx():
    from hefra.stage1 import CryptoContext
    bits = (32,)*12 + (28, 28, 31, 31, 32, 32, 30, 31, 32, 31, 32, 32, 31, 31, 31, 32, 32, 31, 32, 32, 32, 30) + (32,)*9
    n = 65536
    pools = {b: list(islice(filter(_is_prime, range((1 << b)-2*n+1, 0, -2*n)), bits.count(b))) for b in set(bits)}
    primes = tuple(pools[b].pop() for b in bits)
    q = primes[:34]
    return CryptoContext(n, q, primes[34:], tuple(q[:i] for i in range(2, 35) if i not in (3, 31)),
                         tuple(q[i:i+9] for i in range(0, 34, 9)), catalog='rational')


def _proposal(template='s2c_q34'):
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal
    return BootstrapProposal('test-s2c', template, 1., 'f'*64, input_level=3)


def test_contract_is_exact_and_not_a_general_sparse_api():
    from hefra.stage1 import Stage1Error, PlanningUnsat
    from hefra.stage1._native_bootstrap_strategy import check_strategy
    ctx = _ctx()
    a = _proposal()
    b = replace(a, template='s2c_q34_r128')
    with pytest.raises(Stage1Error, match='research'):
        check_strategy(a.strategy, False)
    with pytest.raises(Stage1Error, match='input_level'):
        replace(a, input_level=0).contract(ctx)
    for c in (replace(ctx, ordered_P=ctx.ordered_P[:-1]), replace(ctx, security_profile='test-only-ternary')):
        with pytest.raises(PlanningUnsat, match='catalogue'):
            a.contract(c)
    contract = a.contract(ctx)
    assert contract.pre_transform and contract.max_target == 11 and contract.lift.weight == 32
    assert contract.fingerprint() != b.contract(ctx).fingerprint()
    port = dict(ctx='ctx0', kind='fhe.ct', level=3, ncomp=2, keyset='ks0', scale=2.**40)
    contract.profile.check(ctx, port, 11, contract.lift)
    for bad in (dict(level=0), dict(scale=2.**45), dict(keyset='other'), dict(ncomp=3)):
        with pytest.raises(PlanningUnsat):
            contract.profile.check(ctx, port | bad, 11, contract.lift)
    for target in (0, 12, True):
        with pytest.raises(PlanningUnsat, match='target'):
            contract.profile.check(ctx, port, target, contract.lift)
    with pytest.raises(Stage1Error, match='lift'):
        contract.profile.check(ctx, port, 11, replace(contract.lift, weight=48))


def test_transforms_against_direct_pow5_embedding():
    from hefra.stage1._native_s2c_first import _diagonals
    n = 65536
    s = n//2
    rng = np.random.default_rng(41)
    x = rng.normal(size=s) + 1j*rng.normal(size=s)
    rev = np.fromiter((int(f'{i:015b}'[::-1], 2) for i in range(s)), dtype=np.int64)
    bins = np.fromiter((pow(5, j, 2*n)//4 for j in range(s)), dtype=np.int64)
    expected = (np.fft.ifft(x[rev] * np.exp(1j*np.pi*np.arange(s)/n))*s)[bins]
    z = x
    for inverse, strides in ((False, (1, 32, 1024)), (True, (1024, 32, 1))):
        for h in strides:
            table = _diagonals(h, inverse)
            assert len(table) == (32 if h == 1024 else 63)
            z = sum(d*np.roll(z, -k) for k, d in table.items())
        np.testing.assert_allclose(z/s if inverse else z, x if inverse else expected, atol=4e-12, rtol=0)


@pytest.mark.parametrize('k,r,tolerance', [(16, 128, 1e-4), (17, 512, 1e-5)])
def test_degree_30_inclusive_carry_grid(k, r, tolerance):
    from hefra.stage1._native_s2c_first import _series
    a = _series(k, r)
    assert len(a) == 32 and not a[31] and a[30]
    # Stress both sides of the integral endpoints, including outside K=16.
    x = np.linspace(-.5, .5, 257)
    t = (np.arange(-16, 17)[:, None]+x/r)/k
    y = np.polynomial.chebyshev.chebval(t, a)**8
    assert np.max(abs(2*y.imag-x))*math.sqrt(2) < tolerance


def test_scalar_monomials_beyond_signed_i64():
    from hefra.stage1._native_s2c_first import _constant
    n, q = 16, _ctx().working_prime_universe[:4]
    for scale, z in ((1., -1j), (2.**77, -.125+.5j), (2.5, 1.-3j)):
        words = np.frombuffer(_constant(q, n, scale, z), dtype='<u8').reshape(len(q), n)
        for prime, row in zip(q, words, strict=True):
            root = primitive_2nth_root(prime, n)
            for i, v in enumerate(row):
                rev = int(f'{i:04b}'[::-1], 2)
                w = pow(root, (2*rev+1)*n//2, prime)
                assert v == (round(scale*z.real)+w*round(scale*z.imag)) % prime
    with pytest.raises(ValueError, match='capacity'):
        _constant(q[:1], n, 2.**77, 1.)


def test_two_sided_native_body_and_real_rescales():
    from hefra.mlir import ir, create_context
    from hefra.stage1 import Profile, scale_bits
    from hefra.stage1._native_bootstrap_plan import _inspect
    ctx = _ctx()
    contract = _proposal().contract(ctx)
    port = dict(ctx='ctx0', kind='fhe.ct', level=3, ncomp=2, keyset='ks0', scale=math.nextafter(2.**40, 0.))
    with create_context(), ir.Location.unknown():
        module, literals = contract.profile.build(ctx, contract.internal_profile(Profile()), port, 10, contract.lift)
        assert module.operation.verify()
        (_, _), schedule, keys, split = _inspect(module, ctx, True)
        assert len(literals) == 359 and len(keys) == 123
        assert [v[0] for v in schedule[split-1:split+1]] == [0, 30]
        assert schedule[-2:] == ((11, scale_bits(2.**50), 2), (10, scale_bits(2.**50), 2))
        block = module.body.operations[0].regions[0].blocks[0]
        steps = [s[0] for s, op in zip(schedule, list(block.operations)[:-1], strict=True)
                 if op.operation.name == 'fhe.rescale_next']
        assert steps[:6] == [2, 1, 0, 29, 28, 27] and steps[-1] == 11
        assert min(steps[6:-1]) == 12


@pytest.mark.skipif(not os.environ.get('HEFRA_Q34_S1'), reason='supply a full native Q34 .s1')
def test_full_rebound_guards(tmp_path):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    from hefra.stage1._native_artifact import _bootstrap_record
    from hefra.stage1._native_bootstrap_plan import PLAN_BINDING
    from hefra.stage1.nonlinear import digest
    from test_keyswitch_plan import _rebind
    source = Path(os.environ['HEFRA_Q34_S1'])
    with pytest.raises(Stage1Error, match='research'):
        verify_rns_artifact(source)
    for attack in ('split', 'scope', 'low', 'suffix', 'pt', 'direction', 'certificate', 'schedule'):
        dest = tmp_path/attack
        # Never write a shared content inode, even in an adversarial test.
        shutil.copytree(source, dest, copy_function=lambda p, q: os.link(p, q) if p.endswith('.bin') else shutil.copyfile(p, q))
        a = verify_rns_artifact(dest, allow_research=True)
        m = a.manifest
        plans = m['bootstrap']['plans']
        site = m['keyswitch']['sites'][38]['requirement']
        with a.module.context, ir.Location.unknown():
            fn = a.module.body.operations[0].operation
            block = fn.regions[0].blocks[0]
            ops = [v.operation for v in block.operations]
            first = next(i for i, op in enumerate(ops) if op.name == 'rns.mod_raise')-16
            assert ops[first].name == 'rns.ct_unpack'
            if attack == 'split':
                plans[0]['pre_steps'] -= 1
            elif attack == 'scope':
                site['scope'] = None
            elif attack == 'direction':
                site['destination_keyset'] = 'ks0'
            elif attack == 'certificate':
                m['conditional_status'] = 'Verified'
            elif attack == 'schedule':
                plans[0]['schedule'][0][0] = 0
            elif attack == 'pt':
                ops[0].attributes['pt_id'] = ir.StringAttr.get('unbound')
                m['pt_blobs'][0]['pt_id'] = 'unbound'
            else:
                escaped = ops[first-1].result if attack == 'low' else ops[first+41].result
                assert escaped.owner.operation.name == 'rns.ct_pack'
                with ir.InsertionPoint(ops[-1]):
                    ir.Operation.create('rns.ct_unpack', operands=[escaped],
                                        results=[v.type for v in ops[first if attack == 'low' else first+42].results])
            m['bootstrap'] = _bootstrap_record(fn, plans)
            a.module.operation.attributes[PLAN_BINDING] = ir.StringAttr.get(digest(plans))
            _rebind(a, m)
        with pytest.raises(Stage1Error):
            verify_rns_artifact(dest, allow_research=True)
