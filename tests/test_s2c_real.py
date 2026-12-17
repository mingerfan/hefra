"""Explicit Re(x) contracts must never stand in for CKKS complex identity."""
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from test_bootstrap_strategy import DENSE, _options
from test_keyswitch_plan import _rebind
from test_s2c_first import _proposal

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _ctx(count=11):
    from hefra.stage1 import CryptoContext
    # Frozen public primes, independent of the L2 pass and its context helper.
    q = (4255252481, 4255645697, 4258922497, 4260364289, 4261675009, 4264427521, 4265476097, 4266393601,
         4215144449, 4216455169, 4216717313, 4217241601, 4221566977, 4222222337, 4224188417, 4224581633,
         4230086657, 4231004161, 4233756673, 4237557761, 4238737409, 270794753, 272760833, 4235591681,
         2135162881, 4272291841, 4272685057, 1040056321, 2135818241, 4273340417, 2142502913, 4274126849,
         4276092929, 2144468993, 2146041857, 2146959361, 4277403649, 4279369729, 2147352577, 4280025089,
         4280156161, 4281204737, 1038745601)
    p = (4293918721, 4291952641, 4289462273, 4288806913, 4286709761, 4286054401, 4284874753, 4284088321,
         4283301889, 4271505409, 4271374337, 4269015041)
    levels = tuple(q[:j] for j in range(2, 44) if j not in (3, 40))
    return CryptoContext(65536, q, p[:count], levels, tuple(q[i:i+11] for i in range(0, 43, 11)), catalog='rational')


def test_real_projection_is_a_source_requirement(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, compile_stage1
    from hefra.stage1._native_bootstrap_plan import BootstrapTrial

    @fhe_func(logN=3, input_bounds={'x': .5})
    def real(x: fhe.Ciphertext):
        return fhe.bootstrap(x, real_projection=True)

    with pytest.raises(TypeError, match='real_projection'):
        fhe.bootstrap(None, real_projection=1)
    with pytest.raises(PlanningUnsat, match='real_projection'):
        compile_stage1(real, tmp_path/'wrong', **_options(DENSE))
    # Even an authorized projection candidate must abstain on the ordinary op.
    real_contract = _proposal('s2c_q43_real_k12').contract(_ctx())
    with pytest.raises(PlanningUnsat, match='real_projection'):
        BootstrapTrial(real_contract, ()).emit(None, None, 21)
    with pytest.raises(PlanningUnsat, match='catalogue'):
        _proposal('s2c_q43_real_k17').contract(_ctx(10))
    with pytest.raises(PlanningUnsat, match='catalogue'):
        _proposal().contract(_ctx())
    with pytest.raises(PlanningUnsat, match='catalogue'):
        _proposal('s2c_q43_real_k12').contract(replace(_ctx(), security_profile='test-only-ternary'))


@pytest.mark.parametrize('p,k,degree,switches', [(11, 12, 22, 96), (12, 17, 30, 100)])
def test_real_ladder_and_unclipped_carries(p, k, degree, switches):
    from hefra.mlir import ir, create_context
    from hefra.stage1 import PlanningUnsat, Profile, scale_bits
    from hefra.stage1._native_bootstrap_plan import _inspect
    from hefra.stage1._native_s2c_first import _series
    ctx = _ctx(p)
    ctx.security_check()
    contract = _proposal(f's2c_q43_real_k{k}').contract(ctx)
    assert contract.real_projection and contract.max_target == 21 and contract.profile.degree == degree
    assert contract.profile.k == k and contract.profile.recovery == 32
    port = dict(ctx='ctx0', kind='fhe.ct', level=3, ncomp=2, keyset='ks0', scale=math.nextafter(2.**40, 0.))
    with pytest.raises(PlanningUnsat, match='target'):
        contract.profile.check(ctx, port, 22, contract.lift)
    with create_context(), ir.Location.unknown():
        module, literals = contract.profile.build(ctx, contract.internal_profile(Profile()), port, 20, contract.lift)
        assert module.operation.verify()
        (_, _), schedule, keys, boundary = _inspect(module, ctx, True)
        assert len(keys) == switches and len(literals) == (349 if k == 12 else 357)
        assert [v[0] for v in schedule[boundary-1:boundary+1]] == [0, 39]
        assert [level for kind, _, level in keys if kind == 'conj'] == [36, 22]
        assert schedule[-2:] == ((21, scale_bits(2.**40), 2), (20, scale_bits(2.**40), 2))
    # Evaluate the actual coefficients by Clenshaw, independently of the HE tree.
    a = _series(k, 32, degree)
    assert a[degree] and not any(a[degree+1:])
    x = np.linspace(-.5, .5, 1025)
    carries = np.arange(-16, 17)[:, None]
    t = (carries+x/32)/k
    e = abs(2*(np.polynomial.chebyshev.chebval(t, a)**8).imag-x)
    assert e[abs(t) <= 1].max() < 1e-3
    if k == 12:
        assert e[abs(carries[:, 0]) == 13].max() > .02 and e.max() > 1e5
    else:
        assert abs(t).max() < 1 and e.max() < 1e-3


@pytest.mark.skipif(not os.environ.get('HEFRA_Q43_S1'), reason='supply a complete Q43 single-site artifact')
def test_rebound_projection_wiring(tmp_path):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    from hefra.stage1._native_artifact import _bootstrap_record
    from hefra.stage1._native_bootstrap_plan import PLAN_BINDING
    from hefra.stage1.nonlinear import digest
    source = Path(os.environ['HEFRA_Q43_S1'])
    with pytest.raises(Stage1Error, match='research'):
        verify_rns_artifact(source)
    for attack in ('identity', 'split', 'terminal', 'unit', 'branch', 'rescale'):
        dest = tmp_path/attack
        shutil.copytree(source, dest, copy_function=lambda p, q: os.link(p, q) if p.endswith('.bin') else shutil.copyfile(p, q))
        a = verify_rns_artifact(dest, allow_research=True)
        m = a.manifest
        plans = m['bootstrap']['plans']
        with a.module.context, ir.Location.unknown():
            fn = a.module.body.operations[0].operation
            ops = [v.operation for v in fn.regions[0].blocks[0].operations]
            packs = [op for op in ops if op.name == 'rns.ct_pack']
            proj = [i+1 for i, op in enumerate(packs) if op.operands[0].owner.operation.name == 'rns.automorphism'
                    and op.operands[0].owner.attributes['galois_elt'].value == 131071]
            assert len(proj) == 2
            split, terminal = (packs[i] for i in proj)
            if attack == 'identity':
                del plans[0]['real_projection']
            elif attack in ('split', 'terminal'):
                op = (split if attack == 'split' else terminal).operands[0].owner.operation
                op.operands[1] = op.operands[0]
            elif attack == 'branch':
                op = packs[proj[0]+1].operands[0].owner.operation
                op.operands[0] = packs[proj[0]-2].operands[0]
            elif attack == 'unit':
                mul = packs[-2].operands[0].owner.operation
                mul.operands[1] = mul.operands[0]
            else:
                inv = packs[-1].operands[0].owner.operands[0].owner.operands[0].owner.operation
                assert inv.name == 'rns.intt'
                inv.operands[0] = terminal.operands[0]
            assert a.module.operation.verify()
            m['bootstrap'] = _bootstrap_record(fn, plans)
            a.module.operation.attributes[PLAN_BINDING] = ir.StringAttr.get(digest(plans))
            _rebind(a, m)
        with pytest.raises(Stage1Error, match='projection|recovery|rescale component provenance'):
            verify_rns_artifact(dest, allow_research=True)
