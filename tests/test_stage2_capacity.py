"""Independent CPU capacity checks: source arithmetic, dispatch sites and bytecode."""
from hashlib import sha256
import os
import struct

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def test_large_cpu_schedule_encoding():
    from hefra.stage2._native_emit import _cpu_images, _dispatch_table
    # Cross both previous HDS1 v1 limits without compiling thousands of kernels.
    count = 16385
    _, ids = _cpu_images(b'\x7fELF', None, count)
    site = (0, 'kernel', (1, 1, 1), (1, 1, 1), 0, [(0, 1, i*8, 8) for i in range(21)])
    table = _dispatch_table([site] * count, 1, ids)
    assert struct.unpack_from('<4sIIIQ', table) == (b'HDS1', 1, 0, count, 1)
    assert 16 << 20 < len(table) <= 64 << 20
    with pytest.raises(ValueError, match='dispatch sites'):
        _cpu_images(b'\x7fELF', None, 262145)


def test_large_cpu_add_chain(tmp_path):
    """Run >15k source ops in one bundle. Fusion can make the VM program tiny."""
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from oracle import ckks
    from test_m0_golden import BUILTINS, U64, _flatten
    from test_stage1_native import SLOTS, _catalog
    ctx, oracle = _catalog()
    count = 16384

    @fhe_func(logN=3, input_bounds={'x': (-.5, .5)})
    def chain(x: fhe.Ciphertext):
        y = x
        for _ in range(count):
            y = y + x
        return y

    artifact = compile_stage1(chain, tmp_path/'chain.s1', context=ctx)
    assert artifact.manifest['numerical_status'] == 'Verified'
    path = compile_stage2_cpu(artifact, tmp_path/'chain.hefra')
    basis = oracle.basis_at_level[-1]
    scale = ctx.ladder(Profile().bottom_scale)[-1]
    x = ckks.encrypt(SLOTS, basis, scale, ckks.keygen(oracle, 17), oracle, 23)
    out, _, stats = run_cpu_bundle(path, _flatten(x.components), bundle_sha256=sha256(path.read_bytes()).digest(),
                                   allowlist=BUILTINS, residue_format=U64)
    expected = [w * (count+1) % q for p in x.components for q, limb in zip(basis, p.limbs, strict=True) for w in limb]
    assert out == expected
    assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
