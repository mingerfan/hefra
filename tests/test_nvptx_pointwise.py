"""S2c-1: native Flow -> NVVM -> PTX, offline ELF ABI and real session execution."""

from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess

import pytest

# Distinct primes congruent to 1 mod 8192. Use stable prime IDs, not
# positions or moduli, and a reordered, non-prefix projection.
PRIMES = {4: (2147377153, 536690689, 536641537, 536616961),
          8: (1152921504606830593, 1152921504606748673, 1152921504606683137, 1152921504606601217)}
# Only the middle limb crosses 2**31 here; map_* drop it.
MIXED_U32 = (PRIMES[4][0], 2147565569, *PRIMES[4][2:])
FULL_U32 = (4267442177, 4266393601, 4265476097, 4294828033)


def _module(n=256, qs=PRIMES[8]):
    from hefra import mlir
    maps = []
    for domain in ('ntt', 'coeff'):
        maps.append(f'''flow.executable @map_{domain} {{
          flow.executable_export @entry
          func.func @entry(%x: !{domain}, %y: !{domain}) -> !out_{domain} {{
            %s = rns.poly_sub %x, %y : (!{domain}, !{domain}) -> !{domain}
            %d = rns.drop_limbs %s {{target_basis=#rns.basis<ids=[33,11]>}} : (!{domain}) -> !out_{domain}
            %r = rns.automorphism %d {{galois_elt=5}} : (!out_{domain}) -> !out_{domain}
            %v = rns.poly_add %d, %r : (!out_{domain}, !out_{domain}) -> !out_{domain}
            return %v : !out_{domain}
          }} }}''')
    aliases = '\n'.join(f'!{prefix}{dom} = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[{ids}]>, domain={dom}>'
                        for prefix, ids in [('', '11,22,33'), ('out_', '33,11')] for dom in ('ntt', 'coeff'))
    ctx = (f'ring={{N={n}}}, working_prime_universe=[' + ','.join(
        f'{{id={i}, value={q}}}' for i, q in zip((11, 22, 33), qs[:3])) + f'], ordered_P=[{qs[3]}]')
    # Today's fusion pass outlines arithmetic, not reindex operations. Include
    # its actual boxed entry alongside explicit unboxed reindex executables.
    module = mlir.ir.Module.parse(aliases + f'\nmodule attributes {{rns.crypto_context={{{ctx}}}}} {{\n'
                                  + '\n'.join(maps) + '''
      func.func @host(%x: !ntt, %y: !ntt) -> !ntt {
        %s = rns.poly_add %x, %y : (!ntt, !ntt) -> !ntt
        %p = rns.poly_mul %s, %y : (!ntt, !ntt) -> !ntt
        %d = rns.poly_sub %p, %x : (!ntt, !ntt) -> !ntt
        %m = rns.poly_madd %d, %x, %y : (!ntt, !ntt, !ntt) -> !ntt
        %z = rns.poly_neg %m : (!ntt) -> !ntt
        return %z : !ntt
      } }''')
    mlir.passmanager.PassManager.parse('builtin.module(hefra-flow-fuse-pointwise)').run(module.operation)
    assert module.operation.verify()
    return module


def _entries(module):
    return [op.attributes['sym_name'].value for op in module.body.operations if op.operation.name == 'flow.executable']


native = pytest.mark.skipif(
    os.environ.get('HEFRA_TEST_NATIVE') != '1' and os.environ.get('HEFRA_PROFILE') != 'aot-cuda',
    reason='requires native MLIR bindings',
)
cuda_codegen = pytest.mark.skipif(
    os.environ.get('HEFRA_PROFILE') != 'aot-cuda',
    reason='requires aot-cuda compiler',
)


@native
def test_profile_gate():
    from hefra import mlir
    assert isinstance(mlir.has_nvptx_codegen(), bool)
    with mlir.create_context():
        module = _module()
        assert set(_entries(module)) == {'map_coeff', 'map_ntt', 'pointwise'}
        if not mlir.has_nvptx_codegen():
            with pytest.raises(RuntimeError, match='NVPTX codegen requires HEFRA_PROFILE=aot-cuda'):
                mlir.compile_flow_pointwise_ptx(module, 80, 8)


@cuda_codegen
@pytest.mark.parametrize('width', [4, 8])
@pytest.mark.parametrize('n', [256, 4096])
@pytest.mark.parametrize('sm', [70, 80])
def test_ptx(n, width, sm):
    from hefra import mlir
    assert mlir.has_nvptx_codegen()

    with mlir.create_context():
        module = _module(n, PRIMES[width])
        ptx, kernels = mlir.compile_flow_pointwise_ptx(module, sm, width)
        names = _entries(module)
        assert [k['entry_name'] for k in kernels] == names
        assert re.search(rf'(?m)^\s*\.target sm_{sm}\b', ptx)
        version = '7.0' if sm == 70 else '7.5'
        assert re.search(rf'(?m)^\s*\.version {re.escape(version)}\b', ptx)
        assert '__udivti3' not in ptx and 'div.u128' not in ptx
        for name in names:
            params = re.search(rf'\.visible\s+\.entry\s+{name}\s*\(([^)]*)\)', ptx).group(1)
            assert len(re.findall(r'\.param\s+\.u64\b', params)) == 3
        fmt = 1 if width == 4 else 2
        assert kernels == [dict(entry_name=name, binding_count=3, constant_count=0, binding_access=[0, 0, 1],
                                binding_format=[fmt]*3, binding_min_align=[width]*3, fixed_block_dim=[256, 1, 1],
                                max_dynamic_shared_bytes=0, in_place_pairs=[]) for name in names]


@cuda_codegen
def test_ptx_u32_output_basis_specialization():
    from hefra import mlir

    def bodies(qs):
        ptx, _ = mlir.compile_flow_pointwise_ptx(_module(qs=qs), 80, 4)
        # Compare code without the .const tables or assuming specific opcodes.
        return dict(re.findall(r'(?ms)\.entry\s+(\w+)[^{]*\{(.*?)^\s*\}', ptx))

    with mlir.create_context():
        fast, mixed, full = map(bodies, (PRIMES[4], MIXED_U32, FULL_U32))
        assert fast['pointwise'] != mixed['pointwise']
        assert fast['map_ntt'] == mixed['map_ntt'] != full['map_ntt']


@cuda_codegen
@pytest.mark.parametrize(('width', 'too_large'), [(4, 4294991873), (8, 1152921504606904321)])
def test_ptx_prime_width_limit(width, too_large):
    from hefra import mlir
    with mlir.create_context():
        # An otherwise valid NTT prime in ordered_P must still fit the word.
        m = _module(qs=(*PRIMES[width][:3], too_large))
        with pytest.raises(RuntimeError, match='prime'):
            mlir.compile_flow_pointwise_ptx(m, 80, width)


@cuda_codegen
def test_ptx_selected_entries_preserve_host_module():
    from hefra import mlir
    with mlir.create_context():
        module = _module()
        # Reserve all selected symbols before emitting pointwise's tables.
        reserved = '__hefra_table_0'
        exe = next(op for op in module.body.operations if op.operation.name == 'flow.executable'
                   and op.attributes['sym_name'].value == 'map_ntt')
        exe.attributes['sym_name'] = mlir.ir.StringAttr.get(reserved)
        original = str(module)
        names = ['pointwise', reserved]
        ptx, kernels = mlir.compile_flow_pointwise_ptx(module, 80, 8, names)
        assert [k['entry_name'] for k in kernels] == names
        assert set(re.findall(r'(?m)^\s*\.visible\s+\.entry\s+(\w+)', ptx)) == set(names)
        assert str(module) == original
        assert module.operation.verify()


@pytest.fixture(scope='module')
def ptxas():
    assembler = os.environ.get('HEFRA_PTXAS') or shutil.which('ptxas')
    if assembler is None:
        fallback = Path('/usr/local/cuda/bin/ptxas')
        if not fallback.is_file():
            pytest.skip('no ptxas for CUBIN assembly')
        assembler = str(fallback)
    return assembler


@pytest.fixture(scope='module')
def ptxas_arches(ptxas):
    # Older ptxas versions may not have --list-arch. In that case let assembly
    # report any error; only skip known unsupported targets (e.g. SM70 on CUDA 13).
    result = subprocess.run([ptxas, '--list-arch'], capture_output=True, text=True)
    return set(re.findall(r'(?m)^\s*(?:sm_)?(\d+)\s*$', result.stdout)) if result.returncode == 0 else set()


@cuda_codegen
@pytest.mark.parametrize('width', [4, 8])
@pytest.mark.parametrize('n', [256, 4096])
@pytest.mark.parametrize('sm', [70, 80])
def test_cubin(tmp_path, ptxas, ptxas_arches, n, width, sm):
    if ptxas_arches and str(sm) not in ptxas_arches:
        pytest.skip(f'ptxas does not support sm_{sm}')
    from hefra import mlir
    from hefra._native.cuda_image import audit_cuda_cubin

    with mlir.create_context():
        module = _module(n, PRIMES[width])
        _, kernels = mlir.compile_flow_pointwise_ptx(module, sm, width)
        image, selected = mlir.compile_flow_pointwise_cubin(
            module, sm, width, entry_names=_entries(module)[::-1], ptxas=ptxas)
        assert selected == kernels[::-1]
        file = tmp_path / 'fused.cubin'
        file.write_bytes(image)
        (tmp_path / 'fused.meta.json').write_text(json.dumps(dict(schema_version=1, source='fused.cu', kernels=[
            dict(k, binding_access=['RO', 'RO', 'RW'], binding_format=[f'canonical_u{8*width}_le']*3)
            for k in selected])))
        assert audit_cuda_cubin(file, sm) == []


@cuda_codegen
@pytest.mark.parametrize(('sm', 'version'), [(89, '7.8'), (90, '7.8'), (120, '8.7')])
def test_architecture_isa_floor(sm, version):
    from hefra import mlir
    # PTX 7.5 alone is fatal in the LLVM backend for these SMs. Do not
    # require an assembler that supports Blackwell on older build hosts.
    with mlir.create_context():
        ptx, _ = mlir.compile_flow_pointwise_ptx(_module(), sm, 8, ['pointwise'])
        assert f'.version {version}' in ptx and f'.target sm_{sm}' in ptx


@cuda_codegen
def test_fail_closed():
    from hefra import mlir
    with mlir.create_context():
        m = _module()
        for kwargs, match in ((dict(entry_names=['absent']), 'missing'), (dict(entry_names=['pointwise']*2), 'duplicate'),
                              (dict(word_bytes=4), 'prime'), (dict(sm=79), 'CPU'), (dict(sm=60), 'sm')):
            with pytest.raises(RuntimeError, match=match):
                mlir.compile_flow_pointwise_ptx(m, **(dict(sm=80, word_bytes=8) | kwargs))
        attrs = m.operation.attributes
        original = attrs['rns.crypto_context']
        for field, value, match in [('ring', '{N=3}', 'power of two'), ('ordered_P', '[2]', 'prime'),
                                    ('ordered_P', '[15]', 'prime')]:
            fields = {a.name: a.attr for a in original}
            fields[field] = mlir.ir.Attribute.parse(value)
            attrs['rns.crypto_context'] = mlir.ir.DictAttr.get(fields)
            with pytest.raises(RuntimeError, match=match):
                mlir.compile_flow_pointwise_ptx(m, 80, 8)
        attrs['rns.crypto_context'] = original
        with mlir.ir.Location.unknown():
            exe = next(op for op in m.body.operations if op.attributes['sym_name'].value == 'map_coeff')
            fn = next(op for op in exe.regions[0].blocks[0].operations if op.operation.name == 'func.func')
            block = fn.regions[0].blocks[0]
            with mlir.ir.InsertionPoint(block.operations[0]):
                src = block.arguments[0]
                dest = mlir.ir.Type.parse(str(src.type).replace('coeff', 'ntt'))
                mlir.ir.Operation.create('rns.ntt', results=[dest], operands=[src])  # dead, still forbidden
        assert m.operation.verify()
        with pytest.raises(RuntimeError, match=r'unsupported.*rns\.ntt'):
            mlir.compile_flow_pointwise_ptx(m, 80, 8)
        _, kernels = mlir.compile_flow_pointwise_ptx(m, 80, 8, ['pointwise'])
        assert [k['entry_name'] for k in kernels] == ['pointwise']


@pytest.fixture(scope='module')
def gpu_runtime(tmp_path_factory):
    from test_cuda_extension import _cuda_uuid, _session_library

    try:
        driver = ct.CDLL('libcuda.so.1')
    except OSError:
        pytest.skip('no CUDA driver for real session execution')
    if driver.cuInit(0):
        pytest.skip('no visible CUDA device')
    count = ct.c_int()
    assert driver.cuDeviceGetCount(ct.byref(count)) == 0
    if not count.value:
        pytest.skip('no visible CUDA device')
    dev, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
    assert driver.cuDeviceGet(ct.byref(dev), 0) == 0
    assert driver.cuDeviceGetAttribute(ct.byref(major), 75, dev) == 0
    assert driver.cuDeviceGetAttribute(ct.byref(minor), 76, dev) == 0
    sm = major.value * 10 + minor.value
    path = os.environ.get('HEFRA_RUNTIME_LIB') or os.environ.get('HEFRA_CUDA_RUNTIME_LIB')
    if not path:
        build = tmp_path_factory.mktemp('standalone')
        subprocess.run(['cmake', '-S', Path(__file__).resolve().parents[1] / 'runtime', '-B', build, '-G', 'Ninja',
                        '-DBUILD_TESTING=OFF', '-DHEFRA_ENABLE_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={sm}-real'],
                       check=True)
        subprocess.run(['cmake', '--build', build, '--parallel', os.environ.get('HEFRA_JOBS', '4')], check=True)
        path = build / 'libhefra_runtime.so'
    return _session_library(path), sm, _cuda_uuid(sm)


def _bundle(image, k, sm, width, n, rows):
    """One HDS1 v2 site, no native deployment pointers. Upload two source
    views; use a third host argument ONLY as the correctly shaped download template."""
    from hefra._native.ffi import serialize_sections

    name = k['entry_name'].encode('ascii')
    name = bytes([len(name)]) + name
    b = k['binding_count']
    hck = (struct.pack('<4s5I8I', b'HCK1', 1, 0, sm, 0, 1, b, k['constant_count'], *k['fixed_block_dim'],
                       k['max_dynamic_shared_bytes'], len(k['in_place_pairs']), 0)
           + bytes(k['binding_access']) + bytes(k['binding_format']) + struct.pack('<3I', *k['binding_min_align']) + name)
    lens = [3*n*width, 3*n*width, rows*n*width]
    offsets = [0, lens[0], sum(lens[:2])]
    # Deliberately over-dispatch in both dimensions: excess CTAs must exit
    # before touching any binding or modulus/permutation table.
    hds = (struct.pack('<4sIIIQ14I', b'HDS1', 2, 0, 1, 0, 6, 0, 0, 0, (n+255)//256+1, rows+1, 1,
                       *k['fixed_block_dim'], 0, 0, b, 0)
           + b''.join(struct.pack('<IIQQQQII', 0, fmt, off, sz, sz, 0, 0, 0)
                      for fmt, off, sz in zip(k['binding_format'], offsets, lens, strict=True)) + name)
    allow = ('hal.upload', 'hal.dispatch', 'hal.download_like')
    imports = bytearray(b'HIM1\x03')
    dtype = 7 if width == 4 else 2
    for op, ni, nr, nret, length in zip(allow, [2, 1, 2], [1, 0, 1], [0, 0, 1], lens, strict=True):
        imports += (bytes([len(op)]) + op.encode() + bytes([ni, nr, 0, nret]) + bytes([8])*(nr+nret)
                    + struct.pack('<BBq', dtype, 1, length//width)*(nr+nret))
    body = b''.join(struct.pack('<BBq', 1, i, off) for i, off in enumerate(offsets))
    body += bytes([15, 0, 0, 0, 0, 15, 0, 0, 1, 1, 15, 1, 0, 15, 2, 0, 2, 2, 3, 16, 3])
    code = b'HVM1' + bytes([1, 255, 0, 0, 1, 3, 4, 0, 3, 0, 1] + [8]*8) + struct.pack('<I', len(body)) + body
    common = dict(version=1, feature_bits=str(int(width == 4)), residue_format=f'canonical_u{width*8}_le')
    plan = dict(common, numerical_status='Unknown', exec_meta_ids=[6], vm_code_id=3, imports_id=4, dispatch_table_id=10,
                resources=dict(device_kind='cuda', target_sm=sm, queue_count=1, event_capacity=16, arena_alignment=256,
                               arena_bytes=str(sum(lens)), workspace_bytes='0', staging_chunks=0, staging_chunk_bytes='0'))

    def wire(obj):
        return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()

    return serialize_sections([(1, 1, struct.pack('<I', 2)), (2, 2, wire(plan)), (3, 3, code), (4, 4, bytes(imports)),
                               (5, 10, hds), (5, 11, hck), (6, 6, wire(dict(common, image_id=7, cuda_meta_id=11))),
                               (8, 7, image)]), allow


def _oracle(name, xs, ys, qs, n):
    if name == 'pointwise':
        return [(-((((x+y)*y-x)*x)+y)) % q for i, q in enumerate(qs)
                for x, y in zip(xs[i*n:(i+1)*n], ys[i*n:(i+1)*n], strict=True)]
    out = []
    for i in (2, 0):
        q = qs[i]
        s = [(x-y) % q for x, y in zip(xs[i*n:(i+1)*n], ys[i*n:(i+1)*n], strict=True)]
        r = [None]*n
        bits = n.bit_length()-1
        g_inv = pow(5, -1, 2*n)

        def rev(x):
            return int(f'{x:0{bits}b}'[::-1], 2)

        # Independent scatter oracle (device computes a gather).
        for j, v in enumerate(s):
            if name == 'map_coeff':
                e = (5*j) % (2*n)
                r[e % n] = v if e < n else -v
            else:
                e = ((2*rev(j)+1)*g_inv) % (2*n)
                r[rev(e//2)] = v
        out.extend((a+b) % q for a, b in zip(s, r, strict=True))
    return out


@cuda_codegen
@pytest.mark.parametrize(('width', 'primes'), [
    pytest.param(4, PRIMES[4], id='u32-fast'),
    pytest.param(4, MIXED_U32, id='u32-mixed'),
    pytest.param(4, FULL_U32, id='u32-full'),
    pytest.param(8, PRIMES[8], id='u64'),
])
@pytest.mark.parametrize('n', [256, 4096])
def test_session_bit_exact(gpu_runtime, ptxas, width, primes, n):
    from hefra import mlir
    from hefra._native import ffi as rt
    from test_cuda_extension import PlanDeployment

    lib, sm, uuid = gpu_runtime
    qs = primes[:3]
    rng = random.Random(0xA800)
    dtype, code = (7, 'I') if width == 4 else (2, 'Q')
    # At q=4267442177, (q-1, q-1) carries in add, madd and the first
    # Montgomery step; (1, q//2) carries in the second Montgomery step.
    xs, ys = ([v for q in qs for v in [*corners(q), *(rng.randrange(q) for _ in range(n-4))]]
              for corners in (lambda q: (0, 1, q-1, 1), lambda q: (q-1, 1, q-1, q//2)))
    with mlir.create_context():
        m = _module(n, primes)
        image, kernels = mlir.compile_flow_pointwise_cubin(m, sm, width, ptxas=ptxas)
    for k in kernels:
        expected = _oracle(k['entry_name'], xs, ys, qs, n)
        bundle, allow = _bundle(image, k, sm, width, n, len(expected)//n)
        deploy = PlanDeployment(plan=2, uuid=uuid)  # identity only, no executable metadata
        options = rt._options(sha256(bundle).digest(), allow)
        options.enabled_features = int(width == 4)
        options.deployment_count, options.deployments = 1, ct.cast(ct.pointer(deploy), ct.c_void_p)
        with rt._session(lib, bundle, options) as session:
            inputs, result = (rt._Handle*3)(), (rt._Handle*1)()
            try:
                for i, data in enumerate((xs, ys, [0]*len(expected))):
                    view = rt._View()
                    words = array(code, data)
                    inputs[i] = lib.hefra_vm_alloc_host_view(dtype, 1, ct.byref(rt._I64(len(words))), ct.byref(view))
                    assert inputs[i] and view.is_writable and view.byte_length == width*len(words)
                    ct.memmove(view.data, words.buffer_info()[0], view.byte_length)
                args = rt._Args(ref_args=inputs, num_ref_args=3, ref_rets=result, num_ref_rets=1)
                rt._check(lib.hefra_session_invoke(session, 0, ct.byref(args)), 'invoke')
                assert rt._read_result(lib, result[0], dtype, code, len(expected)) == expected
            finally:
                for ref in (*result, *inputs):
                    if ref:
                        lib.hefra_vm_ref_release(ref)
            stats = rt.HefraSessionStats()
            rt._check(lib.hefra_session_close(session), 'close')
            rt._check(lib.hefra_session_inspect(session, ct.byref(stats)), 'inspect')
            assert stats.dispatch_submissions == stats.invocations_completed == 1
            assert stats.live_allocations == 0
