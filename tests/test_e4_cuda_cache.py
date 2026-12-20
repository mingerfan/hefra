"""Static CUBIN key, publication and audit tests. No CUDA device or MLIR needed."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import shutil
import sys

import pytest

from _cuda_fixtures import cubin_fixture
from hefra.stage2 import _cuda_cache as cuda


@pytest.fixture
def sdk(tmp_path):
    root = tmp_path/'SDK with spaces'
    root.mkdir()
    source = root/'rns_dispatch_kernels.cu'
    source.write_text('''#include "rns_u32.h"
extern "C" __global__ void entry(unsigned *out) { *out = VALUE + HEFRA_U32_BITS; }
''')
    (root/'rns_u32.h').write_text('#include "nested.h"\n')
    (root/'nested.h').write_text('''#if __has_include("hefra/Optional.h")
#include "hefra/Optional.h"
#else
#define VALUE 1
#endif
''')
    entry = dict(entry_name='entry', binding_count=1, constant_count=0, binding_access=['RW'],
                 binding_format=['raw_bytes'], binding_min_align=[4], fixed_block_dim=[0, 0, 0],
                 max_dynamic_shared_bytes=0, in_place_pairs=[])
    source.with_suffix('.meta.json').write_text(json.dumps(dict(schema_version=1, source=source.name, kernels=[entry])))
    return root


@pytest.fixture
def toolkit(tmp_path, monkeypatch):
    """Real host preprocessor, structural ELF only. Model nvcc's private PATH."""
    if not shutil.which('c++'):
        pytest.skip('requires a C++ preprocessor')
    for key in ('HEFRA_PTXAS', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS'):
        monkeypatch.delenv(key, raising=False)
    (tmp_path/'fixture').write_bytes(cubin_fixture(80, 7, [('entry', 1)]))
    driver = f'#!{sys.executable}\n' + '''
from pathlib import Path
import subprocess, sys
root = Path(__file__).parent
args = sys.argv[1:]
if '--version' in args:
    print('constant version')
elif '--dryrun' in args:
    for var in ('_HERE_', 'CICC_PATH', 'NVVMIR_LIBRARY_DIR', 'PATH'):
        print(f'#$ {var}={root}', file=sys.stderr)
    print(f'#$ "{sys.executable}" -E', file=sys.stderr)
    tmp = args[args.index('--keep-dir')+1]
    print(f'#$ "$CICC_PATH/cicc" "{tmp}/rns_dispatch_kernels.cpp1.ii"', file=sys.stderr)
    if '--cubin' in args:
        print('#$ ptxas', file=sys.stderr)
else:
    if Path(__file__).name == 'nvcc':
        pp = subprocess.check_output(['c++', '-E', '-x', 'c++',
                                      *(a for a in args if a.endswith('.cu') or a.startswith('-D'))])
        if '-E' in args:
            sys.stdout.buffer.write(pp)
            sys.exit()
        if '--keep-dir' in args:
            (Path(args[args.index('--keep-dir')+1])/'rns_dispatch_kernels.cpp1.ii').write_bytes(pp)
    with (root/'builds').open('a') as log:
        print(Path(__file__).name, file=log)
    Path(args[args.index('-o')+1]).write_bytes((root/'fixture').read_bytes())
'''
    for tool in ('nvcc', 'cicc', 'ptxas', 'override'):
        path = tmp_path/tool
        path.write_text(driver+'#A\n')
        path.chmod(0o755)
    return tmp_path/'nvcc'


def test_header_closure_and_flags(tmp_path, sdk, toolkit, monkeypatch):
    def compile(bits=30):
        return cuda._static_cuda(80, sdk, tmp_path, toolkit, bits)

    expected = compile()
    assert compile() == expected
    assert (tmp_path/'builds').read_text().splitlines() == ['nvcc']
    # Absent -> present, then a same-length comment-only edit (even the
    # preprocessed text is identical). No cached list of headers can suffice.
    include = tmp_path/'includes'
    (include/'hefra').mkdir(parents=True)
    monkeypatch.setenv('CPATH', str(include))
    compile()
    header = include/'hefra/Optional.h'
    header.write_text('#define VALUE 1 // A\n')
    compile()
    header.write_text('#define VALUE 1 // B\n')
    compile()
    (sdk/'hefra').mkdir()
    (sdk/'hefra/Optional.h').write_bytes(header.read_bytes())  # earlier search location
    compile()
    compile(31)
    monkeypatch.setenv('NVCC_APPEND_FLAGS', '-DUNUSED=1')
    compile(31)
    sidecar = sdk/'rns_dispatch_kernels.meta.json'
    sidecar.write_bytes(sidecar.read_bytes()+b'\n')
    compile(31)
    assert len((tmp_path/'builds').read_text().splitlines()) == 8


def test_64k_ntt_image_selection(tmp_path, sdk, toolkit, monkeypatch):
    calls, run = [], cuda.subprocess.run

    def record(cmd, *args, **kwargs):
        if '--cubin' in cmd and '--dryrun' not in cmd:
            calls.append('-DHEFRA_NTT_64K=1' in cmd)
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(cuda.subprocess, 'run', record)
    for sm, bits, expected in [(70, 32, [False, True]), (70, 31, [False]), (80, 32, [False])]:
        (tmp_path/'fixture').write_bytes(cubin_fixture(sm, 7, [('entry', 1)]))
        calls.clear()
        for n in (16384, 65536, 32768, 65536, None):
            cuda._static_cuda(sm, sdk, tmp_path, toolkit, bits, ring_degree=n)
        assert calls == expected


@pytest.mark.parametrize('explicit', [False, True])
def test_tool_identity_even_with_identical_version(tmp_path, sdk, toolkit, monkeypatch, explicit):
    if explicit:
        monkeypatch.setenv('HEFRA_PTXAS', str(tmp_path/'override'))

    def compile():
        return cuda._static_cuda(80, sdk, tmp_path, toolkit, 30)

    expected = compile()
    for name in ('nvcc', 'cicc', 'override' if explicit else 'ptxas'):
        tool = tmp_path/name
        tool.write_bytes(tool.read_bytes().replace(b'#A', b'#B'))
        assert compile() == expected
    assert compile() == expected
    assert (tmp_path/'builds').read_text().splitlines() == (['nvcc', 'override'] if explicit else ['nvcc'])*4
    toolkit.unlink()
    with pytest.raises(FileNotFoundError, match='nvcc'):
        compile()


def test_single_flight_reaudit_and_corruption(tmp_path, sdk, toolkit):
    def compile():
        return cuda._static_cuda(80, sdk, tmp_path, toolkit, 30)

    with ThreadPoolExecutor(max_workers=3) as pool:
        images = list(pool.map(lambda _: compile(), range(3)))
    assert images[0] == images[1] == images[2]
    assert (tmp_path/'builds').read_text().splitlines() == ['nvcc']
    ref, = (tmp_path/'cuda-kernels').glob('*.sha256')
    key, digest, size = ref.read_text().split()
    ref.write_text(f'{"0"*64} {digest} {size}')
    with pytest.raises(ValueError, match='key mismatch'):
        compile()
    bad = cubin_fixture(70, 7, [('entry', 1)])
    digest = sha256(bad).hexdigest()
    blob = ref.parent/'blobs'/(digest+'.bin')
    ref.write_text(f'{key} {digest} {len(bad)}')
    blob.write_bytes(bytes(len(bad)))
    with pytest.raises(ValueError, match='digest'):
        compile()
    blob.write_bytes(bad)
    with pytest.raises(ValueError, match='SM mismatch'):
        compile()  # self-consistent SHA must not skip the real ELF audit


def test_changed_input_and_opaque_driver_do_not_publish(tmp_path, sdk, toolkit, monkeypatch):
    original = toolkit.read_text()
    # A wrapper changing the device input after preprocessing must not put
    # that image under the fingerprint of the originally observed header.
    toolkit.write_text(original.replace('.write_bytes(pp)', '.write_bytes(pp + b"changed")'))
    with pytest.raises(RuntimeError, match='inputs changed'):
        cuda._static_cuda(80, sdk, tmp_path, toolkit, 30)
    assert not list((tmp_path/'cuda-kernels').glob('*.sha256'))
    toolkit.write_text(original.replace("elif '--dryrun' in args:", "elif '--dryrun' in args:\n    sys.exit(1)"))
    monkeypatch.setenv('HEFRA_NVCC', str(toolkit))
    assert cuda._static_cuda(80, sdk, tmp_path, None, 30)[0] == (tmp_path/'fixture').read_bytes()
    assert not list((tmp_path/'cuda-kernels').glob('*.sha256'))


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1' or not shutil.which(os.getenv('HEFRA_NVCC', 'nvcc')),
                    reason='requires offline nvcc')
def test_real_nvcc(tmp_path, sdk, monkeypatch):
    calls, run = [], cuda.subprocess.run

    def counted(cmd, *args, **kwargs):
        if '--dryrun' not in cmd and ('--cubin' in cmd or '--ptx' in cmd):
            calls.append(cmd)
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(cuda.subprocess, 'run', counted)

    def compile():
        return cuda._static_cuda(80, sdk, tmp_path, None, 30)[0]

    before = compile()
    assert compile() == before and len(calls) == 1
    (sdk/'hefra').mkdir()
    (sdk/'hefra/Optional.h').write_text('#define VALUE 11\n')
    after = compile()
    assert before != after and compile() == after and len(calls) == 2
