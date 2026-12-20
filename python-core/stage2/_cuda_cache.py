"""Trusted local cache for the static dispatch image. No CUDA driver required."""
import fcntl
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import shlex
import shutil
from string import Template
import subprocess
from tempfile import TemporaryDirectory

from .._native import cuda_image
from ..cache import ContentStore, _open_regular, _regular, canonical_json

_FORMATS = ('raw_bytes', 'canonical_u32_le', 'canonical_u64_le', 'i64_le', 'f64_le', 'f32_le')
# Only this frozen environment is used by the probes and both compilation steps.
_TOOL_ENV = ('PATH', 'HOME', 'TMPDIR', 'LD_LIBRARY_PATH', 'LIBRARY_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX',
             'CUDA_HOME', 'CUDA_PATH', 'NVCC_CCBIN', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS',
             'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'SOURCE_DATE_EPOCH')


def _identity(path):
    resolved = path.resolve(strict=True)
    with resolved.open('rb') as stream:
        return str(resolved), file_digest(stream, 'sha256').hexdigest()


def _toolchain(trace, explicit):
    """Resolve the driver-selected tools, not an assumed sibling or the caller's PATH.

    Inspect only; never execute commands parsed from nvcc --dryrun. Unknown
    pipelines (including opaque wrappers) are still compilable, but not reusable.
    """
    variables, tools = {}, []
    for line in trace.splitlines():
        if not line.startswith('#$ '):
            continue
        command = line[3:].strip()
        if re.match(r'^\w+=', command):
            name, value = command.split('=', 1)
            variables[name] = value
        elif command:
            prog, *args = shlex.split(command)
            path = shutil.which(Template(prog).substitute(variables), path=variables['PATH'])
            if not path:
                return None
            tools.append(Path(path))
            if tools[-1].name == 'cicc':
                preprocessed, = (Path(a) for a in args if a.endswith('.ii'))
    names = [p.name for p in tools]
    if names.count('cicc') != 1 or names.count('ptxas') != int(not explicit):
        return None
    # Include the actual driver behind a launcher and the device bitcode
    # consumed by cicc, which is not part of the preprocessor's include graph.
    here = Path(variables['_HERE_'])
    tools.extend(p for p in (here/'nvcc', here/'nvcc.profile') if p.is_file())
    tools.extend(sorted(Path(variables['NVVMIR_LIBRARY_DIR']).glob('*.bc')))
    return tools, preprocessed


def _fingerprint(commands, source, sidecar, tmp, env):
    versions = [subprocess.check_output([cmd[0], '--version'], env=env) for cmd in commands]
    # A response file forwarded to a downstream tool is not necessarily
    # expanded in the driver's trace. Never key only on its pathname.
    if any(re.search(r'--options-file|-optf|@', env.get(k, '')) for k in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS')):
        return None
    compiler, _, *args = commands[0]
    # Re-preprocess on every lookup. This sees newly present __has_include
    # files, shadowing, CUDA/system includes, macro expansion and include order.
    # Also hash the raw files named by the device preprocessor's enter markers.
    pp = subprocess.run([compiler, '-E', *args[:args.index('-o')]], env=env, capture_output=True)
    if pp.returncode:
        return None
    headers = {Path(os.fsdecode(p)) for p in re.findall(rb'^# \d+ "([^"\n]+)" 1\b', pp.stdout, re.M)
               if not p.startswith(b'<')}
    if not headers:
        return None
    plan = subprocess.run([*commands[0], '--dryrun'], env=env, capture_output=True)
    if plan.returncode:
        return None
    try:
        trace = os.fsdecode(plan.stderr)
        chain = _toolchain(trace, len(commands) == 2)
        if chain is None or chain[1].parent != tmp:
            return None
        tools, preprocessed = chain
        files = sorted({source, *headers, *tools, *(Path(cmd[0]) for cmd in commands)})
        identities = [_identity(p) for p in files]
    except (KeyError, ValueError, OSError):
        return None  # Unrecognized dry-run format or incomplete dependency evidence.
    # --keep gives intermediates stable names and lets us compare the exact
    # bytes consumed by cicc before publishing. Only the private dir varies.
    argv = [[arg.replace(str(tmp), '$TMP') for arg in cmd] for cmd in commands]
    expansion = sha256(pp.stdout).hexdigest()
    key = sha256(canonical_json(['hefra:static-cubin:v2:dispatch-v1:hck1:audit-v1', _FORMATS, argv, env,
                                 trace.replace(str(tmp), '$TMP'), [sha256(v).hexdigest() for v in versions],
                                 identities, expansion, sha256(sidecar.read_bytes()).hexdigest()])).hexdigest()
    return key, expansion, preprocessed


def _cached_image(cache, output, fingerprint, build, audit):
    proof = fingerprint()
    if proof is None:
        build(False)
        audit()
        return output.read_bytes()
    key, expansion, preprocessed = proof
    store = ContentStore(cache/'blobs')
    ref = cache/(key+'.sha256')
    # Single flight per key. A hard-link commit never overwrites another
    # writer's index, and only follows validation of the actual CAS bytes.
    lock = os.open(cache/(key+'.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if fingerprint() != proof:
                raise RuntimeError('static CUDA inputs changed while waiting for cache')
        if ref.exists() or ref.is_symlink():
            with _open_regular(ref, _regular(ref).st_size) as f:
                match = re.fullmatch(rb'([0-9a-f]{64}) ([0-9a-f]{64}) ([1-9][0-9]{0,18})', f.read(160))
            if not match or match[1].decode('ascii') != key:
                raise ValueError('invalid cached CUDA image reference or key mismatch')
            image = store.read_bytes(match[2].decode('ascii'), int(match[3]))
            output.write_bytes(image)
            audit()
            return image
        build(True)
        if fingerprint() != proof or _identity(preprocessed)[1] != expansion:
            raise RuntimeError('static CUDA inputs changed during compilation')
        audit()
        image = output.read_bytes()
        digest = store.put_bytes(image)
        store.read_bytes(digest, len(image))  # put_bytes may have found a same-size existing blob.
        store.sync()
        pointer = output.parent/'ref'
        with pointer.open('xb') as f:
            f.write(f'{key} {digest} {len(image)}'.encode('ascii'))
            f.flush()
            os.fsync(f.fileno())
        os.link(pointer, ref)
        return image
    finally:
        os.close(lock)


def _static_cuda(sm, kernel_dir, cache_dir, nvcc, u32_bits, *, ring_degree=None):
    """Build only checked-in device source. Audit the exact snapshot on hits and misses."""
    settings = os.environ.copy()
    env = {k: settings[k] for k in _TOOL_ENV if k in settings}
    root = Path(kernel_dir or settings.get('HEFRA_CUDA_KERNEL_DIR') or
                Path(__file__).resolve().parents[2] / 'runtime/cuda')
    source = root / 'rns_dispatch_kernels.cu'
    if not source.is_file():
        raise FileNotFoundError('provide kernel_dir or HEFRA_CUDA_KERNEL_DIR pointing to the static runtime/cuda SDK')
    meta = source.with_suffix('.meta.json')
    if not meta.is_file():
        raise ValueError(f'missing or non-regular CUDA sidecar: {meta}')
    compiler = shutil.which(nvcc or settings.get('HEFRA_NVCC', 'nvcc'), path=env.get('PATH'))
    if compiler is None:
        raise FileNotFoundError('offline CUDA compilation requires nvcc (or HEFRA_NVCC)')
    args = ['--cubin', f'-arch=sm_{sm}', '-O3']
    # An explicit assembler permits a 12.2 front-end with a ptxas emitting
    # correct ELF section links. Never patch tool output or weaken the audit.
    assembler = settings.get('HEFRA_PTXAS')
    if assembler:
        assembler = shutil.which(assembler, path=env.get('PATH'))
        if not assembler:
            raise FileNotFoundError('HEFRA_PTXAS assembler not found')
        args = ['--ptx', f'-arch=compute_{sm}', '-O3']
    if (root/'rns_u32.h').is_file():
        if u32_bits is not None:
            args.append(f'-DHEFRA_U32_BITS={u32_bits}')
            # Keep the large NTT branch out of smaller models' register
            # allocation. Only enable on measured targets; argv keys the cache.
            if sm == 70 and u32_bits == 32 and ring_degree == 65536:
                args.append('-DHEFRA_NTT_64K=1')
    elif u32_bits is not None and u32_bits > 30:
        raise ValueError('31/32-bit primes require an updated CUDA kernel_dir with rns_u32.h')
    cache = Path(cache_dir or Path(settings.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'hefra') / 'cuda-kernels'
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as directory:
        tmp = Path(directory)
        output = tmp/'kernels.cubin'
        sidecar = tmp/meta.name
        sidecar.write_bytes(meta.read_bytes())
        kernels = cuda_image.validate_cuda_sidecar(sidecar, expected_source=source.name)['kernels']
        if any(k['constant_count'] > 4 for k in kernels):
            raise ValueError('static CUDA entry exceeds the dispatch_c4 constant budget')
        intermediate = tmp/'kernels.ptx' if assembler else output
        plain = [compiler, *args, str(source), '-o', str(intermediate)]
        commands = [[*plain, '--keep', '--keep-dir', str(tmp)]]
        if assembler:
            commands.append([assembler, f'-arch=sm_{sm}', '-O3', str(intermediate), '-o', str(output)])

        def fingerprint():
            return _fingerprint(commands, source, sidecar, tmp, env)

        def build(keep):
            subprocess.run(commands[0] if keep else plain, env=env, check=True)
            if assembler:
                subprocess.run(commands[1], env=env, check=True)

        def audit():
            errors = cuda_image.audit_cuda_cubin(output, sm, sidecar, expected_source=source.name)
            if errors:
                raise ValueError('; '.join(errors))

        image = _cached_image(cache, output, fingerprint, build, audit)
    contracts = {k['entry_name']: dict(k, binding_access=[('RO', 'RW').index(a) for a in k['binding_access']],
                                       binding_format=[_FORMATS.index(f) for f in k['binding_format']]) for k in kernels}
    return image, contracts
