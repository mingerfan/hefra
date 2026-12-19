"""Official MLIR bindings from Hefra's selected build profile.

Importing this module bootstraps the native profile,
which registers the selected upstream passes with MLIR's process-wide pass
registry. Use :func:`create_context` rather than a bare ``ir.Context()`` to make
the profile's dialects available. ``ir`` and ``passmanager`` are the vendored
upstream modules, not Hefra wrappers.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import file_digest, sha256
from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType

from ._native.errors import UnsupportedComponentError
from ._native.inspect_cache import inspect as _inspect, inspect_scope
from ._native.loader import load_native, selected_components

_registration = load_native()
from ._mlir import ir, passmanager, rewrite

_builtin_dialect = f"{__package__}._mlir.dialects.builtin"
if _builtin_dialect not in sys.modules and find_spec(_builtin_dialect) is None:
    # Upstream MLIR's PyGlobals::loadDialectModule does not cache negative
    # misses; registering an empty stub avoids rescanning sys.path on every
    # builtin type/attribute lookup.
    sys.modules[_builtin_dialect] = ModuleType(_builtin_dialect)

_inspect_type_raw = _registration.inspect_type
_inspect_attr_raw = _registration.inspect_attr


def inspect_type(arg: ir.Type, /) -> object:
    """Return independent typed port fields, or None. Symbols are bare names;
    scale_bits is the IEEE binary64 bit pattern as an integer.
    """
    return _inspect(arg, _inspect_type_raw, ir.Type, is_type=True, readonly=False)


def inspect_attr(arg: ir.Attribute, /) -> object:
    """Return independent basis, crypto-context or device affinity fields, or None."""
    return _inspect(arg, _inspect_attr_raw, ir.Attribute, is_type=False, readonly=False)


def inspect_type_readonly(ty):
    """Internal only: borrow the scope's snapshot; never mutate or expose it."""
    return _inspect(ty, _inspect_type_raw, ir.Type, is_type=True, readonly=True)


def inspect_attr_readonly(attr):
    """Internal only: borrow the scope's snapshot; never mutate or expose it."""
    return _inspect(attr, _inspect_attr_raw, ir.Attribute, is_type=False, readonly=True)


has_nvptx_codegen = _registration.has_nvptx_codegen

__all__ = ["ir", "passmanager", "rewrite", "create_context", "dialect_module", "inspect_type", "inspect_attr",
           "inspect_scope", "has_nvptx_codegen", "compile_flow_pointwise_ptx", "compile_flow_pointwise_cubin"]


def compile_flow_pointwise_ptx(module: ir.Module, sm: int, word_bytes: int,
                               entry_names: list[str] | None = None) -> tuple[str, list[dict]]:
    """Lower selected Flow executables to PTX. Each kernel takes only pointer slots."""
    ptx, signatures = _registration.compile_flow_pointwise_ptx(module, sm, word_bytes, entry_names)
    fmt = 1 if word_bytes == 4 else 2
    kernels = [dict(entry_name=name, binding_count=count, constant_count=0,
                    binding_access=[0] * (count - 1) + [1], binding_format=[fmt] * count,
                    binding_min_align=[word_bytes] * count, fixed_block_dim=[256, 1, 1],
                    max_dynamic_shared_bytes=0, in_place_pairs=[]) for name, count in signatures]
    return ptx, kernels


_PTXAS_FLAGS = ("-O3",)


def _assemble(ptx, assembler, flags, sm):
    import subprocess

    with tempfile.TemporaryDirectory(prefix="hefra-nvptx-") as tmp:
        src, out = Path(tmp) / "device.ptx", Path(tmp) / "device.cubin"
        src.write_bytes(ptx)
        try:
            run = subprocess.run([assembler, *flags, "-o", out, src],
                                 capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError(f"cannot execute ptxas ({assembler}): {exc}") from exc
        if run.returncode:
            raise RuntimeError(f"ptxas failed for sm_{sm}: {run.stderr.strip()}")
        return out.read_bytes()


@lru_cache(maxsize=8)
def _assembler_digest(path, stat_key):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _assembler_fingerprint(assembler):
    from .cache import canonical_json

    st = assembler.stat()
    digest = _assembler_digest(assembler, (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns))
    return sha256(canonical_json([str(assembler), digest])).hexdigest()


def _pointwise_key(ptx, kernels, names, sm, width, flags, tool):
    from ._native import loader
    from .cache import kernel_key

    # The packaged loader need not expose a build tree or an editable profile.
    profile = 'aot-cuda' if has_nvptx_codegen() else loader._prepared.profile
    return kernel_key(dispatch_abi_version=1, executable_ir=ptx, bindings=kernels,
                      aliasing=[k['in_place_pairs'] for k in kernels], binding_format=f'canonical_u{8*width}_le',
                      launch=[k['fixed_block_dim'] for k in kernels], triple='nvptx64-nvidia-cuda', isa='ptx',
                      sm=sm, feature_flags=[], build_profile=profile, toolchain_fingerprint=tool,
                      codegen_options=dict(flags=flags, entry_names=names, word_bytes=width))


def _trusted_cache_path(path, *, directory=False):
    import stat

    if directory:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if not check(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        raise ValueError(f'untrusted pointwise cache path: {path}')


def _cached_cubin(directory, key, build, sm, kernels):
    import fcntl
    from io import BytesIO
    from ._native.cuda_image import _audit_cuda_image
    from .cache import ContentStore

    cache = directory / 'flow-pointwise-cubin-v1'
    store = ContentStore(cache / 'blobs')
    entry = cache / key
    for path in (directory, cache, store.directory, entry):
        _trusted_cache_path(path, directory=True)
    # Separate from ContentStore's short publication lock: one assembler per
    # key across threads/processes, with unrelated keys free to run in parallel.
    lock = os.open(entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ref = entry / 'ref'
        try:
            _trusted_cache_path(ref)
        except FileNotFoundError:
            image = build()
            _audit_cuda_image(image, sm, kernels)
            digest = store.put(BytesIO(image))
            # put() checks the size, not the bytes of a pre-existing CAS object.
            blob = store.validate(digest, len(image))
            _trusted_cache_path(blob)
            if blob.read_bytes() != image:
                raise ValueError('cached pointwise CUBIN digest mismatch')
            with tempfile.NamedTemporaryFile(dir=entry) as tmp:
                tmp.write(f'{key} {digest} {len(image)}'.encode('ascii'))
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(tmp.name, ref)  # atomic no-replace commit, last of all
            return image
        bound_key, digest, length = ref.read_text('ascii').split()
        if bound_key != key:
            raise ValueError('cached pointwise CUBIN key mismatch')
        blob = store.validate(digest, int(length))
        _trusted_cache_path(blob)
        image = blob.read_bytes()
        if str(len(image)) != length or sha256(image).hexdigest() != digest:
            raise ValueError('cached pointwise CUBIN digest mismatch')
        _audit_cuda_image(image, sm, kernels)
        return image
    finally:
        os.close(lock)


def compile_flow_pointwise_cubin(module: ir.Module, sm: int, word_bytes: int, *,
                                 entry_names=None, ptxas=None) -> tuple[bytes, list[dict]]:
    """Assemble PTX offline and audit the exact generated signatures.

    Set HEFRA_PTXAS_CACHE_DIR only to authorize a trusted, local, user-owned
    cache. Never point it at downloads or a shared/untrusted executable store.
    """
    from ._native.cuda_image import _audit_cuda_image

    directory = os.environ.get('HEFRA_PTXAS_CACHE_DIR')
    if directory and entry_names is not None:
        # Snapshot ordinary name lists for both codegen and the key. Do not
        # coerce e.g. a string or a one-shot iterable past native validation.
        if type(entry_names) in (list, tuple) and all(type(name) is str for name in entry_names):
            entry_names = list(entry_names)
        else:
            directory = None
    ptx, kernels = compile_flow_pointwise_ptx(module, sm, word_bytes, entry_names)
    data = ptx.encode('utf-8')
    assembler = ptxas or os.environ.get('HEFRA_PTXAS') or shutil.which('ptxas') or '/usr/local/cuda/bin/ptxas'
    flags = (f'-arch=sm_{sm}', *_PTXAS_FLAGS)
    if not directory:
        image = _assemble(data, assembler, flags, sm)
        _audit_cuda_image(image, sm, kernels)
    else:
        path = shutil.which(assembler)
        if not path:
            raise RuntimeError(f'cannot execute ptxas ({assembler})')
        assembler = Path(path).absolute()  # keep the invoked name even for toolchain symlinks
        tool = _assembler_fingerprint(assembler)
        key = _pointwise_key(data, kernels, entry_names, sm, word_bytes, flags, tool)

        def build():
            result = _assemble(data, assembler, flags, sm)
            if _assembler_fingerprint(assembler) != tool:
                raise RuntimeError('ptxas changed during assembly')
            return result

        image = _cached_cubin(Path(directory), key, build, sm, kernels)
    return image, kernels


def create_context() -> ir.Context:
    """Create an official MLIR context with the selected dialect registry."""
    registration = load_native()  # Keep the active profile's build checks.
    registry = ir.DialectRegistry()
    registration.register_dialects(registry)
    context = ir.Context()
    context.append_dialect_registry(registry)
    # Operation constructors that infer result types need the dialect loaded,
    # not merely available in the registry (parsing can load it on demand).
    context.load_all_available_dialects()
    return context


def dialect_module(name: str):
    """Return generated operation wrappers for a Hefra or selected upstream dialect."""
    if name not in {"fhe", "rns", "flow", "stream", "hal", "vm"}:
        dialects = selected_components()["dialects"]
        if name not in dialects:
            raise UnsupportedComponentError(
                f"Unsupported dialects: {name}. Allowed: {', '.join(dialects) or '(none)'}."
            )
    load_native()
    return import_module(f"._mlir.dialects.{name}", __package__)
