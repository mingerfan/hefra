"""Official MLIR bindings from Hefra's selected build profile.

Importing this module bootstraps the native profile,
which registers the selected upstream passes with MLIR's process-wide pass
registry. Use :func:`create_context` rather than a bare ``ir.Context()`` to make
the profile's dialects available. ``ir`` and ``passmanager`` are the vendored
upstream modules, not Hefra wrappers.
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
import sys
from types import ModuleType

from ._native.errors import UnsupportedComponentError
from ._native.loader import load_native, selected_components

_registration = load_native()
from ._mlir import ir, passmanager, rewrite

_builtin_dialect = f"{__package__}._mlir.dialects.builtin"
if _builtin_dialect not in sys.modules and find_spec(_builtin_dialect) is None:
    # Upstream MLIR's PyGlobals::loadDialectModule does not cache negative
    # misses; registering an empty stub avoids rescanning sys.path on every
    # builtin type/attribute lookup.
    sys.modules[_builtin_dialect] = ModuleType(_builtin_dialect)

inspect_type = _registration.inspect_type
inspect_attr = _registration.inspect_attr

has_nvptx_codegen = _registration.has_nvptx_codegen

__all__ = ["ir", "passmanager", "rewrite", "create_context", "dialect_module", "inspect_type", "inspect_attr",
           "has_nvptx_codegen", "compile_flow_pointwise_ptx", "compile_flow_pointwise_cubin"]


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


def compile_flow_pointwise_cubin(module: ir.Module, sm: int, word_bytes: int, *,
                                 entry_names=None, ptxas=None) -> tuple[bytes, list[dict]]:
    """Assemble PTX offline and audit the image against the exact generated signatures."""
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import tempfile

    from ._native.cuda_image import _audit_cuda_image

    ptx, kernels = compile_flow_pointwise_ptx(module, sm, word_bytes, entry_names)
    assembler = ptxas or os.environ.get("HEFRA_PTXAS") or shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    with tempfile.TemporaryDirectory(prefix="hefra-nvptx-") as tmp:
        src, out = Path(tmp) / "device.ptx", Path(tmp) / "device.cubin"
        src.write_text(ptx, encoding="utf-8")
        try:
            run = subprocess.run([assembler, f"-arch=sm_{sm}", "-O3", "-o", out, src],
                                 capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError(f"cannot execute ptxas ({assembler}): {exc}") from exc
        if run.returncode:
            raise RuntimeError(f"ptxas failed for sm_{sm}: {run.stderr.strip()}")
        image = out.read_bytes()
    # Same ELF/SM/symbol/KPARAM_INFO audit as audit_cuda_cubin, without
    # manufacturing an extension source path or round-tripping JSON metadata.
    _audit_cuda_image(image, sm, kernels)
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
