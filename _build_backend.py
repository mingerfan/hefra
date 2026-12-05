"""PEP 517/660 build backend guarding against hollow pure-Python wheels.

Editable installs (``uv sync`` / ``pip install -e .``) and sdist builds delegate
directly to setuptools so local development stays fast and zero-CMake. Generic
wheel builds are rejected so callers cannot accidentally produce a pure-Python
wheel lacking Hefra's compiled MLIR runtime; use ``scripts/build_wheel.py``
instead.
"""

from __future__ import annotations


def _setuptools_meta():
    from setuptools import build_meta

    return build_meta


def get_requires_for_build_editable(config_settings=None):
    return _setuptools_meta().get_requires_for_build_editable(config_settings)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return _setuptools_meta().prepare_metadata_for_build_editable(metadata_directory, config_settings)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _setuptools_meta().build_editable(wheel_directory, config_settings, metadata_directory)


def get_requires_for_build_sdist(config_settings=None):
    return _setuptools_meta().get_requires_for_build_sdist(config_settings)


def build_sdist(sdist_directory, config_settings=None):
    return _setuptools_meta().build_sdist(sdist_directory, config_settings)


def get_requires_for_build_wheel(config_settings=None):
    return list(_setuptools_meta().get_requires_for_build_wheel(config_settings))


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    raise RuntimeError(
        "Hefra cannot be packaged as a pure-Python wheel via a generic PEP 517 build "
        "because it requires the compiled MLIR native runtime. Initialize LLVM/MLIR with "
        "'uv run --locked ./scripts/init' and build a binary wheel with "
        "'uv run --locked python scripts/build_wheel.py --verify'."
    )
