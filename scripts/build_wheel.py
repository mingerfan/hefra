#!/usr/bin/env python3
"""Build and verify a PEP 427 binary wheel from Hefra's CMake install output."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PACKAGE_DIR = (ROOT / "python-core").resolve()

try:
    import hefra
except ModuleNotFoundError as error:
    raise SystemExit(
        "[hefra] scripts/build_wheel.py must run in this checkout's editable Python environment "
        "(run via 'uv run --locked python scripts/build_wheel.py')."
    ) from error

_loaded_pkg_dir = Path(hefra.__file__).resolve().parent
if _loaded_pkg_dir != EXPECTED_PACKAGE_DIR:
    raise SystemExit(
        f"[hefra] Checkout mismatch: imported 'hefra' from {_loaded_pkg_dir}, "
        f"expected {EXPECTED_PACKAGE_DIR}. Run using this checkout's editable environment."
    )

from hefra._build import build as hefra_build
from hefra._build.dependencies import build_lock
from hefra._native import manifest as bundle_manifest
from hefra._native.cuda_image import audit_cuda_cubin
from hefra._native.errors import BuildError
from hefra.layers import get_layers

_TEXT_SUFFIXES = frozenset({".py", ".json", ".txt", ".j2", ".cfg", ".toml", ".md", ".h"})
_TEXT_BASENAMES = frozenset({"METADATA", "WHEEL", "RECORD"})
_SKIP_DIR_NAMES = frozenset({"__pycache__"})
_SKIP_FILE_SUFFIXES = frozenset({".pyc", ".pyo"})
# The editable setuptools layout is intentionally broader than the binary wheel.
_WHEEL_SOURCE_MODULES = (
    "__init__.py", "__main__.py", "cache.py", "cli.py", "component_spec.py",
    "extension_spec.py", "hw.py", "layers.py", "mlir.py",
)
_WHEEL_SOURCE_PACKAGES = ("_native", "dsl", "stage1", "stage2")
_REQUIRED_LICENSE_FILES = (
    "LLVM-LICENSE.TXT",
    "MLIR-LICENSE.TXT",
    "LLVM-REGEX-COPYRIGHT.txt",
    "LLVM-BLAKE3-LICENSE.txt",
    "NANOBIND-LICENSE",
    "ROBIN-MAP-LICENSE.txt",
    "GOOGLE-SANS-FLEX-OFL.txt",
    "MATERIAL-SYMBOLS-LICENSE.txt",
    "THIRD_PARTY_NOTICES.txt",
)
_DT_NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
_CUDA_SONAME = re.compile(r"lib(?:cuda|cudart|nvrtc|nccl|cublas[^/]*)\.so.*")
_RPATH_RE = re.compile(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]*)\]")
_ELF_MACHINE_RE = re.compile(r"^\s*Machine:\s+(.+?)\s*$", re.M)
_ELF_MACHINE_TO_ARCH = {
    "Advanced Micro Devices X86-64": "x86_64",
    "AArch64": "aarch64",
    "Intel 80386": "i686",
    "RISC-V": "riscv64",
    "PowerPC64": "ppc64le",
    "IBM S/390": "s390x",
}
_MANYLINUX_CORE_LIBS = frozenset({
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libgcc_s.so.1",
    "libstdc++.so.6",
    "libz.so.1",
    "libutil.so.1",
    "libnsl.so.1",
    "libresolv.so.2",
})
_MANYLINUX_LOADER_RE = re.compile(r"^ld-linux(?:-[a-z0-9_-]+)?\.so\.\d+$")
_INTERNAL_LIB_PREFIXES = ("libHefra", "libhefra_runtime", "libMLIR", "libnanobind")
_RUNTIME_NAME = "libhefra_runtime.dylib" if sys.platform == "darwin" else "libhefra_runtime.so"
_RUNTIME_PAYLOAD = (f"_mlir/_mlir_libs/{_RUNTIME_NAME}", "include/hefra/DispatchABI.h", "include/hefra/ExtFunc.h")


def _c_locale_env() -> dict[str, str]:
    return dict(os.environ, LC_ALL="C", LANG="C")


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def default_platform_tag() -> str:
    return re.sub(r"[-.]+", "_", sysconfig.get_platform().lower())


def _validate_platform_tag(tag: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", tag):
        raise ValueError(f"Invalid PEP 427 platform tag: {tag!r}")
    lowered = tag.lower()
    if lowered.startswith(("manylinux", "musllinux")):
        raise ValueError(
            f"Refusing to assign uncertified portable tag {tag!r} directly in build_wheel.py. "
            "Build a host-tagged wheel inside a manylinux container and run 'auditwheel repair' "
            "to audit dependencies and assign the certified manylinux tag."
        )
    return tag


def _detect_linux_elf_arch(binary_path: Path) -> str | None:
    """Return the PEP 427 architecture token matching a Linux ELF binary's e_machine."""
    readelf = shutil.which("readelf")
    if not readelf:
        return None
    probe = subprocess.run(
        [readelf, "-h", str(binary_path)],
        env=_c_locale_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return None
    match = _ELF_MACHINE_RE.search(probe.stdout)
    if not match:
        return None
    return _ELF_MACHINE_TO_ARCH.get(match.group(1))


def _check_platform_tag_matches_elf(plat_tag: str, binary_path: Path) -> str | None:
    """Return an error message if ``plat_tag`` disagrees with the ELF machine architecture."""
    if not sys.platform.startswith("linux") or not binary_path.is_file():
        return None
    try:
        with binary_path.open("rb") as stream:
            magic = stream.read(4)
    except OSError:
        return None
    if magic != b"\x7fELF":
        return None
    elf_arch = _detect_linux_elf_arch(binary_path)
    if elf_arch is None:
        return f"Could not determine ELF machine architecture for {binary_path.name}."
    lowered = plat_tag.lower()
    if not lowered.startswith("linux_") or not lowered.endswith(f"_{elf_arch}"):
        return (
            f"Platform tag {plat_tag!r} does not match ELF binary architecture "
            f"({elf_arch!r} for {binary_path.name})."
        )
    return None


def _is_linktime_so_alias(path: Path) -> bool:
    """Return True for link-time `.so` symlinks pointing to a sibling versioned `.so.X` file."""
    if not path.is_symlink():
        return False
    raw_target = os.readlink(path)
    if "/" in raw_target or "\\" in raw_target:
        return False
    sibling = path.parent / raw_target
    if not sibling.is_file() or sibling.is_symlink():
        return False
    return path.name.endswith(".so") and raw_target.startswith(path.name + ".")


def _read_pyproject(root: Path) -> dict:
    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))


def _extract_leading_c_license_comment(header_path: Path) -> bytes | None:
    text = header_path.read_text(encoding="utf-8")
    match = re.match(r"\s*/\*+(.*?)\*/", text, re.S)
    if not match:
        return None
    lines = []
    for raw_line in match.group(1).splitlines():
        cleaned = re.sub(r"^\s*\*\s?", "", raw_line).rstrip()
        lines.append(cleaned)
    body = "\n".join(lines).strip()
    return (body + "\n").encode("utf-8") if body else None


def collect_third_party_licenses(repo_root: Path) -> dict[str, bytes]:
    """Collect required third-party license notices for all bundled native components."""
    repo_root = Path(repo_root).resolve()
    lock = tomllib.loads((repo_root / "deps.lock").read_text(encoding="utf-8"))
    llvm_version = str(lock["llvm"]["version"])
    llvm_src = repo_root / ".deps" / f"llvm-project-{llvm_version}"

    llvm_files = {
        "LLVM-LICENSE.TXT": llvm_src / "llvm" / "LICENSE.TXT",
        "MLIR-LICENSE.TXT": llvm_src / "mlir" / "LICENSE.TXT",
        "LLVM-REGEX-COPYRIGHT.txt": llvm_src / "llvm" / "lib" / "Support" / "COPYRIGHT.regex",
        "LLVM-BLAKE3-LICENSE.txt": llvm_src / "llvm" / "lib" / "Support" / "BLAKE3" / "LICENSE",
    }
    collected: dict[str, bytes] = {}
    for dest_name, path in llvm_files.items():
        if not path.is_file():
            raise RuntimeError(
                f"Required third-party notice '{dest_name}' is missing: {path}. "
                "Run './scripts/init' so third-party notices can be bundled in the wheel."
            )
        collected[dest_name] = path.read_bytes()

    nanobind_license_bytes: bytes | None = None
    robin_map_license_bytes: bytes | None = None
    try:
        dist = importlib.metadata.distribution("nanobind")
        for rel_file in dist.files or ():
            parts = rel_file.parts
            if nanobind_license_bytes is None and any(part.upper().startswith("LICENSE") for part in parts):
                located = Path(dist.locate_file(rel_file))
                if located.is_file():
                    nanobind_license_bytes = located.read_bytes()
            if robin_map_license_bytes is None and rel_file.as_posix().endswith("robin_map/include/tsl/robin_map.h"):
                located = Path(dist.locate_file(rel_file))
                if located.is_file():
                    robin_map_license_bytes = _extract_leading_c_license_comment(located)
    except importlib.metadata.PackageNotFoundError:
        pass
    if not nanobind_license_bytes:
        raise RuntimeError(
            "Required nanobind license file could not be located from installed package metadata."
        )
    if not robin_map_license_bytes:
        raise RuntimeError(
            "Required tsl::robin_map MIT notice could not be extracted from installed nanobind headers."
        )

    from hefra._native import _profile_m3e

    collected["NANOBIND-LICENSE"] = nanobind_license_bytes
    collected["ROBIN-MAP-LICENSE.txt"] = robin_map_license_bytes
    collected["GOOGLE-SANS-FLEX-OFL.txt"] = _profile_m3e.GOOGLE_SANS_FLEX_OFL.encode("utf-8")
    collected["MATERIAL-SYMBOLS-LICENSE.txt"] = _profile_m3e.MATERIAL_SYMBOLS_LICENSE.encode("utf-8")
    collected["THIRD_PARTY_NOTICES.txt"] = (
        "Hefra binary wheels redistribute compiled code and offline profiler UI assets from the following third-party projects:\n"
        "\n"
        f"1. LLVM Project & MLIR ({llvm_version})\n"
        "   License: Apache-2.0 WITH LLVM-exception\n"
        "   Notices: LLVM-LICENSE.TXT, MLIR-LICENSE.TXT,\n"
        "            LLVM-REGEX-COPYRIGHT.txt, LLVM-BLAKE3-LICENSE.txt\n"
        "\n"
        "2. nanobind\n"
        "   License: BSD-3-Clause\n"
        "   Notice: NANOBIND-LICENSE\n"
        "\n"
        "3. tsl::robin_map (embedded in nanobind runtime)\n"
        "   License: MIT\n"
        "   Notice: ROBIN-MAP-LICENSE.txt\n"
        "\n"
        "4. Google Sans Flex (embedded WOFF2 subset for offline profiler reports)\n"
        "   License: SIL Open Font License 1.1\n"
        "   Notice: GOOGLE-SANS-FLEX-OFL.txt\n"
        "\n"
        "5. Material Symbols Rounded (SVG icon paths for offline profiler reports)\n"
        "   License: Apache-2.0\n"
        "   Notice: MATERIAL-SYMBOLS-LICENSE.txt\n"
    ).encode("utf-8")
    return collected


def _render_metadata(pyproject: dict, root: Path, license_filenames: list[str]) -> str:
    project = pyproject["project"]
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {project['name']}",
        f"Version: {project['version']}",
    ]
    if "description" in project:
        lines.append(f"Summary: {project['description']}")
    if "requires-python" in project:
        lines.append(f"Requires-Python: {project['requires-python']}")
    # Core Metadata 2.4 / PEP 639: License-File paths are relative to .dist-info/licenses/.
    for lic_name in sorted(license_filenames):
        lines.append(f"License-File: {lic_name}")
    for dep in project.get("dependencies", ()):
        lines.append(f"Requires-Dist: {dep}")
    readme_rel = project.get("readme")
    body = ""
    if isinstance(readme_rel, str):
        readme_path = root / readme_rel
        if readme_path.is_file():
            lines.append("Description-Content-Type: text/markdown")
            body = readme_path.read_text(encoding="utf-8")
    header = "\n".join(lines) + "\n"
    if body:
        return header + "\n" + body
    return header


def _render_wheel_file(tag: str) -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: hefra-build-wheel\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    )


def _render_entry_points(pyproject: dict) -> str:
    scripts = pyproject.get("project", {}).get("scripts", {})
    if not scripts:
        return ""
    lines = ["[console_scripts]"]
    for name, target in scripts.items():
        lines.append(f"{name} = {target}")
    return "\n".join(lines) + "\n"


def _sha256_record_digest(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _stage_tree_files(
    source_dir: Path,
    dest_root: Path,
    *,
    allow_linktime_so_skip: bool = False,
) -> None:
    """Copy files from ``source_dir`` into ``dest_root`` without preserving symlinks."""
    for dirpath, dirnames, filenames in os.walk(source_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
        current = Path(dirpath)
        rel_dir = current.relative_to(source_dir)
        for dirname in list(dirnames):
            candidate_dir = current / dirname
            if candidate_dir.is_symlink():
                raise RuntimeError(f"Refusing to package symlinked directory: {candidate_dir}")
        for filename in sorted(filenames):
            src = current / filename
            if src.suffix in _SKIP_FILE_SUFFIXES:
                continue
            if src.is_symlink():
                if allow_linktime_so_skip and _is_linktime_so_alias(src):
                    continue
                raise RuntimeError(f"Refusing to package symlinked file: {src} -> {os.readlink(src)}")
            dst = dest_root / rel_dir / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _stage_python_sources(source_dir: Path, dest_root: Path) -> None:
    """Copy the explicit runtime Python layout, not the editable source package."""
    dest_root.mkdir(parents=True, exist_ok=True)
    for name in _WHEEL_SOURCE_MODULES:
        src = source_dir / name
        if src.is_symlink() or not src.is_file():
            raise RuntimeError(f"Missing or symlinked runtime Python module: {src}")
        shutil.copy2(src, dest_root / name)
    for name in _WHEEL_SOURCE_PACKAGES:
        src = source_dir / name
        if src.is_symlink() or not (src / "__init__.py").is_file():
            raise RuntimeError(f"Missing or symlinked runtime Python package: {src}")
        _stage_tree_files(src, dest_root / name)


def _installed_roots(manifest: dict) -> set[str]:
    return {"_mlir", "include", *(layer["package"] for layer in manifest["layers"])}


def _validate_installed_bundle(
    installed_hefra_dir: Path,
    *,
    allow_non_packaged: bool,
) -> dict:
    """Strictly validate the installed manifest, Python ABI match, and every advertised file."""
    manifest = bundle_manifest.read_bundle_manifest_raw(installed_hefra_dir)
    unexpected = sorted(p.name for p in installed_hefra_dir.iterdir()
                        if p.name not in _installed_roots(manifest))
    if unexpected:
        raise RuntimeError(f"Unexpected top-level payloads in the CMake install tree: {unexpected}")
    ext_suffix = manifest["python"]["ext_suffix"]
    libs_dir = installed_hefra_dir / "_mlir" / "_mlir_libs"
    if not libs_dir.is_dir():
        raise RuntimeError(f"Missing native libraries directory in install tree: {libs_dir}")

    reg_matches = sorted(p.name for p in libs_dir.glob("_hefraRegistration*") if p.is_file())
    expected_reg = f"_hefraRegistration{ext_suffix}"
    if reg_matches != [expected_reg]:
        raise RuntimeError(
            f"Native registration binary mismatch in {libs_dir}: expected [{expected_reg!r}], "
            f"found {reg_matches!r}."
        )
    expected_core = libs_dir / f"_mlir{ext_suffix}"
    if not expected_core.is_file():
        raise RuntimeError(f"Missing core MLIR Python extension binary: {expected_core}")

    for rel in _RUNTIME_PAYLOAD:
        if not (installed_hefra_dir / rel).is_file():
            raise RuntimeError(f"Missing runtime artifact in install tree: {rel}")

    layers_by_dir = {item["directory"]: item for item in manifest["layers"]}
    for ext_id, meta in manifest["extensions"].items():
        if not allow_non_packaged and (not meta["packaged"] or not layers_by_dir[meta["layer"]]["packaged"]):
            raise RuntimeError(
                f"Refusing to package non-packaged extension {ext_id!r} into a release wheel. "
                "Build with --extensions packaged or pass --allow-non-packaged."
            )
        wrapper_init = installed_hefra_dir / meta["package"] / meta["name"] / "__init__.py"
        if not wrapper_init.is_file():
            raise RuntimeError(
                f"Manifest advertises extension {ext_id!r}, but wrapper is missing: {wrapper_init}"
            )
        if meta["has_native"]:
            slug = f"{meta['package']}__{meta['name']}"
            native_ext = libs_dir / f"_hefra_ext_{slug}{ext_suffix}"
            if not native_ext.is_file():
                raise RuntimeError(
                    f"Manifest advertises native extension {ext_id!r}, but binary is missing: {native_ext}"
                )

    if not allow_non_packaged:
        for layer in get_layers():
            if not layer.packaged and (installed_hefra_dir / layer.package).exists():
                raise RuntimeError(
                    f"Refusing to package non-packaged layer directory 'hefra/{layer.package}' into wheel."
                )
    return manifest


def _verify_build_dir_belongs_to_checkout(build_dir: Path, repo_root: Path) -> None:
    """Verify ``--build-dir`` was configured from ``repo_root`` before installing from it."""
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise RuntimeError(f"Missing CMakeCache.txt in --build-dir: {build_dir}")
    source_dir: str | None = None
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
            source_dir = line.partition("=")[2]
            break
    if not source_dir:
        raise RuntimeError(f"Could not determine CMAKE_HOME_DIRECTORY from {cache_path}")
    if Path(source_dir).resolve() != repo_root.resolve():
        raise RuntimeError(
            f"Build directory {build_dir} belongs to checkout {source_dir}, "
            f"not this checkout ({repo_root.resolve()})."
        )


def _audit_cuda_payloads(site_dir: Path, manifest: dict, cuda_arch: str | None) -> list[str]:
    """CPU wheels permit no device payload. AOT allows only declared source/SM pairs."""
    required = set()
    cubins = {}
    errors = []
    if cuda_arch is not None and any(m.get("cuda_kernels") for m in manifest["extensions"].values()):
        if not re.fullmatch(r"(?:[1-9][0-9]{1,2}|90a)", cuda_arch):
            return [f"Invalid configured CUDA architecture: {cuda_arch!r}"]
        for meta in manifest["extensions"].values():
            for source in meta.get("cuda_kernels", {}):
                path = Path("hefra", meta["package"], meta["name"], "_kernels", f"sm_{cuda_arch}", source)
                cubin = path.with_name(path.name + ".cubin")
                cubins[cubin] = source
                required.update((cubin, path.with_suffix(".meta.json")))
    actual = {p.relative_to(site_dir) for p in site_dir.rglob("*") if p.is_file() and
              (p.name.endswith(".cubin") or "_kernels" in p.relative_to(site_dir).parts)}
    for path in sorted(required - actual):
        errors.append(f"Missing CUDA payload: {path}")
    for path in sorted(actual - required):
        errors.append(f"Unexpected CUDA payload: {path}")
    for path in sorted(actual & cubins.keys()):
        errors.extend(audit_cuda_cubin(site_dir / path, cuda_arch, expected_source=cubins[path]))
    return errors


def assemble_wheel(
    *,
    repo_root: Path,
    installed_hefra_dir: Path,
    output_dir: Path,
    platform_tag: str | None = None,
    allow_non_packaged: bool = False,
    license_files: dict[str, bytes] | None = None,
    cuda_arch: str | None = None,
) -> Path:
    """Assemble a PEP 427 binary wheel from ``python-core/`` and CMake-installed native outputs."""
    repo_root = Path(repo_root).resolve()
    installed_hefra_dir = Path(installed_hefra_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = _validate_installed_bundle(installed_hefra_dir, allow_non_packaged=allow_non_packaged)

    licenses = (
        dict(license_files)
        if license_files is not None
        else collect_third_party_licenses(repo_root)
    )
    missing_licenses = [name for name in _REQUIRED_LICENSE_FILES if not licenses.get(name)]
    if missing_licenses:
        raise RuntimeError(f"Missing required third-party license notices: {', '.join(missing_licenses)}")

    pyproject = _read_pyproject(repo_root)
    project = pyproject["project"]
    dist_name = _normalize_dist_name(project["name"])
    version = str(project["version"])
    py_tag = manifest["python"]["py_tag"]
    abi_tag = manifest["python"]["abi_tag"]
    raw_plat_tag = platform_tag if platform_tag is not None else default_platform_tag()
    plat_tag = _validate_platform_tag(raw_plat_tag)

    reg_binary = installed_hefra_dir / "_mlir" / "_mlir_libs" / f"_hefraRegistration{manifest['python']['ext_suffix']}"
    arch_error = _check_platform_tag_matches_elf(plat_tag, reg_binary)
    if arch_error:
        raise ValueError(arch_error)

    tag = f"{py_tag}-{abi_tag}-{plat_tag}"
    dist_info = f"{dist_name}-{version}.dist-info"
    wheel_name = f"{dist_name}-{version}-{tag}.whl"

    with tempfile.TemporaryDirectory(prefix="hefra-wheel-stage-") as stage_tmp:
        stage_root = Path(stage_tmp)
        hefra_stage = stage_root / "hefra"
        _stage_python_sources(repo_root / "python-core", hefra_stage)
        _stage_tree_files(installed_hefra_dir, hefra_stage, allow_linktime_so_skip=True)

        device_errors = _audit_cuda_payloads(stage_root, manifest, cuda_arch)
        if device_errors:
            raise RuntimeError("\n".join(device_errors))

        dist_info_dir = stage_root / dist_info
        licenses_dir = dist_info_dir / "licenses"
        licenses_dir.mkdir(parents=True, exist_ok=True)
        for lic_name, lic_bytes in sorted(licenses.items()):
            (licenses_dir / lic_name).write_bytes(lic_bytes)

        (dist_info_dir / "METADATA").write_text(
            _render_metadata(pyproject, repo_root, sorted(licenses)),
            encoding="utf-8",
        )
        (dist_info_dir / "WHEEL").write_text(_render_wheel_file(tag), encoding="utf-8")
        (dist_info_dir / "top_level.txt").write_text("hefra\n", encoding="utf-8")
        entry_points = _render_entry_points(pyproject)
        if entry_points:
            (dist_info_dir / "entry_points.txt").write_text(entry_points, encoding="utf-8")

        output_dir.mkdir(parents=True, exist_ok=True)
        wheel_path = output_dir / wheel_name
        tmp_wheel: Path | None = None
        records: list[tuple[str, str, str]] = []
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{wheel_name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_handle:
                tmp_wheel = Path(tmp_handle.name)
            with zipfile.ZipFile(tmp_wheel, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                staged_files = sorted(p for p in stage_root.rglob("*") if p.is_file())
                for file_path in staged_files:
                    arcname = file_path.relative_to(stage_root).as_posix()
                    data = file_path.read_bytes()
                    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    mode = file_path.stat().st_mode
                    if mode & stat.S_IXUSR or file_path.suffix in (".so", ".dylib", ".pyd"):
                        perms = 0o755
                    else:
                        perms = 0o644
                    info.external_attr = (stat.S_IFREG | perms) << 16
                    zf.writestr(info, data)
                    records.append((arcname, _sha256_record_digest(data), str(len(data))))

                record_arcname = f"{dist_info}/RECORD"
                record_buf = io.StringIO()
                writer = csv.writer(record_buf, lineterminator="\n")
                for row in records:
                    writer.writerow(row)
                writer.writerow((record_arcname, "", ""))
                record_info = zipfile.ZipInfo(record_arcname, date_time=(2026, 1, 1, 0, 0, 0))
                record_info.compress_type = zipfile.ZIP_DEFLATED
                record_info.external_attr = (stat.S_IFREG | 0o644) << 16
                zf.writestr(record_info, record_buf.getvalue().encode("utf-8"))
            os.chmod(tmp_wheel, 0o644)
            os.replace(tmp_wheel, wheel_path)
        finally:
            if tmp_wheel is not None:
                tmp_wheel.unlink(missing_ok=True)
    return wheel_path


_SMOKE_SCRIPT = """
import configparser
import ctypes as ct
import importlib
import importlib.util
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys

site_dir = Path(sys.argv[1]).resolve()
run_dir = Path(sys.argv[2]).resolve()
allow_non_packaged = sys.argv[3] == "1"
sys.path.insert(0, str(site_dir))

import hefra
from hefra._native import loader
from hefra._native.manifest import read_bundle_manifest_raw

hefra_file = Path(hefra.__file__).resolve()
assert hefra_file.is_relative_to(site_dir), f"Loaded hefra from wrong location: {hefra_file}"
assert loader.is_packaged_install(), "Expected packaged install mode"
assert importlib.util.find_spec("hefra._build") is None, "Source build tools leaked into the wheel"

# Harmless namespace probe before importing hefra.mlir must not break packaged bootstrap.
assert importlib.util.find_spec("hefra._mlir.ir") is not None

from hefra.mlir import create_context, dialect_module, ir, passmanager, rewrite

manifest = read_bundle_manifest_raw(site_dir / "hefra")
comps = loader.selected_components()
assert list(comps["dialects"]) == manifest["dialects"], (comps["dialects"], manifest["dialects"])
assert list(comps["passes"]) == manifest["passes"], (comps["passes"], manifest["passes"])
assert loader.selected_extensions() == manifest["extensions"]

# Import and verify every extension advertised in the manifest.
for ext_id, meta in manifest["extensions"].items():
    mod = importlib.import_module(meta["python_module"])
    assert getattr(mod, "__hefra_extension__", None) == ext_id, (ext_id, mod)
    for bit, method in (("has_passes", "register_passes"), ("has_host_funcs", "register_ext_funcs")):
        register = getattr(mod, method, None)
        assert callable(register) == meta[bit], (ext_id, method, meta)
        if meta[bit]:
            register()
            register()

# Resolve through the installed VM handle, not the extension's own handle.
# This fails if registration and VM lookup are backed by different tables.
libs = site_dir / "hefra" / "_mlir" / "_mlir_libs"
rt = ct.CDLL(str(libs / ("libhefra_runtime.dylib" if sys.platform == "darwin" else "libhefra_runtime.so")))
if any(m["python_module"] == "hefra.ext.hefra_host_summary" for m in manifest["extensions"].values()):
    class Signature(ct.Structure):
        _fields_ = [("ia", ct.c_uint32), ("ra", ct.c_uint32), ("args", ct.POINTER(ct.c_uint32)),
                    ("ir", ct.c_uint32), ("rr", ct.c_uint32), ("rets", ct.POINTER(ct.c_uint32))]
    view = ct.pointer(ct.c_uint32(8))  # HEFRA_REF_HOST_VIEW
    sig = Signature(0, 1, view, 0, 1, view)
    fn, data = ct.c_void_p(), ct.c_void_p()
    lookup = rt.hefra_lookup_host_fn
    lookup.argtypes = [ct.c_char_p, ct.POINTER(Signature), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lookup.restype = ct.c_char_p
    error = lookup(b"ext_hefra_host_summary_l2_stats", ct.byref(sig), ct.byref(fn), ct.byref(data))
    assert error is None and fn.value, error

with create_context() as ctx:
    ctx.enable_multithreading(False)
    if "arith" in comps["dialects"] and "func" in comps["dialects"]:
        arith = dialect_module("arith")
        src = '''module {
          func.func @demo(%x: i32, %y: i32) -> i32 {
            %a = arith.addi %x, %y : i32
            func.return %a : i32
          }
        }'''
        module = ir.Module.parse(src)

        patterns = rewrite.RewritePatternSet(ctx)
        def lower_addi(op, rewriter):
            with ir.InsertionPoint(op), op.location:
                sub = arith.SubIOp(op.lhs, op.rhs)
            rewriter.replace_op(op, sub)
            return False

        patterns.add(arith.AddIOp, lower_addi)
        target = rewrite.ConversionTarget(ctx)
        target.add_illegal_op(arith.AddIOp)
        target.add_legal_op(arith.SubIOp)
        target.add_legal_dialect("func")
        target.add_legal_dialect("builtin")
        rewrite.apply_partial_conversion(module.operation, target, patterns.freeze())
        assert module.operation.verify()
        rendered = str(module)
        assert "arith.subi" in rendered and "arith.addi" not in rendered, rendered

        if "cse" in comps["passes"]:
            passmanager.PassManager.parse("builtin.module(cse)").run(module.operation)
            assert module.operation.verify()

if not allow_non_packaged and "examples/cse_demo" not in manifest["extensions"]:
    try:
        importlib.import_module("hefra.example.cse_demo")
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("Non-packaged example extension unexpectedly importable")

    try:
        from hefra.example import cse_demo  # noqa: F401
    except ImportError:
        pass
    else:
        raise AssertionError("Non-packaged example extension unexpectedly importable via from-import")

# Resolve and exercise the console_scripts entry point declared in the wheel's entry_points.txt.
ep_files = list(site_dir.glob("*.dist-info/entry_points.txt"))
assert len(ep_files) == 1, f"Expected one entry_points.txt, found {ep_files}"
ep_parser = configparser.ConfigParser()
ep_parser.read_string(ep_files[0].read_text(encoding="utf-8"))
hefra_ep = ep_parser["console_scripts"]["hefra"].strip()
ep_mod_name, ep_attr = hefra_ep.split(":", 1)
ep_callable = getattr(importlib.import_module(ep_mod_name), ep_attr)

marker_file = run_dir / "cli_ran.txt"
cli_script = run_dir / "cli_check.py"
cli_script.write_text(
    "from pathlib import Path\\n"
    "import sys\\n"
    "from hefra.mlir import create_context, ir\\n"
    "with create_context():\\n"
    "    assert ir.Module.parse('module {}').operation.verify()\\n"
    f"Path({str(marker_file)!r}).write_text(sys.argv[1], encoding='utf-8')\\n",
    encoding="utf-8",
)
with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    assert ep_callable([str(cli_script), "cli-ok"]) == 0
    assert ep_callable(["--build-only"]) == 1
    for command in ("compile", "inspect", "run"):
        try:
            ep_callable([command, "--help"])
        except SystemExit as error:
            assert error.code == 0
        else:
            raise AssertionError(f"Expected argparse help for hefra {command}")
assert marker_file.read_text(encoding="utf-8") == "cli-ok"

print("smoke-ok")
"""


def _is_canonical_zip_member(name: str) -> bool:
    if not name or "\\" in name or name.startswith("/") or name.endswith("/"):
        return False
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return posixpath.normpath(name) == name


def _host_elf_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            header = stream.read(20)
        # Only device ELF (little-endian EM_CUDA) is exempt from host auditing.
        # A host ELF renamed to *.cubin must not bypass the DT_NEEDED gate.
        if path.suffix == ".cubin" and header.startswith(b"\x7fELF\x02\x01") and header[18:20] == b"\xbe\0":
            continue
        if header.startswith(b"\x7fELF") or ".so" in path.suffixes:
            yield path


def _mandatory_gpu_deps(dynamic: str, path) -> list[str]:
    return [f"Host ELF has a mandatory GPU dependency {dep!r} in {path}"
            for dep in _DT_NEEDED_RE.findall(dynamic) if _CUDA_SONAME.fullmatch(posixpath.basename(dep))]


def _audit_host_tree(root: Path) -> list[str]:
    """Build-tree check: unlike an installed wheel, its host RPATHs aren't final yet."""
    if not root.is_dir():
        return [f"Missing host tree: {root}"]
    errors = []
    for path in _host_elf_files(root):
        dynamic = subprocess.check_output(["readelf", "-d", path], text=True, env=_c_locale_env())
        errors.extend(_mandatory_gpu_deps(dynamic, path.relative_to(root)))
    return errors


def _audit_linux_elf_binaries(
    site_dir: Path,
    *,
    check_manylinux_deps: bool,
    platform_tag: str | None = None,
) -> tuple[list[str], list[str]]:
    """Verify RPATH/RUNPATH, architecture, and DT_NEEDED hygiene on Linux ELF shared objects."""
    errors: list[str] = []
    warnings: list[str] = []
    so_files = list(_host_elf_files(site_dir))
    if not so_files:
        return errors, warnings

    readelf = shutil.which("readelf")
    if not readelf:
        return ["Required 'readelf' tool not found; cannot verify ELF RPATH/DT_NEEDED hygiene."], warnings

    hefra_pkg_root = (site_dir / "hefra").resolve()
    libs_dir = site_dir / "hefra" / "_mlir" / "_mlir_libs"
    packaged_lib_names = {p.name for p in libs_dir.iterdir() if p.is_file()} if libs_dir.is_dir() else set()
    non_manylinux_seen: dict[str, set[str]] = {}
    c_env = _c_locale_env()

    for so_path in so_files:
        rel = so_path.relative_to(site_dir).as_posix()
        if platform_tag is not None:
            arch_err = _check_platform_tag_matches_elf(platform_tag, so_path)
            if arch_err:
                errors.append(arch_err)

        probe = subprocess.run(
            [readelf, "-d", str(so_path)],
            env=c_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            errors.append(f"readelf failed for {rel} (exit {probe.returncode}): {probe.stderr.strip()}")
            continue

        errors.extend(_mandatory_gpu_deps(probe.stdout, rel))
        if so_path.name.startswith("libHefraPythonCAPI.so"):
            if _RUNTIME_NAME not in _DT_NEEDED_RE.findall(probe.stdout):
                errors.append(f"Missing direct DT_NEEDED on {_RUNTIME_NAME} in {rel}")
        if so_path.name.startswith("libHefraPythonCAPI.so") or so_path.name == _RUNTIME_NAME:
            if not any("$ORIGIN" in paths.split(":") for paths in _RPATH_RE.findall(probe.stdout)):
                errors.append(f"Missing $ORIGIN search path in {rel}")

        for line in probe.stdout.splitlines():
            rpath_match = _RPATH_RE.search(line)
            if rpath_match:
                raw_rpath = rpath_match.group(1)
                entries = raw_rpath.split(":")
                for entry in entries:
                    if not entry:
                        errors.append(f"ELF RPATH/RUNPATH in {rel} contains empty path segment: [{raw_rpath}]")
                    elif entry == "$ORIGIN":
                        continue
                    elif entry.startswith("$ORIGIN/"):
                        rel_target = entry[len("$ORIGIN/"):]
                        resolved_target = (so_path.parent / rel_target).resolve()
                        if not resolved_target.is_relative_to(hefra_pkg_root):
                            errors.append(
                                f"ELF RPATH/RUNPATH entry in {rel} escapes package root: {entry!r}"
                            )
                    else:
                        errors.append(f"Non-relocatable ELF RPATH/RUNPATH entry in {rel}: {entry!r}")

            needed_match = _DT_NEEDED_RE.search(line)
            if needed_match:
                lib_name = needed_match.group(1)
                if "/" in lib_name or "\\" in lib_name:
                    errors.append(
                        f"Non-relocatable pathname DT_NEEDED entry in {rel}: {lib_name!r}"
                    )
                elif _CUDA_SONAME.fullmatch(lib_name):
                    continue  # Already rejected, never downgrade to a manylinux warning.
                elif lib_name.startswith(_INTERNAL_LIB_PREFIXES):
                    if lib_name not in packaged_lib_names:
                        errors.append(f"Missing internal shared library {lib_name!r} required by {rel}")
                elif lib_name not in _MANYLINUX_CORE_LIBS and not _MANYLINUX_LOADER_RE.fullmatch(lib_name):
                    non_manylinux_seen.setdefault(lib_name, set()).add(rel)

    for lib_name, consumers in sorted(non_manylinux_seen.items()):
        msg = (
            f"External shared library {lib_name!r} (required by {', '.join(sorted(consumers))}) "
            "is outside the manylinux core whitelist; repair in a manylinux container via 'auditwheel repair' "
            "or disable the optional dependency before PyPI release."
        )
        if check_manylinux_deps:
            errors.append(msg)
        else:
            warnings.append(msg)

    return errors, warnings


def _extract_wheel_tag(wheel_text: str) -> str | None:
    tags = [
        line.partition(":")[2].strip()
        for line in wheel_text.splitlines()
        if line.startswith("Tag:")
    ]
    return tags[0] if len(tags) == 1 else None


def verify_wheel(
    wheel_path: Path,
    *,
    repo_root: Path = ROOT,
    allow_non_packaged: bool = False,
    run_smoke_test: bool = True,
    check_elf: bool = True,
    check_manylinux_deps: bool = False,
    cuda_arch: str | None = None,
) -> list[str]:
    """Audit wheel contents, RECORD hashes, licenses, ELF hygiene, and isolated runtime behavior."""
    wheel_path = Path(wheel_path).resolve()
    repo_root_str = str(Path(repo_root).resolve())
    errors: list[str] = []

    with zipfile.ZipFile(wheel_path, mode="r") as zf:
        infos = zf.infolist()
        info_by_name: dict[str, zipfile.ZipInfo] = {}
        seen_normalized: set[str] = set()
        for info in infos:
            if not _is_canonical_zip_member(info.filename):
                errors.append(f"Non-canonical ZIP archive member path: {info.filename!r}")
                continue
            norm = posixpath.normpath(info.filename)
            if info.filename in info_by_name or norm in seen_normalized:
                errors.append(f"Duplicate ZIP archive member: {info.filename}")
            else:
                info_by_name[info.filename] = info
                seen_normalized.add(norm)

        record_candidates = [info for info in infos if info.filename.endswith(".dist-info/RECORD")]
        if len(record_candidates) != 1:
            return [*errors, f"Expected exactly one .dist-info/RECORD entry, found: {[i.filename for i in record_candidates]}"]
        record_info = record_candidates[0]
        record_name = record_info.filename
        dist_info_prefix = record_name.rpartition("/")[0]

        # 1. Symlink, non-packaged layer, and host-path leak scan on physical ZIP entries.
        non_packaged_prefixes = tuple(
            f"hefra/{layer.package}/" for layer in get_layers() if not layer.packaged
        )
        for info in infos:
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                errors.append(f"Wheel contains symlink entry: {info.filename}")
            if not allow_non_packaged and info.filename.startswith(non_packaged_prefixes):
                errors.append(f"Wheel contains non-packaged layer entry: {info.filename}")
            suffix = Path(info.filename).suffix
            basename = Path(info.filename).name
            if suffix in _TEXT_SUFFIXES or basename in _TEXT_BASENAMES:
                text = zf.read(info).decode("utf-8", errors="replace")
                if repo_root_str in text:
                    errors.append(f"Host repository path leaked into wheel text entry: {info.filename}")

        # 2. Strict RECORD audit (no duplicates, self-row empty, exact digest & size per physical ZipInfo).
        record_rows = list(csv.reader(io.StringIO(zf.read(record_info).decode("utf-8"))))
        recorded_map: dict[str, tuple[str, str]] = {}
        for row in record_rows:
            if len(row) != 3:
                errors.append(f"Malformed RECORD row: {row!r}")
                continue
            member_name, digest, size = row
            if member_name in recorded_map:
                errors.append(f"Duplicate RECORD row: {member_name}")
                continue
            recorded_map[member_name] = (digest, size)

        if set(recorded_map) != set(info_by_name):
            missing = sorted(set(info_by_name) - set(recorded_map))
            extra = sorted(set(recorded_map) - set(info_by_name))
            errors.append(f"RECORD entries mismatch archive (missing={missing}, extra={extra})")

        self_row = recorded_map.get(record_name)
        if self_row is not None and self_row != ("", ""):
            errors.append(f"RECORD self-row must have empty hash and size, got {self_row!r}")

        for info in infos:
            if info.filename == record_name:
                continue
            expected = recorded_map.get(info.filename)
            if expected is None:
                continue
            data = zf.read(info)
            actual = (_sha256_record_digest(data), str(len(data)))
            if expected != actual:
                errors.append(
                    f"RECORD digest/size mismatch for {info.filename}: expected {expected}, got {actual}"
                )

        # 3. Required third-party license notices & Core Metadata 2.4 License-File header check.
        for lic_name in _REQUIRED_LICENSE_FILES:
            lic_entry = f"{dist_info_prefix}/licenses/{lic_name}"
            lic_info = info_by_name.get(lic_entry)
            if lic_info is None or not zf.read(lic_info).strip():
                errors.append(f"Missing or empty third-party license notice in wheel: {lic_entry}")
        metadata_info = info_by_name.get(f"{dist_info_prefix}/METADATA")
        if metadata_info is not None:
            meta_text = zf.read(metadata_info).decode("utf-8", errors="replace")
            for line in meta_text.splitlines():
                if not line:
                    break
                if line.startswith("License-File:"):
                    lic_ref = line.partition(":")[2].strip()
                    if lic_ref.startswith("licenses/"):
                        errors.append(
                            f"METADATA License-File must be relative to .dist-info/licenses/: {lic_ref!r}"
                        )

        # 4. Strict manifest, tag consistency, & advertised artifact verification.
        manifest_entry = f"hefra/_mlir/{bundle_manifest.BUNDLE_MANIFEST_NAME}"
        manifest: dict | None = None
        if manifest_entry not in info_by_name:
            errors.append(f"Missing bundle manifest in wheel: {manifest_entry}")
        else:
            try:
                raw_manifest = json.loads(zf.read(info_by_name[manifest_entry]).decode("utf-8"))
                manifest = bundle_manifest.validate_bundle_manifest_payload(raw_manifest, manifest_entry)
            except (ValueError, BuildError) as error:
                errors.append(f"Invalid bundle manifest in wheel: {error}")

        wheel_plat_tag: str | None = None
        if manifest is not None:
            roots = _installed_roots(manifest).union(_WHEEL_SOURCE_PACKAGES)
            modules = {f"hefra/{name}" for name in _WHEEL_SOURCE_MODULES}
            for name in info_by_name:
                if name.startswith("hefra/") and name not in modules:
                    root, sep, _ = name.removeprefix("hefra/").partition("/")
                    if not sep or root not in roots:
                        errors.append(f"Unexpected package payload in wheel: {name}")
            required_sources = modules.union(f"hefra/{pkg}/__init__.py" for pkg in _WHEEL_SOURCE_PACKAGES)
            for name in sorted(required_sources - info_by_name.keys()):
                errors.append(f"Missing runtime Python source in wheel: {name}")

            ext_suffix = manifest["python"]["ext_suffix"]
            py_tag = manifest["python"]["py_tag"]
            abi_tag = manifest["python"]["abi_tag"]
            wheel_file_info = info_by_name.get(f"{dist_info_prefix}/WHEEL")
            if wheel_file_info is None:
                errors.append(f"Missing WHEEL metadata file: {dist_info_prefix}/WHEEL")
            else:
                wheel_text = zf.read(wheel_file_info).decode("utf-8")
                wheel_tag = _extract_wheel_tag(wheel_text)
                if wheel_tag is None:
                    errors.append(f"WHEEL file must contain exactly one Tag line:\n{wheel_text.strip()}")
                else:
                    tag_parts = wheel_tag.split("-")
                    if len(tag_parts) != 3 or tag_parts[0] != py_tag or tag_parts[1] != abi_tag:
                        errors.append(
                            f"WHEEL Tag {wheel_tag!r} does not match manifest ABI ({py_tag}-{abi_tag})."
                        )
                    else:
                        wheel_plat_tag = tag_parts[2]
                        try:
                            _validate_platform_tag(wheel_plat_tag)
                        except ValueError as error:
                            errors.append(str(error))

            reg_entry = f"hefra/_mlir/_mlir_libs/_hefraRegistration{ext_suffix}"
            core_entry = f"hefra/_mlir/_mlir_libs/_mlir{ext_suffix}"
            for required in (reg_entry, core_entry, *(f"hefra/{rel}" for rel in _RUNTIME_PAYLOAD)):
                if required not in info_by_name:
                    errors.append(f"Missing runtime artifact in wheel: {required}")

            for ext_id, meta in manifest["extensions"].items():
                if not allow_non_packaged and not meta["packaged"]:
                    errors.append(f"Manifest includes non-packaged extension: {ext_id}")
                wrapper_entry = f"hefra/{meta['package']}/{meta['name']}/__init__.py"
                if wrapper_entry not in info_by_name:
                    errors.append(f"Manifest advertises {ext_id!r}, but wheel lacks {wrapper_entry}")
                if meta["has_native"]:
                    slug = f"{meta['package']}__{meta['name']}"
                    native_entry = f"hefra/_mlir/_mlir_libs/_hefra_ext_{slug}{ext_suffix}"
                    if native_entry not in info_by_name:
                        errors.append(f"Manifest advertises native {ext_id!r}, but wheel lacks {native_entry}")

        # 5. Extract only if ZIP paths are canonical; verify ELF hygiene and isolated smoke test.
        if any("Non-canonical ZIP" in err or "Duplicate ZIP" in err for err in errors):
            return errors

        with tempfile.TemporaryDirectory(prefix="hefra-wheel-verify-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            site_dir = tmp_root / "site"
            site_dir.mkdir()
            zf.extractall(site_dir)
            if manifest is not None:
                errors.extend(_audit_cuda_payloads(site_dir, manifest, cuda_arch))

            if check_elf and sys.platform.startswith("linux"):
                elf_errors, elf_warnings = _audit_linux_elf_binaries(
                    site_dir,
                    check_manylinux_deps=check_manylinux_deps,
                    platform_tag=wheel_plat_tag,
                )
                errors.extend(elf_errors)
                for warning in elf_warnings:
                    print(f"[hefra] Portability note: {warning}", flush=True)

            if run_smoke_test and not errors and manifest is not None:
                current_py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
                soabi = sysconfig.get_config_var("SOABI") or ""
                current_abi_tag = f"{current_py_tag}t" if ("t-" in soabi or soabi.endswith("t")) else current_py_tag
                current_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
                built_py = manifest["python"]
                if (
                    built_py["py_tag"] != current_py_tag
                    or built_py["abi_tag"] != current_abi_tag
                    or built_py["ext_suffix"] != current_suffix
                ):
                    errors.append(
                        f"Cannot run local smoke test: wheel targets "
                        f"({built_py['py_tag']}-{built_py['abi_tag']}, '{built_py['ext_suffix']}'), "
                        f"but current Python is ({current_py_tag}-{current_abi_tag}, '{current_suffix}')."
                    )
                else:
                    run_dir = tmp_root / "run"
                    run_dir.mkdir()
                    env = {"PATH": "", "LC_ALL": "C"}
                    smoke = subprocess.run(
                        [
                            sys.executable, "-I", "-S", "-c", _SMOKE_SCRIPT,
                            str(site_dir), str(run_dir), "1" if allow_non_packaged else "0",
                        ],
                        cwd=run_dir,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if smoke.returncode != 0 or "smoke-ok" not in smoke.stdout:
                        errors.append(
                            f"Isolated wheel smoke test failed (exit {smoke.returncode}):\n"
                            f"stdout: {smoke.stdout.strip()}\nstderr: {smoke.stderr.strip()}"
                        )

    return errors


def build_wheel(
    *,
    output_dir: Path,
    build_dir: Path | None = None,
    dialects: str | None = None,
    passes: str | None = None,
    extensions: str = "packaged",
    platform_tag: str | None = None,
    skip_build: bool = False,
    allow_non_packaged: bool = False,
    verify: bool = False,
    check_manylinux_deps: bool = False,
) -> Path:
    effective_plat_tag = _validate_platform_tag(
        platform_tag if platform_tag is not None else default_platform_tag()
    )

    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("Required build tool not found: cmake")

    output_dir = Path(output_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="hefra-cmake-install-") as install_tmp:
        install_prefix = Path(install_tmp) / "install"
        staging_dist = Path(install_tmp) / "dist"

        if skip_build:
            if build_dir is None:
                raise ValueError("--skip-build requires --build-dir.")
            resolved_build_dir = build_dir.resolve()
            _verify_build_dir_belongs_to_checkout(resolved_build_dir, ROOT)
            with build_lock(ROOT / "build"):
                result = subprocess.run(
                    [
                        cmake,
                        "--install", str(resolved_build_dir),
                        "--component", "HefraPythonModules",
                        "--prefix", str(install_prefix),
                    ],
                    cwd=ROOT,
                    check=False,
                )
            if result.returncode != 0:
                raise RuntimeError(f"cmake --install failed (exit {result.returncode}).")
        else:
            # Build and install atomically under a single build_lock acquisition.
            resolved_build_dir = hefra_build.build_native(
                dialects=dialects,
                passes=passes,
                extensions=extensions,
                install_prefix=install_prefix,
            )

        # The CMake cache, not the presence of a .cubin (nor the environment
        # during --skip-build), decides whether device artifacts are legal.
        cuda_arch = None
        cache = resolved_build_dir / "CMakeCache.txt"
        if cache.is_file():
            settings = cache.read_text(encoding="utf-8")
            if re.search(r"^HEFRA_PROFILE:[^=]+=aot-cuda$", settings, re.M):
                arch = re.search(r"^HEFRA_CUDA_ARCH:[^=\n]+=([^\n]*)$", settings, re.M)
                # No arch is legal only if the selected extensions have no kernels.
                cuda_arch = arch[1] if arch else ""
        installed_hefra_dir = install_prefix / "python" / "hefra"
        # Assemble into staging_dist first so failed verification never publishes to output_dir.
        staged_wheel = assemble_wheel(
            repo_root=ROOT,
            installed_hefra_dir=installed_hefra_dir,
            output_dir=staging_dist,
            platform_tag=effective_plat_tag,
            allow_non_packaged=allow_non_packaged,
            cuda_arch=cuda_arch,
        )

        if verify:
            errors = verify_wheel(
                staged_wheel,
                repo_root=ROOT,
                cuda_arch=cuda_arch,
                allow_non_packaged=allow_non_packaged,
                run_smoke_test=True,
                check_elf=True,
                check_manylinux_deps=check_manylinux_deps,
            )
            if errors:
                details = "\n  - ".join(errors)
                raise RuntimeError(f"Wheel verification failed:\n  - {details}")

        output_dir.mkdir(parents=True, exist_ok=True)
        final_wheel = output_dir / staged_wheel.name
        tmp_publish: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{staged_wheel.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_handle:
                tmp_publish = Path(tmp_handle.name)
            shutil.copy2(staged_wheel, tmp_publish)
            os.chmod(tmp_publish, 0o644)
            os.replace(tmp_publish, final_wheel)
        finally:
            if tmp_publish is not None:
                tmp_publish.unlink(missing_ok=True)

    print(f"[hefra] Built wheel: {final_wheel}", flush=True)
    if verify:
        print(
            f"[hefra] Local wheel verification passed (host integrity + isolated runtime smoke): {final_wheel.name}",
            flush=True,
        )
    return final_wheel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-host-tree", type=Path, help="Only check build-tree host ELF files for mandatory GPU dependencies")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist", help="Directory to write the .whl file")
    parser.add_argument("--build-dir", type=Path, help="Existing CMake build directory (used with --skip-build)")
    parser.add_argument("--dialects", help="Comma-separated upstream dialects (default: all)")
    parser.add_argument("--passes", help="Comma-separated upstream passes (default: all)")
    parser.add_argument(
        "--extensions",
        default="packaged",
        help="Extension selection to package (default: 'packaged')",
    )
    parser.add_argument(
        "--platform-tag",
        help="Override host PEP 427 platform tag (manylinux/musllinux tags must be assigned by auditwheel)",
    )
    parser.add_argument("--skip-build", action="store_true", help="Reuse --build-dir without running build_native()")
    parser.add_argument(
        "--allow-non-packaged",
        action="store_true",
        help="Allow packaging extensions from layers marked packaged=False (not for PyPI releases)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Audit RECORD/licenses/ELF RPATH/DT_NEEDED and run an isolated host runtime smoke test before publishing",
    )
    parser.add_argument(
        "--check-manylinux-deps",
        action="store_true",
        help="With --verify on Linux, fail if any external DT_NEEDED library is outside the manylinux core whitelist",
    )
    args = parser.parse_args(argv)
    try:
        if args.audit_host_tree:
            errors = _audit_host_tree(args.audit_host_tree)
            for error in errors:
                print(error, file=sys.stderr)
            return int(bool(errors))
        build_wheel(
            output_dir=args.output_dir,
            build_dir=args.build_dir,
            dialects=args.dialects,
            passes=args.passes,
            extensions=args.extensions,
            platform_tag=args.platform_tag,
            skip_build=args.skip_build,
            allow_non_packaged=args.allow_non_packaged,
            verify=args.verify,
            check_manylinux_deps=args.check_manylinux_deps,
        )
    except (RuntimeError, OSError, ValueError) as error:
        print(f"[hefra] Wheel build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
