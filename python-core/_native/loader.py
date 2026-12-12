"""Load one native MLIR profile per process, without build tools in a wheel."""

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
import sysconfig
from threading import RLock
from types import ModuleType

from ..layers import layer_by_package
from .errors import BuildError
from .manifest import BUNDLE_MANIFEST_NAME, manifest_selection, read_bundle_manifest, read_bundle_manifest_raw

PACKAGE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PreparedBuild:
    build_dir: Path
    dialects: str | None
    passes: str | None
    extensions_arg: str | None
    script_extension: str | None
    extra_extensions: tuple[str, ...]
    components: dict
    extensions: dict
    packaged: bool = False
    profile: str = "default"


_native_lock = RLock()
_prepared: PreparedBuild | None = None
_native: ModuleType | None = None


def _registration_filename() -> str:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    return f"_hefraRegistration{suffix}"


def installed_bundle_root(package_dir: Path | None = None) -> Path | None:
    """Return the package directory if Hefra is installed with a prebuilt native bundle.

    Detects the bundled manifest, a matching registration binary, or any
    foreign-ABI ``_hefraRegistration*`` binary so an incomplete or
    ABI-mismatched wheel is diagnosed as a broken installation rather than
    falling back to editable CMake builds.
    """
    base = Path(package_dir) if package_dir is not None else PACKAGE_DIR
    manifest_path = base / "_mlir" / BUNDLE_MANIFEST_NAME
    if manifest_path.is_file():
        return base
    libs_dir = base / "_mlir" / "_mlir_libs"
    if libs_dir.is_dir() and any(p.is_file() for p in libs_dir.glob("_hefraRegistration*")):
        return base
    return None


def is_packaged_install(package_dir: Path | None = None) -> bool:
    """Return True when running from a prebuilt (non-editable) wheel installation."""
    return installed_bundle_root(package_dir) is not None


def extension_layer_directory(package: str) -> str | None:
    """Resolve an extension namespace without loading the native library."""
    installed_root = installed_bundle_root()
    if installed_root is not None:
        layers = read_bundle_manifest_raw(installed_root)["layers"]
        return next((layer["directory"] for layer in layers if layer["package"] == package), None)
    layer = layer_by_package().get(package)
    return layer.directory if layer is not None else None


def selected_components() -> dict:
    """Return the active component selection, even before the first build/load."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.components
        installed_root = installed_bundle_root()
        if installed_root is not None:
            components_sel, _ = read_bundle_manifest(installed_root)
            return components_sel
        from .._build.build import _current_selection

        components_sel, _ = _current_selection()
        return components_sel


def selected_extensions() -> dict:
    """Return the active extension selection, even before the first build/load."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.extensions
        installed_root = installed_bundle_root()
        if installed_root is not None:
            _, exts_sel = read_bundle_manifest(installed_root)
            return exts_sel
        from .._build.build import _current_selection

        _, exts_sel = _current_selection()
        return exts_sel


def status(message: str) -> None:
    print(f"[hefra] {message}", file=sys.stderr, flush=True)


def registration_path(build_dir: Path) -> Path:
    return bundle_root(build_dir) / "_mlir" / "_mlir_libs" / _registration_filename()


def bundle_root(build_dir: Path) -> Path:
    return build_dir / "mlir-python" / "hefra"


def _check_existing_mlir_modules(expected_mlir_dir: Path, expected_reg: Path) -> ModuleType | None:
    """Validate any pre-existing ``hefra._mlir`` entries in ``sys.modules``.

    Allows harmless namespace-package probes (e.g. ``find_spec("hefra._mlir.ir")``)
    that point at the expected ``_mlir`` directory, while rejecting conflicting
    native runtimes from another build or installation.
    """
    expected_mlir_resolved = expected_mlir_dir.resolve()
    expected_reg_resolved = expected_reg.resolve()
    expected_libs_resolved = expected_reg_resolved.parent

    reg_mod = sys.modules.get("hefra._mlir._mlir_libs._hefraRegistration")
    if reg_mod is not None:
        reg_file = getattr(reg_mod, "__file__", None)
        if not reg_file or Path(reg_file).resolve() != expected_reg_resolved:
            raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
        return reg_mod

    core_mod = sys.modules.get("hefra._mlir._mlir_libs._mlir")
    if core_mod is not None:
        core_file = getattr(core_mod, "__file__", None)
        if not core_file or Path(core_file).resolve().parent != expected_libs_resolved:
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")

    ns_mod = sys.modules.get("hefra._mlir")
    if ns_mod is not None:
        ns_path = getattr(ns_mod, "__path__", None)
        if ns_path is None:
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")
        resolved_entries = [Path(entry).resolve() for entry in ns_path]
        if not resolved_entries or any(entry != expected_mlir_resolved for entry in resolved_entries):
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")

    return None


def _load_packaged_native(installed_root: Path) -> ModuleType:
    global _prepared, _native
    if _native is not None:
        return _native
    raw_manifest = read_bundle_manifest_raw(installed_root)
    expected_reg = installed_root / "_mlir" / "_mlir_libs" / _registration_filename()
    if not expected_reg.is_file():
        built_abi = raw_manifest["python"]["abi_tag"]
        built_suffix = raw_manifest["python"]["ext_suffix"]
        raise BuildError(
            f"Broken prebuilt Hefra installation at {installed_root}: missing native module "
            f"'{expected_reg.name}' (bundle was built for {built_abi} / '{built_suffix}', "
            f"current interpreter expects '{sysconfig.get_config_var('EXT_SUFFIX') or ''}')."
        )
    components_sel, exts_sel = manifest_selection(raw_manifest)

    existing_reg = _check_existing_mlir_modules(installed_root / "_mlir", expected_reg)
    try:
        module = (
            existing_reg
            if existing_reg is not None
            else importlib.import_module("hefra._mlir._mlir_libs._hefraRegistration")
        )
        reg_file = getattr(module, "__file__", None)
        if not reg_file or Path(reg_file).resolve() != expected_reg.resolve():
            raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
        module.register_passes()
    except (ImportError, RuntimeError) as error:
        if existing_reg is None:
            sys.modules.pop("hefra._mlir._mlir_libs._hefraRegistration", None)
        raise BuildError(
            f"Could not load the prebuilt Hefra MLIR bundle at {installed_root}: {error}"
        ) from error
    _prepared = PreparedBuild(
        build_dir=installed_root,
        dialects=None,
        passes=None,
        extensions_arg=None,
        script_extension=None,
        extra_extensions=(),
        components=components_sel,
        extensions=exts_sel,
        packaged=True,
    )
    _native = module
    return module


def load_native() -> ModuleType:
    """Load the registration adapter and register selected upstream passes immediately."""
    global _native
    with _native_lock:
        installed_root = installed_bundle_root()
        if installed_root is not None:
            return _load_packaged_native(installed_root)
        from .._build.build import _current_selection, build_native

        if _prepared is None:
            build_native()
        assert _prepared is not None
        latest_components, latest_exts = _current_selection(
            profile=_prepared.profile,
            dialects=_prepared.dialects,
            passes=_prepared.passes,
            extensions=_prepared.extensions_arg,
            script_extension=_prepared.script_extension,
            extra_extensions=_prepared.extra_extensions,
        )
        if _prepared.components != latest_components or _prepared.extensions != latest_exts:
            raise BuildError("Component or extension descriptions changed; start a new Python process.")
        if _native is not None:
            return _native
        build_dir = _prepared.build_dir
        package_root = str(bundle_root(build_dir))
        expected_reg = registration_path(build_dir)
        existing_reg = _check_existing_mlir_modules(bundle_root(build_dir) / "_mlir", expected_reg)
        package_path = sys.modules["hefra"].__path__
        added_path = package_root not in package_path
        if added_path:
            package_path.insert(0, package_root)
        try:
            module = (
                existing_reg
                if existing_reg is not None
                else importlib.import_module("hefra._mlir._mlir_libs._hefraRegistration")
            )
            reg_file = getattr(module, "__file__", None)
            if not reg_file or Path(reg_file).resolve() != expected_reg.resolve():
                raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
            # Register upstream passes before any extension can register passes,
            # so name conflicts raise Python RuntimeError instead of aborting later.
            module.register_passes()
        except ImportError as error:
            raise BuildError(f"Could not import the Hefra MLIR bundle at {package_root}: {error}") from error
        finally:
            # The loaded namespace package has its own search path, but leave
            # this parent entry in place so namespace recomputation works.
            if added_path and "hefra._mlir" not in sys.modules:
                package_path.remove(package_root)
        _native = module
        return module


def extension_package_dir(package: str) -> Path | None:
    """Ensure the active MLIR bundle is loaded and return the staged/installed subpackage path."""
    load_native()
    assert _prepared is not None
    if _prepared.packaged:
        candidate = _prepared.build_dir / package
        return candidate if candidate.is_dir() else None
    return bundle_root(_prepared.build_dir) / package
