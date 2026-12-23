"""Single source of truth for auto-discovered Hefra extension layers."""

from collections.abc import Sequence
from dataclasses import dataclass
import keyword
import re

_CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})

_RESERVED_HEFRA_PACKAGES = frozenset({
    "LayerSpec",
    "UnsupportedComponentError",
    "UnsupportedExtensionError",
    "_mlir",
    "build",
    "cache",
    "check_extension",
    "cli",
    "component_spec",
    "components",
    "dependencies",
    "dsl",
    "extension_spec",
    "extensions",
    "generate",
    "hw",
    "layers",
    "mlir",
    "mlir_version",
    "profiles",
    "slots",
    "stage1",
    "stage2",
    "templates",
})

_DIRECTORY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PASS_PREFIX_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")


def is_valid_identifier(name: str) -> bool:
    """Return True if ``name`` is a valid non-keyword Python and C++ identifier."""
    return (
        isinstance(name, str)
        and _IDENTIFIER_RE.fullmatch(name) is not None
        and not keyword.iskeyword(name)
        and name not in _CPP_KEYWORDS
    )


@dataclass(frozen=True)
class LayerSpec:
    """Declarative specification for one auto-discovered top-level extension layer."""

    directory: str
    package: str
    default_enabled: bool = False
    packaged: bool = False
    auto_expose_py: bool = False
    pass_prefix_template: str = "{hyphen}-"
    ext_func_prefix_template: str = "{name}_"

    def __post_init__(self) -> None:
        if not isinstance(self.directory, str) or not _DIRECTORY_RE.fullmatch(self.directory):
            raise ValueError(f"Invalid layer directory name: {self.directory!r}")
        if not is_valid_identifier(self.package):
            raise ValueError(
                f"Invalid layer package name {self.package!r}: "
                "must be a valid non-keyword Python and C++ identifier."
            )
        if self.package in _RESERVED_HEFRA_PACKAGES:
            raise ValueError(
                f"Layer package name {self.package!r} conflicts with a reserved hefra submodule."
            )
        for field_name in ("default_enabled", "packaged", "auto_expose_py"):
            if type(getattr(self, field_name)) is not bool:
                raise ValueError(f"LayerSpec.{field_name} must be a bool.")
        for field, render, pattern in (
            ("pass_prefix_template", self.default_pass_prefix, _PASS_PREFIX_RE),
            ("ext_func_prefix_template", self.default_ext_func_prefix, _IDENTIFIER_RE),
        ):
            template = getattr(self, field)
            if not isinstance(template, str) or not template:
                raise ValueError(f"Invalid {field}: {template!r}")
            try:
                sample = render("sample_ext")
            except (KeyError, IndexError, AttributeError, ValueError) as error:
                raise ValueError(f"Invalid {field} {template!r}: {error}") from error
            if not pattern.fullmatch(sample):
                raise ValueError(f"LayerSpec.{field} {template!r} produced invalid prefix {sample!r}.")

    def default_ext_func_prefix(self, name: str) -> str:
        return self.ext_func_prefix_template.format(name=name)

    def default_pass_prefix(self, name: str) -> str:
        """Render the default MLIR pass name prefix for extension directory ``name``."""
        return self.pass_prefix_template.format(name=name, hyphen=name.replace("_", "-"))


# Single source of truth for all auto-discovered top-level extension directories.
# Adding a new fixed top-level directory only requires appending a LayerSpec here.
LAYERS: tuple[LayerSpec, ...] = (
    LayerSpec(
        directory="extensions",
        package="ext",
        ext_func_prefix_template="ext_{name}_",
        default_enabled=True,
        packaged=True,
        auto_expose_py=True,
        pass_prefix_template="{hyphen}-",
    ),
    LayerSpec(
        directory="benchmarks",
        package="bench",
        ext_func_prefix_template="bench_{name}_",
        default_enabled=False,
        packaged=False,
        auto_expose_py=False,
        pass_prefix_template="bench-{hyphen}-",
    ),
    LayerSpec(
        directory="apis",
        package="api",
        ext_func_prefix_template="ext_api_{name}_",
        pass_prefix_template="api-{hyphen}-",
    ),
    LayerSpec(
        directory="examples",
        package="example",
        ext_func_prefix_template="example_{name}_",
        default_enabled=False,
        packaged=False,
        auto_expose_py=False,
        pass_prefix_template="{hyphen}-",
    ),
    # Arthas integration: opt-in only, never in default/hoisted/packaged builds or wheels;
    # its own pass/host-function prefixes keep it from colliding with other layers.
    LayerSpec(
        directory="arthas",
        package="arthas",
        ext_func_prefix_template="arthas_{name}_",
        default_enabled=False,
        packaged=False,
        auto_expose_py=False,
        pass_prefix_template="arthas-{hyphen}-",
    ),
)


def validate_layers(layers: Sequence[LayerSpec]) -> tuple[LayerSpec, ...]:
    """Validate and freeze a sequence of layer definitions."""
    frozen = tuple(layers)
    if not frozen:
        raise ValueError("At least one LayerSpec must be registered.")
    seen_dirs: dict[str, LayerSpec] = {}
    seen_pkgs: dict[str, LayerSpec] = {}
    for layer in frozen:
        if not isinstance(layer, LayerSpec):
            raise ValueError(f"Expected LayerSpec, got {type(layer).__name__}")
        if layer.directory in seen_dirs:
            raise ValueError(f"Duplicate layer directory: {layer.directory!r}")
        if layer.package in seen_pkgs:
            raise ValueError(f"Duplicate layer package: {layer.package!r}")
        seen_dirs[layer.directory] = layer
        seen_pkgs[layer.package] = layer
    for layer in frozen:
        other = seen_pkgs.get(layer.directory)
        if other is not None and other is not layer:
            raise ValueError(
                f"Layer directory {layer.directory!r} collides with package name of "
                f"layer {other.directory!r}."
            )
    return frozen


def get_layers(override: Sequence[LayerSpec] | None = None) -> tuple[LayerSpec, ...]:
    """Return validated active layers (reads ``LAYERS`` dynamically for testability)."""
    return validate_layers(LAYERS if override is None else override)


def layer_by_dir(override: Sequence[LayerSpec] | None = None) -> dict[str, LayerSpec]:
    return {layer.directory: layer for layer in get_layers(override)}


def layer_by_package(override: Sequence[LayerSpec] | None = None) -> dict[str, LayerSpec]:
    return {layer.package: layer for layer in get_layers(override)}


def layer_order(override: Sequence[LayerSpec] | None = None) -> dict[str, int]:
    return {layer.directory: idx for idx, layer in enumerate(get_layers(override))}


def layer_directories(override: Sequence[LayerSpec] | None = None) -> tuple[str, ...]:
    return tuple(layer.directory for layer in get_layers(override))


def layer_packages(override: Sequence[LayerSpec] | None = None) -> tuple[str, ...]:
    return tuple(layer.package for layer in get_layers(override))


def default_enabled_layers(override: Sequence[LayerSpec] | None = None) -> tuple[str, ...]:
    return tuple(layer.directory for layer in get_layers(override) if layer.default_enabled)


def packaged_layers(override: Sequence[LayerSpec] | None = None) -> tuple[str, ...]:
    return tuple(layer.directory for layer in get_layers(override) if layer.packaged)
