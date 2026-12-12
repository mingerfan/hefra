"""Source-level guards for the v0 layer boundaries and frozen formats."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re
import tomllib

import pytest

from hefra._build.check_extension import check_extension_sources, strip_cpp_comments
from hefra._build.extensions import resolve_and_load_extensions
from hefra.hw import load_query
from hefra.layers import _RESERVED_HEFRA_PACKAGES
from hefra.stage2._inspect import HEADER, TOC_ENTRY

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "targets"
BENCHMARKS = ("bsgs_conv_block", "resnet20_stage", "resnet20_staged")
RETIRED_S0 = ('single_track', '_single_track_lower', '_single_track_emit', '_single_track_runtime')


def test_single_track_compiler_sources():
    core = ROOT / 'python-core'
    retired = ['dsl/_reference.py', 'codegen', 'runtime_bridge.py',
               *(f'{name}.py' for name in RETIRED_S0),
               *(f'stage1/{name}.py' for name in ('ir', 'passes', 'evaluator', 'custom_call')),
               *(f'stage2/{name}.py' for name in ('ir', 'bundle_emit', 'pipeline', 'sharding',
                                                  'encode_plan', 'scheduler', 'fusion'))]
    assert not [name for name in retired if (core / name).exists()]
    assert not (ROOT / 'tests' / 'test_m1_m2_gpu_runtime.py').exists()
    packages = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['setuptools']['packages']
    assert not any(name == 'hefra.codegen' or name.startswith('hefra.codegen.') for name in packages)
    for path in core.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            data = path.read_bytes()
            assert b'HVM0' not in data, path
            assert not re.search(rb'\bdef\s+(parse_mlir|print_mlir)\s*\(', data), path


def test_no_retired_compiler_imports():
    retired = ('hefra.runtime_bridge', 'hefra.codegen', *(f'hefra.{name}' for name in RETIRED_S0))
    for root, prefix in ((ROOT / 'python-core', 'hefra'), (ROOT / 'benchmarks', 'benchmarks')):
        for path in sorted(root.rglob('*.py')):
            if '__pycache__' in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            package = '.'.join((prefix, *path.parent.relative_to(root).parts))
            for line, module in _imported_modules(tree, package):
                assert not any(module == name or module.startswith(name + '.') for name in retired), (
                    f"{path.relative_to(ROOT)}:{line}: imports retired compiler module ({module})"
                )


def test_python_does_not_emit_cuda_kernel_source():
    # Audit code may name toolchains, static .cu inputs, and ELF/PTX formats.
    # What must not come back is a kernel *body* in Python (including via
    # f-strings/templates), or either entry point of the retired compiler.
    kernel_syntax = re.compile(r'\b(?:__global__|__device__)\b|\b(?:threadIdx|blockIdx)\s*\.'
                               r'|\.visible\s+\.entry\b|\.reg\s+\.(?:[usbf]\d+|pred)\b')
    for path in (ROOT / 'python-core').rglob('*'):
        if path.suffix not in ('.py', '.j2'):
            continue
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.j2':
            assert not kernel_syntax.search(text), path.relative_to(ROOT)
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                assert node.name not in {'generate_cuda_source', 'compile_cuda'}, (path, node.lineno)
            elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
                value = node.value.decode('ascii', 'ignore') if isinstance(node.value, bytes) else node.value
                assert not kernel_syntax.search(value), (path.relative_to(ROOT), node.lineno)


def test_rns_poly_has_only_logical_fields():
    td = ROOT / "include/hefra/Dialect/RNS/RNSDialect.td"
    text = strip_cpp_comments(td.read_text(encoding="utf-8"))
    declaration = re.search(r"\bdef\s+RNS_Poly\s*:\s*([^;]+);", text)
    assert declaration, "missing !rns.poly definition"
    # Pin field types as well as names/order: even a renamed storage field is invalid.
    assert re.fullmatch(
        r'RNS_Type\s*<\s*"Poly"\s*,\s*"poly"\s*,\s*\(\s*ins\s+'
        r'"::mlir::FlatSymbolRefAttr"\s*:\s*\$ctx\s*,\s*'
        r'RNS_BasisParam\s*:\s*\$basis\s*,\s*RNS_Keyword\s*:\s*\$domain\s*\)\s*>\s*',
        declaration[1],
    ), declaration[0]


@pytest.mark.parametrize(
    ("c_type", "codec", "wire_format"),
    [("HefraBundleHeader", HEADER, "<4sHHQQII32s"), ("HefraTocEntry", TOC_ENTRY, "<IIQQII32s")],
)
def test_bundle_wire_layout(c_type, codec, wire_format):
    header = ROOT / "include/hefra/BundleFormat.h"
    text = strip_cpp_comments(header.read_text(encoding="utf-8"))
    # The header's static assertions enforce these sizes when compiled (see test_abi_layout.py).
    size = re.search(rf"\bHEFRA_BUNDLE_ASSERT\s*\(\s*sizeof\s*\(\s*{c_type}\s*\)\s*==\s*(\d+)\s*,", text)
    assert size, f"missing size assertion for {c_type}"
    assert int(size[1]) == codec.size == 64
    assert codec.format == wire_format


def test_public_core_names_are_reserved():
    names = {
        path.name if path.is_dir() else path.stem
        for path in (ROOT / "python-core").iterdir()
        if path.is_dir() or (path.is_file() and path.suffix == ".py")
    }
    public = {name for name in names if not name.startswith("_") and name.isidentifier()}
    assert not (missing := public - _RESERVED_HEFRA_PACKAGES), sorted(missing)


def test_negation_fold_is_opt_in_l2():
    ext = 'benchmarks/single_track_neg_opt'
    entry = resolve_and_load_extensions(ROOT, selection=ext)[ext]
    assert entry['pass_prefix'] == 'bench-single-track-neg-opt-'
    assert entry['has_passes'] and not entry['packaged']
    assert not (errors := check_extension_sources(entry)), '\n'.join(errors)


def test_packaged_host_summary_is_host_function_only():
    entry = resolve_and_load_extensions(ROOT, selection="packaged")["extensions/hefra_host_summary"]
    expected = dict(packaged=True, has_native=True, has_passes=False, has_host_funcs=True, has_cuda_kernels=False)
    assert {key: entry[key] for key in expected} == expected
    assert not (errors := check_extension_sources(entry)), "\n".join(errors)


@pytest.mark.parametrize("path", sorted(TARGETS.rglob("*.toml")), ids=lambda path: path.name)
def test_target_toml_loads(path):
    if path == TARGETS / "default_profile.toml":
        # This file is a cost profile, not a hardware topology.
        load_query(TARGETS / "1x_a800_pcie.toml", profile_path=path)
    else:
        load_query(path)


def _imported_modules(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            # Include direct calls such as importlib.import_module("hefra.bench.other").
            if ((isinstance(node.func, ast.Name) and node.func.id in {"__import__", "import_module"})
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")):
                name = node.args[0]
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    yield node.lineno, name.value


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_benchmark_has_no_cross_benchmark_imports(benchmark):
    directory = ROOT / "benchmarks" / benchmark
    sources = sorted(directory.rglob("*.py"))
    assert sources, f"no sources found for {benchmark}"
    peers = set(BENCHMARKS) - {benchmark}
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        package = ".".join(("hefra", "bench", benchmark, *path.parent.relative_to(directory).parts))
        for line, module in _imported_modules(tree, package):
            target = module.removeprefix("hefra.bench.").removeprefix("benchmarks.").split(".", 1)[0]
            assert target not in peers, f"{path.relative_to(ROOT)}:{line}: imports sibling {module}"
