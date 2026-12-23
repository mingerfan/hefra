"""Unit tests for scripts/check_merge_gate.py role boundaries and rename handling."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import unittest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_merge_gate.py"
_SPEC = importlib.util.spec_from_file_location("check_merge_gate", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)


class MergeGateTest(unittest.TestCase):
    def test_parse_git_name_status_z_keeps_both_rename_and_copy_endpoints(self):
        payload = (
            b"M\x00benchmarks/bench_a/Pass.cpp\x00"
            b"R100\x00src/Transforms/Passes.cpp\x00benchmarks/bench_a/Copied.cpp\x00"
            b"C090\x00benchmarks/bench_b/Utils.h\x00benchmarks/bench_a/Utils.h\x00"
            b"A\x00benchmarks/bench_a/run.py\x00"
        )
        self.assertEqual(
            gate.parse_git_name_status_z(payload),
            [
                "benchmarks/bench_a/Pass.cpp",
                "src/Transforms/Passes.cpp",
                "benchmarks/bench_a/Copied.cpp",
                "benchmarks/bench_b/Utils.h",
                "benchmarks/bench_a/Utils.h",
                "benchmarks/bench_a/run.py",
            ],
        )

    def test_benchmark_role_allows_only_target_subtree(self):
        self.assertEqual(
            gate.validate_paths_for_role(
                ["benchmarks/bench_a/Pass.cpp", "benchmarks/bench_a/sub/Utils.h"],
                role="benchmark",
                target="bench_a",
            ),
            [],
        )
        for bad in (
            "CMakeLists.txt",
            "cmake/PythonBindings.cmake",
            "src/Transforms/Passes.cpp",
            "python-core/_build/build.py",
            "extensions/shared_opt/Pass.cpp",
            "benchmarks/bench_b/Pass.cpp",
            "benchmarks/README.md",
            "benchmarks/bench_a",
            r"benchmarks\bench_a\literal.txt",
        ):
            with self.subTest(bad=bad):
                errors = gate.validate_paths_for_role([bad], role="benchmark", target="bench_a")
                self.assertEqual(len(errors), 1)
                self.assertTrue(bad in errors[0] or repr(bad) in errors[0], errors[0])

    def test_arthas_role_allows_only_its_slot(self):
        self.assertEqual(
            gate.validate_paths_for_role(
                ["arthas/fast_ntt/hefra_ext.py", "arthas/fast_ntt/Ntt.cu", "arthas/fast_ntt/sub/Ntt.meta.json"],
                role="arthas",
                target="fast_ntt",
            ),
            [],
        )
        for bad in ("arthas/other/x.cu", "arthas/fast_ntt", "arthas/plan_server/tools.py",
                    "python-core/layers.py", "extensions/x/y.cpp", "runtime/cuda/rns_dispatch_kernels.cu"):
            with self.subTest(path=bad):
                errors = gate.validate_paths_for_role([bad], role="arthas", target="fast_ntt")
                self.assertEqual(len(errors), 1)
        for target in (None, "", "plan_server", "planner", "Planner", "bad-name"):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    gate.validate_paths_for_role([], role="arthas", target=target)

    def test_hoist_role_allows_extensions_benchmarks_tests_and_blocks_l0(self):
        self.assertEqual(
            gate.validate_paths_for_role(
                [
                    "extensions/fhe_fuse/Pass.cpp",
                    "benchmarks/bench_a/run.py",
                    "tests/test_extensions.py",
                ],
                role="hoist",
            ),
            [],
        )
        for bad in (
            "CMakeLists.txt",
            "cmake/Components.cmake",
            "include/hefra/Extension.h",
            "src/Dialect/Registration.cpp",
            "python-core/_build/generate.py",
            "pyproject.toml",
            "scripts/check_merge_gate.py",
            r"benchmarks\bench_a\literal.txt",
            r"extensions\opt\literal.txt",
        ):
            with self.subTest(bad=bad):
                errors = gate.validate_paths_for_role([bad], role="hoist")
                self.assertEqual(len(errors), 1)
                self.assertTrue(bad in errors[0] or repr(bad) in errors[0], errors[0])

    def test_affected_benchmarks_includes_all_consumers_when_l1_changes(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "benchmarks" / "consumer_a").mkdir(parents=True)
            (root / "benchmarks" / "consumer_b").mkdir(parents=True)
            self.assertEqual(
                gate.affected_benchmarks(
                    ["extensions/shared_opt/Pass.cpp"],
                    repo_root=root,
                ),
                ["consumer_a", "consumer_b"],
            )

    def test_affected_benchmarks_and_paths_only_cli(self):
        self.assertEqual(
            gate.affected_benchmarks([
                "extensions/opt/Pass.cpp",
                "benchmarks/alpha/run.py",
                "benchmarks/alpha/Pass.cpp",
                "benchmarks/README.md",
                "benchmarks/beta/Pass.cpp",
            ]),
            ["alpha", "beta"],
        )
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(
                gate.main([
                    "--role", "benchmark",
                    "--target", "bench_a",
                    "--paths-only",
                    "--changed-file", "benchmarks/bench_a/Pass.cpp",
                ]),
                0,
            )
            self.assertEqual(
                gate.main([
                    "--role", "benchmark",
                    "--target", "bench_a",
                    "--paths-only",
                    "--changed-file", "CMakeLists.txt",
                ]),
                1,
            )
        self.assertIn("CMakeLists.txt", err.getvalue())


if __name__ == "__main__":
    unittest.main()
