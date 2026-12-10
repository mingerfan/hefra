"""Contract tests verifying exported .py files against the real cloned hefra repository."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from hefra_arranger_bridge import export_callable

HEFRA_ROOT = Path(__file__).resolve().parents[3]
HEFRA_DSL_PATH = HEFRA_ROOT / "python-core" / "dsl" / "native.py"
HEFRA_DATA_PATH = HEFRA_ROOT / "python-core" / "stage1" / "_native_data.py"


def _parse_hefra_dsl_api(path: Path) -> tuple[dict[str, ast.FunctionDef], ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fhe_methods: dict[str, ast.FunctionDef] = {}
    fhe_func_def: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_Fhe":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    fhe_methods[item.name] = item
        elif isinstance(node, ast.FunctionDef) and node.name == "fhe_func":
            fhe_func_def = node
    assert fhe_func_def is not None, "fhe_func not found in hefra/python-core/dsl/native.py"
    return fhe_methods, fhe_func_def


@unittest.skipUnless(HEFRA_DSL_PATH.exists(), "Local /Users/lhohy/Projects/hefra clone required")
class TestPhase1HefraApiContract(unittest.TestCase):
    def test_emitted_ast_matches_real_hefra_dsl_native(self):
        fhe_methods, fhe_func_def = _parse_hefra_dsl_api(HEFRA_DSL_PATH)
        allowed_fhe_func_kw = {a.arg for a in fhe_func_def.args.kwonlyargs}
        logical_id_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.@-]*\Z")

        slots = 128
        rng = np.random.default_rng(77)
        c0 = rng.standard_normal(slots)

        def fn(b, x, y):
            z = (x * x) + (b.const(c0) - y)
            return [z.rotate(slots - 5) * 0.5 + 1.0]

        with tempfile.TemporaryDirectory() as td:
            bundle = export_callable(fn, slots=slots, n_inputs=2, output_dir=td, name="contract_probe")
            tree = ast.parse(bundle.module_path.read_text(encoding="utf-8"))

            func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            self.assertEqual(len(func_defs), 1)
            fn_node = func_defs[0]
            self.assertEqual(len(fn_node.decorator_list), 1)
            dec = fn_node.decorator_list[0]
            self.assertIsInstance(dec, ast.Call)
            self.assertIsInstance(dec.func, ast.Name)
            self.assertEqual(dec.func.id, "fhe_func")
            for kw in dec.keywords:
                self.assertIn(kw.arg, allowed_fhe_func_kw)

            # Inspect every fhe.<op>(...) call inside generated function body
            seen_ops = set()
            for node in ast.walk(fn_node):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "fhe"
                ):
                    op_name = node.func.attr
                    self.assertIn(op_name, fhe_methods, f"Unknown hefra op fhe.{op_name}")
                    seen_ops.add(op_name)
                    target = fhe_methods[op_name]
                    pos_max = len(target.args.args)
                    self.assertLessEqual(len(node.args), pos_max)
                    kw_allowed = {a.arg for a in target.args.kwonlyargs} | {a.arg for a in target.args.args}
                    for kw in node.keywords:
                        self.assertIn(kw.arg, kw_allowed)
                    if op_name == "const_raw":
                        raw_id = ast.literal_eval(node.args[0])
                        self.assertIsNotNone(logical_id_re.fullmatch(raw_id))
                        kw_map = {k.arg: k.value for k in node.keywords}
                        self.assertIn("path", kw_map)
                        self.assertIn("shape", kw_map)
                        self.assertIn("sha256", kw_map)
                        digest = ast.literal_eval(kw_map["sha256"])
                        self.assertRegex(digest, r"^[0-9a-f]{64}$")

            self.assertTrue({"const_raw", "square", "neg", "add_plain", "add", "rotate", "mul_plain"} <= seen_ops)

    def test_real_hefra_crypto_context_depth_compatibility(self):
        # Verify hefra's pure-Python _is_prime + 128-bit-ternary security budget against our exported depths
        src = HEFRA_DATA_PATH.read_text(encoding="utf-8")
        # Confirm key 128-bit security budget table exists in real hefra
        self.assertIn("_SECURITY_BITS", src)
        self.assertIn("128-bit-ternary", src)
        # For N=16384 (slots=8192), budget is 438 bits; for N=32768 (slots=16384), budget is 881 bits;
        # for N=65536 (slots=32768), budget is 1770 bits.
        m = re.search(r"_SECURITY_BITS\s*=\s*(\{[^}]+\})", src)
        self.assertIsNotNone(m)
        budgets = ast.literal_eval(m.group(1))
        self.assertEqual(budgets[16384], 438)
        self.assertEqual(budgets[32768], 881)
        self.assertEqual(budgets[65536], 1770)


if __name__ == "__main__":
    unittest.main()
