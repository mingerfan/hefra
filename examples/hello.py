"""Optimize arith/func IR with the text API backed by the official bindings.

Run with the Hefra launcher to select dialects and passes. A profile without
arith and func instead prints a verified, empty module with a greeting.
"""

from hefra import build_hello_ir, mlir_version, run_passes
from hefra.build import selected_components

IR = """
module {
  func.func @hello_world() -> i32 {
    %a = arith.constant 20 : i32
    %b = arith.constant 22 : i32
    %sum = arith.addi %a, %b : i32
    func.return %sum : i32
  }
  func.func @cse_demo(%x: i32, %y: i32) -> (i32, i32) {
    %a = arith.muli %x, %y : i32
    %b = arith.muli %x, %y : i32
    func.return %a, %b : i32, i32
  }
}
"""

if __name__ == "__main__":
    print(f"Hello, world! (Hefra / MLIR {mlir_version})")
    components = selected_components()
    print(f"Enabled dialects: {', '.join(components['dialects']) or '(none)'}")
    if {"arith", "func"} <= components["dialects"].keys():
        passes = [name for name in ("canonicalize", "cse") if name in components["passes"]]
        print("\nBefore optimization:")
        print(run_passes(IR))
        print(f"\nAfter {' + '.join(passes) or 'an empty pipeline'}:")
        print(run_passes(IR, passes))
    else:
        print(build_hello_ir())
