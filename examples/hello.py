"""Real arith/func IR and passes, with automatic build checks before loading."""

from hefra.dialects import arith, func
from hefra import mlir_version, run_passes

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
    print(f"Enabled dialects: {arith.name}, {func.name}")
    print("\nBefore optimization:")
    print(run_passes(IR))
    print("\nAfter canonicalize + cse:")
    print(run_passes(IR, ["canonicalize", "cse"]))
