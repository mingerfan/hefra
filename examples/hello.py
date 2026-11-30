"""Optimize arith/func IR with the official MLIR Python bindings.

Run with the Hefra launcher to select dialects and passes. If either arith or
func is missing, print a verified, empty module with a greeting instead.
"""

from hefra import mlir_version
from hefra.build import selected_components
from hefra.mlir import create_context, ir, passmanager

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


def greeting_module() -> ir.Module:
    module = ir.Module.create(loc=ir.Location.unknown())
    module.operation.attributes["hefra.message"] = ir.StringAttr.get("Hello, world!")
    module.operation.verify()
    return module


if __name__ == "__main__":
    print(f"Hello, world! (Hefra / MLIR {mlir_version})")
    components = selected_components()
    print(f"Enabled dialects: {', '.join(components['dialects']) or '(none)'}")
    with create_context():
        if {"arith", "func"} <= components["dialects"].keys():
            passes = [name for name in ("canonicalize", "cse") if name in components["passes"]]
            module = ir.Module.parse(IR)
            print("\nBefore optimization:")
            print(module)

            manager = passmanager.PassManager.parse(f"builtin.module({','.join(passes)})")
            manager.run(module.operation)
            module.operation.verify()
            print(f"\nAfter {' + '.join(passes) or 'an empty pipeline'}:")
            print(module)
        else:
            print(greeting_module())
