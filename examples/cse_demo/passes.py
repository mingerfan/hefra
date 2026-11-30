"""The demo's local Python pass, added directly to its pass manager."""

from hefra.mlir import ir, passmanager


def count_multiplications(operation: ir.Operation) -> int:
    count = 0

    def visit(op: ir.Operation) -> ir.WalkResult:
        nonlocal count
        if op.name == "arith.muli":
            count += 1
        return ir.WalkResult.ADVANCE

    operation.walk(visit)
    return count


def check_result(module: ir.Operation, pass_: passmanager.ExternalPass) -> None:
    """Check that CSE and cse-demo-mark ran, then mark the module ourselves."""
    count = count_multiplications(module)
    if count != 1:
        module.location.emit_error(f"expected 1 arith.muli after CSE, found {count}")
        pass_.signal_pass_failure()
        return
    if "hefra.marked" not in module.attributes:
        module.location.emit_error("expected the cse-demo-mark pass to mark the module")
        pass_.signal_pass_failure()
        return
    module.attributes["demo.checked"] = ir.UnitAttr.get()
