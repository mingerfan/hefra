"""Compose upstream, example C++, and local Python passes in one pipeline."""

from importlib import import_module
from pathlib import Path

from hefra.mlir import create_context, ir, passmanager

from passes import check_result, count_multiplications


def main() -> None:
    name = "hefra._mlir._mlir_libs._hefraExamplePasses"
    try:
        extension = import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise SystemExit(
            "Run this example with `uv run hefra --example-passes --passes cse examples/cse_demo/run.py`."
        ) from None
    extension.register_passes()
    source = Path(__file__).with_name("input.mlir").read_text(encoding="utf-8")
    with create_context() as context:
        # MLIR 23.1.6 does not support cloning Python passes.
        context.enable_multithreading(False)
        module = ir.Module.parse(source)
        before = count_multiplications(module.operation)
        if before != 2:
            raise RuntimeError(f"expected 2 arith.muli before CSE, found {before}")

        pipeline = passmanager.PassManager.parse("builtin.module(cse,hefra-mark)")
        # Add the generic callable to the top-level manager. Explicitly setting
        # op_name="builtin.module" fails scheduling with MLIR 23.1.6.
        pipeline.add(check_result)
        pipeline.run(module.operation)
        module.operation.verify()

        if "demo.checked" not in module.operation.attributes:
            raise RuntimeError("the local Python pass did not mark the module")
        after = count_multiplications(module.operation)
        print(f"arith.muli count: {before} -> {after}")
        print("Optimized module:")
        print(module)


if __name__ == "__main__":
    main()
