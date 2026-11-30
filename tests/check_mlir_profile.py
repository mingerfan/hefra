"""Run with hefra --passes cse or --dialects none --passes none."""

from importlib.util import find_spec

from hefra.build import selected_components
from hefra.mlir import create_context, ir, passmanager


def rejected_pipeline(name, context):
    try:
        passmanager.PassManager.parse(f"builtin.module({name})", context=context)
    except ValueError as error:
        assert name in str(error), error
    else:
        raise AssertionError(f"{name} was unexpectedly registered")


selection = selected_components()
with create_context() as context:
    rejected_pipeline("canonicalize", context)
    if set(selection["passes"]) == {"cse"}:
        text = """module {
          func.func @dedup(%x: i32, %y: i32) -> (i32, i32) {
            %a = arith.muli %x, %y : i32
            %b = arith.muli %x, %y : i32
            return %a, %b : i32, i32
          }
        }"""
        module = ir.Module.parse(text)
        assert str(module).count("arith.muli") == 2
        passmanager.PassManager.parse("builtin.module(cse)").run(module.operation)
        assert module.operation.verify()
        assert str(module).count("arith.muli") == 1
        print("cse-only: official PassManager ran CSE; canonicalize rejected")
    else:
        assert not selection["dialects"] and not selection["passes"]
        rejected_pipeline("cse", context)
        assert ir.Module.parse("module {}").operation.verify()
        assert find_spec("hefra._mlir.dialects.arith") is None
        assert find_spec("hefra._mlir.dialects.func") is None
        try:
            ir.Module.parse("module { func.func private @x() }")
        except ir.MLIRError as error:
            assert "func" in str(error), error
        else:
            raise AssertionError("func was unexpectedly registered")
        print("empty profile: upstream passes, func and Python wrappers absent")
