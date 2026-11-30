"""Run with hefra --passes cse or --dialects none --passes none."""

import importlib.util

from hefra import UnsupportedComponentError, run_passes
from hefra.build import selected_components
from hefra.mlir import create_context, ir, passmanager


def rejected_pipeline(name, context):
    try:
        passmanager.PassManager.parse(f"builtin.module({name})", context=context)
    except (ValueError, ir.MLIRError) as error:
        assert name in str(error), error
    else:
        raise AssertionError(f"{name} was unexpectedly registered")


selection = selected_components()
with create_context() as context:
    empty = ir.Module.parse("module {}")
    passmanager.PassManager.parse("builtin.module(hefra-mark)").run(empty.operation)
    assert "hefra.marked" in empty.operation.attributes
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
        assert str(module).count("arith.muli") == 1
        assert run_passes(text, ["cse"]).count("arith.muli") == 1
        try:
            run_passes(text, ["canonicalize"])
        except UnsupportedComponentError:
            pass
        else:
            raise AssertionError("The Python facade accepted canonicalize")
        print("cse-only: official PassManager ran CSE and hefra-mark; canonicalize rejected")
    else:
        assert not selection["dialects"] and not selection["passes"]
        rejected_pipeline("cse", context)
        assert importlib.util.find_spec("hefra._mlir.dialects.arith") is None
        assert importlib.util.find_spec("hefra._mlir.dialects.func") is None
        try:
            ir.Module.parse("module { func.func private @x() }")
        except (ValueError, ir.MLIRError):
            pass
        else:
            raise AssertionError("func was unexpectedly registered")
        print("empty profile: hefra-mark ran; upstream passes, func and Python wrappers absent")
