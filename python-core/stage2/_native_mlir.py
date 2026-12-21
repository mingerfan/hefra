"""MLIR construction and single-block host IR helpers for Stage 2."""

from ..mlir import ir


def _require(test, message):
    if not test:
        raise ValueError(f"Stage 2 host IR: {message}")


def _op(name, operands=(), results=(), *, regions=0, **attrs):
    _require(ir.Context.current.is_registered_operation(name), f"operation is not registered: {name}")
    # MLIR's sequence views yield temporary wrappers. The native binding borrows
    # PyValue*/PyType*; keep their owners alive until Operation.create returns.
    return ir.Operation.create(name, operands=tuple(operands), results=tuple(results), regions=regions, attributes=attrs)


def _integer(n, width=64):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), n)


def _constant(n, ty):
    return _op("arith.constant", results=[ty], value=ir.IntegerAttr.get(ty, n)).result


def _name(op):
    name = op.operation.name
    _require(op.context.is_registered_operation(name), f"unregistered operation {name}")
    return name


def _block(op):
    _require(len(op.regions) == 1 and len(op.regions[0].blocks) == 1, f"expected single block in {_name(op)}")
    return op.regions[0].blocks[0]


def _host(module):
    funcs = []
    for op in module.body.operations:
        name = _name(op)
        if name == "func.func":
            funcs.append(op.operation)
        else:
            _require(name == "flow.executable", f"unsupported top-level {name}")
    _require(len(funcs) == 1, "expected one host function")
    return funcs[0]


def _new_host_stage(source, inputs, results, arg_attrs=None):
    """Keep the actual device symbol table alongside the lowered host."""
    module = ir.Module.create()
    if "rns.crypto_context" in source.operation.attributes:
        module.operation.attributes["rns.crypto_context"] = source.operation.attributes["rns.crypto_context"]
    with ir.InsertionPoint(module.body):
        for op in source.body.operations:
            if _name(op) == "flow.executable":
                op.operation.clone()
        fn = _op("func.func", regions=1, sym_name=_host(source).attributes["sym_name"],
                 function_type=ir.TypeAttr.get(ir.FunctionType.get(inputs, results)))
        if arg_attrs is not None:
            fn.attributes["arg_attrs"] = ir.ArrayAttr.get(arg_attrs)
    return module, ir.Block.create_at_start(fn.regions[0], inputs)


def _number(value):
    _require(isinstance(value, ir.OpResult) and _name(value.owner) == "arith.constant",
             "expected value defined by arith.constant")
    attr = value.owner.attributes["value"]
    _require(isinstance(attr, ir.IntegerAttr), "expected static integer constant")
    return int(attr)
