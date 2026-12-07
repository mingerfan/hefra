"""Construction and inspection of registered MLIR port types and attributes."""
from ..dsl.native import _attr as attr, _encoded
from ..mlir import inspect_type as info, inspect_attr, ir


def ct_type(ctx='ctx0', keyset='ks0', ncomp=2, level=None, scale=None):
    return _encoded('ct', ctx, keyset=keyset, ncomp=ncomp, level=level, scale=scale)


def pt_type(ctx='ctx0', level=None, scale=None):
    return _encoded('pt', ctx, level=level, scale=scale)


def crypto_attr(context):
    return ir.Attribute.parse(f'#fhe.crypto_context<{attr(context.to_dict())}>')


def unpack(a):
    if isinstance(a, ir.DictAttr):
        return {item.name: unpack(item.attr) for item in a}
    if isinstance(a, ir.ArrayAttr):
        return [unpack(v) for v in a]
    if isinstance(a, (ir.BoolAttr, ir.FloatAttr, ir.IntegerAttr, ir.StringAttr, ir.FlatSymbolRefAttr)):
        return a.value
    if isinstance(a, (ir.DenseI64ArrayAttr, ir.DenseI32ArrayAttr, ir.DenseIntElementsAttr, ir.DenseFPElementsAttr)):
        return list(a)
    fields = inspect_attr(a)
    if fields is not None:
        return fields
    raise TypeError(f'unexpected Stage 1 attribute: {a}')
