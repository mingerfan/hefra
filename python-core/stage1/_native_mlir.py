"""Construction and inspection of registered MLIR port types and attributes."""
from ..dsl.native import _attr as attr, _encoded
from ..mlir import inspect_attr_readonly, inspect_type_readonly, ir


def info(ty):
    fields = inspect_type_readonly(ty)
    # _native_planned._planned_port pops scale and updates FHE records. These
    # are flat; the RNS consumers only read their basis/active_digits lists.
    if fields is not None and fields['kind'] in ('fhe.ct', 'fhe.pt'):
        return fields.copy()
    return fields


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
    # Only borrow typed records; the mutable builtin containers above (e.g.
    # hefra.recipes, extended by compile_stage1) are always freshly unpacked.
    fields = inspect_attr_readonly(a)
    if fields is not None:
        return fields
    raise TypeError(f'unexpected Stage 1 attribute: {a}')
