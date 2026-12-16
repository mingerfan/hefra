"""One closed mixed-IR boundary: a prelowered ciphertext negation.

The public entry comes first. Its typed call goes to a private FHE signature
which explicitly names the private RNS definition. The signature is not a
Route A template, a logical import, or an authorization to run arbitrary IR.
"""
from ..mlir import ir, passmanager
from ._native_data import require
from ._native_mlir import attr, info


_SLOT = '__hefra_neg_slot'
_BODY = '__hefra_neg_rns'
_LINK = 'hefra.neg_island'


def _header(symbol, ty):
    return {'sym_name': attr(symbol), 'sym_visibility': attr('private'),
            'function_type': ir.TypeAttr.get(ir.FunctionType.get([ty], [ty]))}


def _slot(ty):
    return _header(_SLOT, ty) | {_LINK: ir.FlatSymbolRefAttr.get(_BODY)}


def _record(index):
    return [dict(op='fhe.neg', index=index, signature=_SLOT, implementation=_BODY)]


def has_island(module):
    return any(_LINK in fn.attributes for fn in module.body.operations)


def make_neg_island(module):
    """Lower only the first negation, using the registered port converter."""
    main = module.body.operations[0].operation
    block = main.regions[0].blocks[0]
    site = next(((i, op.operation) for i, op in enumerate(block.operations) if op.operation.name == 'fhe.neg'), None)
    require(site is not None, 'prelower_neg requires a planned fhe.neg')
    index, old = site
    ty = old.result.type
    scratch = ir.Module.create()
    scratch.operation.attributes['fhe.crypto_context'] = module.operation.attributes['fhe.crypto_context']
    with ir.InsertionPoint(scratch.body):
        fn = ir.Operation.create('func.func', regions=1, attributes=_header(_BODY, ty))
        body = fn.regions[0].blocks.append(ty)
        with ir.InsertionPoint(body):
            neg = ir.Operation.create('fhe.neg', operands=[body.arguments[0]], results=[ty])
            ir.Operation.create('func.return', operands=[neg.result])
    passmanager.PassManager.parse('builtin.module(hefra-convert-fhe-to-rns)').run(scratch.operation)
    with ir.InsertionPoint(module.body):
        ir.Operation.create('func.func', regions=1, attributes=_slot(ty))
        scratch.body.operations[0].operation.clone()
    call = ir.Operation.create('func.call', operands=list(old.operands), results=[ty],
                               attributes={'callee': ir.FlatSymbolRefAttr.get(_SLOT)}, ip=ir.InsertionPoint(old))
    old.result.replace_all_uses_with(call.result)
    old.erase()
    module.operation.verify()
    return _record(index)


def _checked(module, context, *, converted):
    """Prove the implementation, including *which* component each edge uses."""
    module.operation.verify()
    funcs = [op.operation for op in module.body.operations]
    require(all(f.name == 'func.func' for f in funcs)
            and [len(f.regions[0].blocks) for f in funcs] == [1, 0, 1], 'invalid neg island layout')
    main, slot, impl = funcs
    sites = [(i, op.operation) for i, op in enumerate(main.regions[0].blocks[0].operations)
             if op.operation.name == 'func.call']
    require(len(sites) == 1, 'expected a single neg island call')
    index, call = sites[0]
    unknown = ir.Location.unknown()
    require(call.location == slot.location == impl.location == unknown
            and dict(call.attributes.items()) == {'callee': ir.FlatSymbolRefAttr.get(_SLOT)}
            and len(call.operands) == len(call.results) == 1 and call.operands[0].type == call.result.type
            and dict(slot.attributes.items()) == _slot(call.result.type), 'invalid neg island signature')
    body = impl.regions[0].blocks[0]
    require(len(body.arguments) == 1 and body.arguments[0].location == unknown, 'invalid neg island argument')
    arg = body.arguments[0]
    port = info(arg.type)
    require(port and port['kind'] == 'rns.ct' and port['domain'] == 'ntt'
            and dict(impl.attributes.items()) == _header(_BODY, arg.type), 'invalid neg island implementation type')
    if converted:
        require(call.result.type == arg.type, 'converted island port mismatch')
    else:
        fhe = info(call.result.type)
        require(fhe and fhe['kind'] == 'fhe.ct' and type(fhe['level']) is int
                and 0 <= fhe['level'] < len(context.basis_at_level)
                and tuple(port['basis']) == context.basis_at_level[fhe['level']]
                and all(fhe[k] == port[k] for k in ('ctx', 'keyset', 'ncomp', 'scale_bits')),
                'FHE/RNS island port mismatch')
    ops = [view.operation for view in body.operations]
    require([op.name for op in ops] == ['rns.ct_unpack', *(['rns.poly_neg'] * port['ncomp']),
                                         'rns.ct_pack', 'func.return']
            and all(not op.attributes and not op.regions and op.location == unknown for op in ops),
            'unexpected neg island body')
    unpack, *negs, pack, ret = ops
    require(unpack.operands[0] == arg and tuple(op.operands[0] for op in negs) == tuple(unpack.results)
            and tuple(pack.operands) == tuple(op.result for op in negs) and tuple(ret.operands) == (pack.result,),
            'neg island does not implement componentwise negation')
    return index, call, slot, impl


def recover_neg(module, context):
    """Recover the proven mathematical operation on a disposable Gate 1A copy."""
    index, call, slot, impl = _checked(module, context, converted=False)
    neg = ir.Operation.create('fhe.neg', operands=list(call.operands), results=[call.result.type], ip=ir.InsertionPoint(call))
    call.result.replace_all_uses_with(neg.result)
    call.erase()
    slot.erase()
    impl.erase()
    return _record(index)


def inline_planned_islands(module, context):
    """Consume the actual RNS body after normal C++ port conversion."""
    if not has_island(module):
        return
    _, call, slot, impl = _checked(module, context, converted=True)
    body = impl.regions[0].blocks[0]
    body.arguments[0].replace_all_uses_with(call.operands[0])
    *ops, ret = [view.operation for view in body.operations]
    for op in ops:
        op.move_before(call)
    call.result.replace_all_uses_with(ret.operands[0])
    call.erase()
    slot.erase()
    impl.erase()
    # Recover the direct component edges the native patterns would have used.
    for view in list(module.body.operations[0].regions[0].blocks[0].operations):
        op = view.operation
        if op.name != 'rns.ct_unpack' or not isinstance(op.operands[0], ir.OpResult):
            continue
        pack = op.operands[0].owner.operation
        if pack.name == 'rns.ct_pack':
            for dst, src in zip(op.results, pack.operands, strict=True):
                dst.replace_all_uses_with(src)
            op.erase()
    module.operation.verify()
