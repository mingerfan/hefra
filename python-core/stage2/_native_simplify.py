"""Exact zero propagation on verified, fully typed RNS SSA, before Flow fusion."""
from ..mlir import inspect_type, ir, passmanager, selected_components
from ..stage1._native_contracts import _basis_attr
from ._native_mlir import _block, _host, _op


# All of these send the all-zero polynomial to zero, but some change its
# type. Keep such conversions until a downstream identity makes them dead.
_ZERO_MAPS = {'rns.pt_unpack', 'rns.ntt', 'rns.intt', 'rns.drop_limbs', 'rns.mod_up',
              'rns.mod_raise', 'rns.mod_down', 'rns.rescale_last', 'rns.rescale_basis'}


def _fold_zeros(block, params):
    zero = set()
    # Only remember materializations that do not depend on a zero parameter.
    materialized = {}
    for view in list(block.operations):
        op = view.operation
        name = op.name
        if name == 'rns.encode_ckks':
            if params.encodes_zero(op):
                zero.add(op.result)
            continue
        if name in _ZERO_MAPS:
            if op.operands[0] not in zero:
                continue
            # INTT -> rescale -> NTT of an exact zero is just the projection
            # to the output basis. The ct_pack still carries the new scale.
            out = op.result
            if out.type in materialized:
                out.replace_all_uses_with(materialized[out.type])
                op.erase()
                continue
            if name == 'rns.ntt':
                rescale = op.operands[0].owner
                if getattr(rescale, 'name', None) in ('rns.rescale_last', 'rns.rescale_basis'):
                    inv = rescale.operands[0].owner
                    if getattr(inv, 'name', None) == 'rns.intt':
                        with op.location, ir.InsertionPoint(op):
                            basis = _basis_attr(inspect_type(out.type)['basis'])
                            out = _op('rns.drop_limbs', inv.operands, [out.type], target_basis=basis).result
                        op.result.replace_all_uses_with(out)
                        op.erase()
                        materialized[out.type] = out
            zero.add(out)
            continue
        if name == 'rns.key_switch_inner':
            if all(v in zero for v in list(op.operands)[:-1]):  # last operand is the key
                zero.update(op.results)
            continue
        if name not in ('rns.poly_add', 'rns.poly_sub', 'rns.poly_neg', 'rns.automorphism',
                         'rns.poly_mul', 'rns.poly_madd'):
            continue
        x, *rest = op.operands
        replacement = None
        with op.location, ir.InsertionPoint(op):
            if not rest:
                if x in zero:
                    replacement = x
            elif name == 'rns.poly_madd':
                y, z = rest
                if x in zero or y in zero:
                    replacement = z
                elif z in zero:
                    replacement = _op('rns.poly_mul', [x, y], [op.result.type]).result
            elif name == 'rns.poly_mul':
                y, = rest
                if x in zero or y in zero:
                    # A live result still needs actual storage. Form one zero
                    # in the right basis without loading the zero plaintext.
                    v = y if x in zero else x
                    replacement = materialized.get(v.type)
                    if replacement is None:
                        replacement = _op('rns.poly_sub', [v, v], [op.result.type]).result
                        materialized[v.type] = replacement
                        zero.add(replacement)
            else:
                y, = rest
                if y in zero:
                    replacement = x
                elif x in zero:
                    replacement = y if name == 'rns.poly_add' else _op('rns.poly_neg', [y], [y.type]).result
                elif name == 'rns.poly_sub' and x == y:
                    zero.add(op.result)
                    materialized.setdefault(x.type, op.result)
        if replacement is not None:
            op.result.replace_all_uses_with(replacement)
            op.erase()


def simplify_rns(module, params):
    """Work after Gate 1A/1B: neither recipe anchors nor scale decisions move."""
    passes = selected_components()['passes']
    pipeline = [p for p in ('canonicalize', 'cse') if p in passes]
    if pipeline:
        pm = passmanager.PassManager.parse(f"builtin.module({','.join(pipeline)})")
        pm.run(module.operation)
    block = _block(_host(module))
    _fold_zeros(block, params)
    if pipeline:
        pm.run(module.operation)
    else:
        # Minimal builds without upstream transforms. The verified RNS ops
        # other than opaque calls are pure. Never drop external dispatches.
        for view in reversed(list(block.operations)):
            op = view.operation
            if (op.name.startswith('rns.') and op.name != 'rns.opaque_call' and
                    not any(list(v.uses) for v in op.results)):
                op.erase()
    module.operation.verify()


def cancel_inverse_pairs(module, *, mode='off', stats=None):
    """Cancel bit-exact adjacent ``rns.ntt -> rns.intt`` round-trips on verified SSA.

    Hook frozen for Step 7b.1 (Astra-A). ``mode='off'`` is a strict no-op.
    """
    del module, stats
    if mode not in ('off', 'auto', 'on'):
        raise ValueError(f'unsupported cancel_ntt mode: {mode!r}')
    return 0


def contract_multiply_add_rns(module, *, mode='auto', stats=None):
    """Contract single-use ``rns.poly_mul + rns.poly_add -> rns.poly_madd``.

    Hook frozen for Step 7b.2 (Astra-A). Delegates to the existing SSA contractor.
    """
    del stats
    if mode not in ('off', 'auto', 'static'):
        raise ValueError(f'unsupported madd mode: {mode!r}')
    if mode == 'off':
        return 0
    from ._native_multigpu import contract_multiply_add
    contract_multiply_add(module)
    return 0


def materialize_passthrough(module):
    """Even a pure passthrough must supply a nonempty HDS1 schedule."""
    block = _block(_host(module))
    if len(block.operations) != 1:
        return
    ret = block.operations[-1].operation
    if ret.name != 'func.return' or not len(ret.operands):
        return
    # Only one identity is needed; retain other inputs in their original spans.
    x = ret.operands[0]
    t = inspect_type(x.type)
    if t['kind'] != 'rns.ct':
        return
    with ret.location, ir.InsertionPoint(ret):
        poly = ir.Type.parse(f"!rns.poly<ctx={ir.FlatSymbolRefAttr.get(t['ctx'])}, "
                             f"basis={_basis_attr(t['basis'])}, domain={t['domain']}>")
        parts = _op('rns.ct_unpack', [x], [poly]*t['ncomp']).results
        ret.operands[0] = _op('rns.ct_pack', parts, [x.type]).result
    module.operation.verify()
