"""Bit-exact simplifications on verified RNS SSA, before Flow fusion and packing."""
from ..mlir import inspect_attr, inspect_type, ir, passmanager, selected_components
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
    params.preencode_coeffs(view for view in block.operations if view.operation.name == 'rns.encode_ckks')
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


# INTT(NTT(x)) canonicalizes x. Type equality alone is not a range proof:
# Gate 1B does not admit bare polynomial host arguments, and a cast or an
# external producer does not establish canonical residues.
_CANONICAL_POLYS = {
    'rns.rescale_last', 'rns.rescale_basis', 'rns.mod_down', 'rns.mod_up', 'rns.mod_raise',
    'rns.intt', 'rns.ct_unpack', 'rns.drop_limbs', 'rns.poly_add', 'rns.poly_sub',
    'rns.poly_mul', 'rns.poly_madd', 'rns.poly_neg', 'rns.automorphism', 'rns.mod_reduce',
}
_INVALID_AFFINITY = object()


def _affinity(op):
    """Use the innermost placement, as in FlowFusePointwise::getAffinity."""
    while op is not None:
        plain = op.attributes.get('affinity')
        scoped = op.attributes.get('flow.affinity')
        if plain is not None or scoped is not None:
            if plain is not None and scoped is not None and plain != scoped:
                return _INVALID_AFFINITY
            placement = inspect_attr(plain if plain is not None else scoped)
            if not placement or placement['kind'] != 'flow.device_affinity':
                return _INVALID_AFFINITY
            return placement
        op = op.parent
    return None


def _local_producer(value, name, consumer):
    """Match one direct, forward SSA edge, never through a pack or a call."""
    if not isinstance(value, ir.OpResult):
        return None
    op = value.owner.operation
    if op.name != name or op.block != consumer.block or not op.is_before_in_block(consumer):
        return None
    # These four Gate 1B primitives have no intrinsic attributes. Never
    # discard an unfamiliar convention, scale annotation or isolation marker.
    if any(key not in ('affinity', 'flow.affinity') for inst in (op, consumer) for key in inst.attributes):
        return None
    placement = _affinity(op)
    if placement is _INVALID_AFFINITY or placement != _affinity(consumer):
        return None
    return op


def cancel_inverse_pairs(module, *, mode='off', stats=None):
    """Bypass exact NTT -> INTT edges and erase only the last user's NTT."""
    if mode not in ('off', 'auto', 'on'):
        raise ValueError(f'unsupported cancel_ntt mode: {mode!r}')
    if mode == 'off':
        return 0
    from ._cpp_fusion import local
    pairs, bypasses = local(module, 'hefra-rns-cancel-inverse', mode, _cancel_inverse_pairs)
    erased = pairs + bypasses
    if stats is not None:
        stats.update(pairs_deleted=pairs, bypasses_deleted=bypasses, intts_erased=erased, ntts_erased=pairs)
    return erased


def _cancel_inverse_pairs(module):
    pairs = bypasses = 0
    block = _block(_host(module))
    # Snapshot only consumers. In SSA order, each subsequent INTT sees the
    # updated source of its NTT, and no erased producer is ever revisited.
    inverses = [v.operation for v in block.operations if v.operation.name == 'rns.intt']
    for inv in inverses:
        ntt = _local_producer(inv.operands[0], 'rns.ntt', inv)
        if ntt is None:
            continue
        src = ntt.operands[0]
        if (not isinstance(src, ir.OpResult) or src.owner.operation.name not in _CANONICAL_POLYS
                or src.type != inv.result.type):
            continue
        coeff, transformed = inspect_type(src.type), inspect_type(ntt.result.type)
        if (coeff['kind'] != 'rns.poly' or coeff['domain'] != 'coeff'
                or transformed != dict(coeff, domain='ntt')):
            continue
        inv.result.replace_all_uses_with(src)
        inv.erase()
        if any(ntt.result.uses):
            bypasses += 1
        else:
            ntt.erase()
            pairs += 1
    module.operation.verify()
    return pairs, bypasses


def contract_multiply_add_rns(module, *, mode='auto', stats=None):
    """Form exact modular MADD at the consumer, before packing SSA lifetimes."""
    if mode not in ('off', 'auto', 'static'):
        raise ValueError(f'unsupported madd mode: {mode!r}')
    if mode == 'off':
        return 0
    from ._cpp_fusion import local
    contracted, = local(module, 'hefra-rns-contract-madd', mode, _contract_multiply_add_rns)
    if stats is not None:
        stats['contracted'] = contracted
    return contracted


def _contract_multiply_add_rns(module):
    contracted = 0
    block = _block(_host(module))
    adds = [v.operation for v in block.operations if v.operation.name == 'rns.poly_add']
    for add in adds:
        a, b = add.operands
        for x, y in ((a, b), (b, a)):
            mul = _local_producer(x, 'rns.poly_mul', add)
            if mul is None or len(list(x.uses)) != 1:
                continue
            # On verified SSA, both factors dominate the earlier same-block
            # mul, hence the add. Delay their last read, not the addend's def.
            u, v = mul.operands
            if not (u.type == v.type == x.type == y.type == add.result.type):
                continue
            with add.location, ir.InsertionPoint(add):
                madd = _op('rns.poly_madd', [u, v, y], [add.result.type], **dict(add.attributes))
            add.result.replace_all_uses_with(madd.result)
            add.erase()
            mul.erase()
            contracted += 1
            break  # mul + mul keeps the other product as the addend.
    module.operation.verify()
    return contracted,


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
