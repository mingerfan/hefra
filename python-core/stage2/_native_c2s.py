"""Stage 2 owns no C2S matcher: replay Gate 1B on the just-opened SSA."""
from contextlib import contextmanager
from itertools import chain

from ..mlir import ir
from ..stage1._native_artifact import _port
from ..stage1._native_c2s_verify import recover
from ..stage1._native_sse import verify_lifts
from ._native_math import require
from ._native_mlir import _block, _host, _new_host_stage, _op


def recover_c2s(artifact, allow_research):
    """Called only after verify_stage1_artifact, before any IR transforms."""
    ctx, m = artifact.context, artifact.manifest
    if not any('region' in p for p in m.get('bootstrap', {}).get('plans', ())):
        return ()
    require(allow_research is True and m['version'] == 1, 'C2S requires research opt-in and Gate 1B')
    block = _block(_host(artifact.module))
    ops = [v.operation for v in block.operations]
    types, ports = {}, {}
    for v in chain(block.arguments, *(op.results for op in ops)):
        if v.type not in types:
            types[v.type] = _port(v.type, ctx, region=True)
        ports[v] = types[v.type]
    lifts = verify_lifts(ops, ports, ctx, m, allow_research)
    require(len(lifts) == 1, 'expected one C2S SSE exit')
    (_, _, end, _, _), = lifts.values()
    checked = recover(ctx, ops, ops[end-1])
    return tuple(op for op in ops if op in checked.operations)


def isolate_c2s(module, segment):
    """Research timing ABI: copy exactly the verified region, not its rescale.

    This is an internal Flow input, never a replacement Stage 1 handoff.
    The only substitution is the SSE exit CT -> fresh host argument.
    """
    require(segment, 'c2s0_only requires a verified C2S region')
    src, dst = segment[0].operands[0], segment[-1].result
    flow, block = _new_host_stage(module, [src.type], [dst.type])
    values = {src: block.arguments[0]}
    with ir.InsertionPoint(block):
        for op in segment:
            new = _op(op.name, [values[v] for v in op.operands], [v.type for v in op.results], **dict(op.attributes))
            values.update(zip(op.results, new.results, strict=True))
        _op('func.return', [values[dst]])
    flow.operation.verify()
    return flow


@contextmanager
def cse_boundary(flow, segment):
    """Prevent CSE even of equal typed references across the CT boundary.

    Distinct temporary attributes keep each verified interior definition
    private. Check closure again and strip them before pointwise outlining.
    Closed Stream lifetimes then allow reuse of dead bytes, not live SSA.
    """
    if not segment:
        yield
        return
    src = segment[0].operands[0]
    dst, = (u.owner for u in segment[-1].result.uses)
    marker = 'hefra.c2s_private'
    for i, op in enumerate(segment):
        op.attributes[marker] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), i)
    yield
    body = [v.operation for v in _block(_host(flow)).operations if marker in v.operation.attributes]
    require(len(body) == len(segment), 'C2S definition lost during simplification')
    private = set(body)
    require(body[0].name == 'rns.ct_unpack' and body[0].operands[0] == src and
            body[-1].name == 'rns.ct_pack' and [u.owner for u in body[-1].result.uses] == [dst],
            'C2S ciphertext boundary changed')
    for i, op in enumerate(body):
        require(int(op.attributes[marker]) == i and
                (not i or all(isinstance(v, ir.OpResult) and v.owner.operation in private for v in op.operands)) and
                (op == body[-1] or all(u.owner in private for v in op.results for u in v.uses)),
                'cross-region C2S value after simplification')
    # MLIR operation hashes can change when attributes are removed.
    for op in body:
        del op.attributes[marker]
