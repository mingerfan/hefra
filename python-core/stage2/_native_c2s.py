"""Expand Gate 1B's checked v1 Region calls. Stage 2 owns no C2S matcher."""
from contextlib import contextmanager
from dataclasses import dataclass, replace

from ..mlir import ir
from ._native_math import require
from ._native_mlir import _block, _host, _new_host_stage, _op


_MARKER = 'hefra.c2s_private'


@dataclass(frozen=True)
class _Segment:
    ordinal: int  # dynamic call, not static definition
    site_scope: str
    region_id: str
    ops: tuple


def _clone(body, source):
    """Clone a checked single-CT body (exclusive unpack through final pack)."""
    values = {body[0].operands[0]: source}
    result = []
    for op in body:
        new = _op(op.name, [values[v] for v in op.operands], [v.type for v in op.results], **dict(op.attributes))
        values.update(zip(op.results, new.results, strict=True))
        result.append(new.operation)
    return tuple(result)


def expand_c2s(artifact, allow_research):
    """Consume the independently reopened module, never the caller's in-memory artifact."""
    module, manifest = artifact.module, artifact.manifest
    plans = manifest.get('bootstrap', {}).get('plans', ())
    require(not any('region' in plan for plan in plans), 'retired flat plan.region; recompile the Stage 1 artifact')
    if 'regions' not in manifest:
        return ()
    require(allow_research is True and manifest['version'] == 1, 'C2S requires research opt-in and Gate 1B')
    main, *functions = [v.operation for v in module.body.operations]
    bodies = {}
    for definition, fn in zip(manifest['regions']['definitions'], functions, strict=True):
        *ops, _ = [v.operation for v in _block(fn).operations]  # omit func.return
        bodies[definition['definition_id']] = (definition['region_id'], fn.attributes['sym_name'].value, ops)

    # Snapshot call order before editing the block. Each call gets a fresh
    # SSA map, including its own PT and EVK refs even for a shared definition.
    calls = [v.operation for v in _block(main).operations if v.operation.name == 'func.call']
    bindings = (r for plan in plans for r in plan.get('region_calls', ()))
    segments = []
    for ordinal, (call, binding) in enumerate(zip(calls, bindings, strict=True)):
        region_id, symbol, body = bodies[binding['definition_id']]
        require(binding['region_id'] == region_id and call.attributes['callee'].value == symbol,
                'C2S call mapping changed after Gate 1B')
        with ir.InsertionPoint(call):
            ops = _clone(body, call.operands[0])
        segments.append(_Segment(ordinal, binding['site_scope'], region_id, ops))
        call.result.replace_all_uses_with(ops[-1].result)
        call.erase()
    for fn in functions:
        fn.erase()
    del module.operation.attributes['hefra.region_binding']
    # Do not fold the caller's fresh unpack or its real rescale pair.
    module.operation.verify()
    return tuple(segments)


def isolate_c2s(module, segments):
    """Research timing ABI: copy one unambiguous L0, not its external rescale."""
    matches = [s for s in segments if s.region_id == 'c2s.l0']
    require(matches, 'c2s0_only requires a verified C2S L0 region')
    require(len(matches) == 1, 'ambiguous c2s0_only: multiple C2S L0 call sites')
    segment, = matches
    src, dst = segment.ops[0].operands[0], segment.ops[-1].result
    flow, block = _new_host_stage(module, [src.type], [dst.type])
    with ir.InsertionPoint(block):
        ops = _clone(segment.ops, block.arguments[0])
        _op('func.return', [ops[-1].result])
    flow.operation.verify()
    return flow, (replace(segment, ops=ops),)


def _users(value):
    return [use.owner for use in value.uses]


@contextmanager
def cse_boundary(flow, segments):
    """Keep each instance private through simplification, then prove closure again."""
    if not segments:
        yield
        return
    boundaries = []
    for segment in segments:
        body = segment.ops
        users = _users(body[-1].result)
        require(len(users) == 1 and users[0].name in ('rns.ct_unpack', 'func.return'), 'ambiguous C2S output')
        boundaries.append((body[0].operands[0], users[0]))
        for i, op in enumerate(body):
            op.attributes[_MARKER] = ir.DenseI32ArrayAttr.get([segment.ordinal, i])
    yield
    marked = [v.operation for v in _block(_host(flow)).operations if _MARKER in v.operation.attributes]
    require(len(marked) == sum(len(s.ops) for s in segments), 'C2S definition lost during simplification')
    offset = 0
    for segment, (src, dst) in zip(segments, boundaries, strict=True):
        end = offset + len(segment.ops)
        body = marked[offset:end]
        offset = end
        require(all(tuple(op.attributes[_MARKER]) == (segment.ordinal, i) for i, op in enumerate(body)),
                'cross-region C2S marker changed during simplification')
        entry, exit_pack = body[0], body[-1]
        require(entry.name == 'rns.ct_unpack' and tuple(entry.operands) == (src,) and _users(src) == [entry] and
                exit_pack.name == 'rns.ct_pack' and _users(exit_pack.result) == [dst], 'C2S ciphertext boundary changed')
        private = set(body)
        for op in body[1:]:
            require(all(isinstance(v, ir.OpResult) and v.owner.operation in private for v in op.operands),
                    'cross-region C2S operand after simplification')
        for op in body[:-1]:
            for value in op.results:
                users = _users(value)
                require(users and all(u in private for u in users), 'dead or cross-region C2S value after simplification')
    # MLIR operation hashes can change when attributes are removed.
    for op in marked:
        del op.attributes[_MARKER]
