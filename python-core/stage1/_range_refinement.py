"""Declarative Gate 1A partitions. No claimed output bound or transfer code."""
from dataclasses import dataclass, field, replace
import math
import struct
import sys

from ..mlir import ir
from ._native_data import require


_MAX_PIECES = 262144
_TOTAL_PIECES = 524288
_MARK = 'hefra.range_anchor'


@dataclass(frozen=True, slots=True)
class RangeRefinement:
    """Propose a closed partition between two ciphertext edges.

    Use actual ir.Value handles on a module, or parameter/anchor names for
    compile_stage1(@fhe_func). Exactly one of splits and pieces is required.
    """
    input: ir.Value | str
    output: ir.Value | str
    splits: tuple[float, ...] | None = field(default=None, kw_only=True)
    pieces: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        require(all(type(v) is str and v for v in (self.input, self.output)) or
                all(isinstance(v, ir.Value) for v in (self.input, self.output)),
                'range refinement requires two SSA values or two nonempty DSL names')
        require((self.splits is None) != (self.pieces is None), 'specify exactly one of splits or pieces')
        if self.pieces is not None:
            require(type(self.pieces) is int and 2 <= self.pieces <= _MAX_PIECES,
                    'range refinement pieces must be an integer in [2, 262144]')
            return
        require(type(self.splits) is tuple and 2 <= len(self.splits) <= _MAX_PIECES + 1,
                'range refinement splits require 2..262145 endpoints')
        points = []
        for x in self.splits:
            require(type(x) is float and math.isfinite(x) or
                    type(x) is int and abs(x) <= sys.float_info.max and float(x) == x,
                    'range refinement splits require finite binary64 endpoints')
            require(not points or points[-1] < x, 'range refinement splits must be strictly increasing')
            points.append(float(x) if x else 0.)
        object.__setattr__(self, 'splits', tuple(points))

    def _key(self, ids):
        return (ids.get(self.output, -1), ids.get(self.input, -1), self.pieces or 0,
                tuple(struct.unpack('<Q', struct.pack('<d', t))[0] for t in self.splits or ()))


def checked(hints, *, dsl=False):
    if hints is None:
        return ()
    require(type(hints) in (list, tuple), 'expected a sequence of range refinements')
    total, result = 0, []
    for h in hints:
        require(type(h) is RangeRefinement, 'expected a RangeRefinement')
        h = replace(h)  # revalidate even a reconstructed declaration
        require((type(h.input) is str) == dsl, 'expected DSL names' if dsl else 'expected SSA values')
        total += h.pieces or len(h.splits) - 1
        require(total <= _TOTAL_PIECES, 'range refinement budget exceeds 524288 pieces')
        result.append(h)
    return tuple(result)


def values(block):
    yield from block.arguments
    for op in block.operations:
        yield from op.results


def rebind(hints, edges):
    """A missing or ambiguous endpoint never grants a refinement."""
    return tuple(replace(h, input=edges[h.input], output=edges[h.output]) for h in hints
                 if edges.get(h.input) is not None and edges.get(h.output) is not None)


def control(block, hints, edges=None):
    """Stable, address-free HFA1 and cache encoding in definition order."""
    ids = {v: i for i, v in enumerate(values(block))}
    if edges is not None:
        ids = {k: ids.get(v, -1) for k, v in edges.items()}
    return sorted(h._key(ids) for h in hints)


def pin(block, edges):
    """Follow only selected results through snapshots and optional MLIR passes."""
    ids = {v: i for i, v in enumerate(values(block))}
    selected = {k: ids[v] for k, v in edges.items() if v in ids}
    for v in set(edges.values()):
        if v in ids and not isinstance(v.owner, ir.Block):
            op = v.owner
            op.attributes[_MARK] = ir.DenseI64ArrayAttr.get([ids[r] for r in op.results])
    return selected


def unpin(block, selected):
    """Erase before materialization or Gate 1A, even on a lost/duplicated pin."""
    found = dict(enumerate(block.arguments))
    for op in block.operations:
        a = op.attributes
        if _MARK in a:
            marks = a[_MARK]
            del a[_MARK]
            if isinstance(marks, ir.DenseI64ArrayAttr) and len(marks) == len(op.results):
                for i, v in zip(marks, op.results, strict=True):
                    found[i] = None if i in found else v
    return {k: found[i] for k, i in selected.items() if found.get(i) is not None}


def _segments(hint, lo, hi):
    if hint.splits is not None:
        points = hint.splits
        if points[0] <= lo and hi <= points[-1]:
            for a, b in zip(points, points[1:]):
                if a <= hi and lo <= b:
                    yield max(lo, a), min(hi, b)
        return
    # Shared boundaries, including when the interval has fewer than K ULPs.
    # Opposite signs require a convex combination to avoid hi-lo overflow.
    prev = lo
    for i in range(1, hint.pieces):
        t = i / hint.pieces
        p = lo * (1. - t) + hi * t if lo < 0. < hi else lo + (hi - lo) * t
        p = max(prev, min(hi, p))
        yield prev, p
        prev = p
    yield prev, hi


_ALLOWED = {'fhe.' + op for op in ('const_raw', 'encode', 'add', 'add_plain', 'sub', 'sub_plain',
                                   'neg', 'mul', 'mul_plain', 'square', 'mod_drop', 'rescale_next',
                                   'relin', 'reinterpret_scale')}


def _envelope(h, env, order):
    """Check the entire backwards slice, then replay only its ideal real transfers."""
    from ._native_analysis import Bound, _add, _mul
    x = env.get(h.input)
    if x is None or x.lo is None or not math.isfinite(x.magnitude):
        return None
    stack, cone = [h.output], {}
    reached = False
    while stack:
        v = stack.pop()
        if v == h.input:
            reached = True
            continue
        if v in cone:
            continue
        op = v.owner
        if isinstance(op, ir.Block) or op.operation.name not in _ALLOWED:
            return None
        op = op.operation
        if 'hefra.recipe_entry' in op.attributes or 'hefra.recipe_exit' in op.attributes:
            return None  # a recipe changes the reference at its exit
        cone[v] = op
        stack.extend(op.operands)
    if not reached:
        return None

    # Constant bounds are authenticated by the ordinary walk, including
    # implicit trailing zero slots at encode. Never reopen a raw source.
    ids, vals, steps = {h.input: 0}, [None], []
    for v in sorted(cone, key=order.__getitem__):
        op = cone[v]
        name = op.name[4:].removesuffix('_plain')
        if name in ('const_raw', 'encode'):
            c = env[v]
            if c.lo is None or not math.isfinite(c.magnitude):
                return None
            ids[v] = len(vals)
            vals.append(Bound(c.lo, c.hi, math.inf))
        else:
            a, b = ids[op.operands[0]], ids[op.operands[-1]]
            if name in ('mod_drop', 'rescale_next', 'relin', 'reinterpret_scale'):
                ids[v] = a
                continue
            if name == 'sub' and op.operands[0] == op.operands[1]:
                name = 'zero'
            ids[v] = len(vals)
            vals.append(None)
            steps.append((ids[v], name, a, b))
    lo, hi = math.inf, -math.inf
    for left, right in _segments(h, x.lo, x.hi):
        vals[0] = Bound(left, right, math.inf)
        for i, name, a, b in steps:
            if name in ('add', 'sub'):
                z = _add(vals[a], vals[b], name == 'sub')
            elif name in ('mul', 'square'):
                z = _mul(vals[a], vals[b], square=name == 'square')
            elif name == 'neg':
                z = Bound(-vals[a].hi, -vals[a].lo, math.inf)
            elif name == 'zero':
                z = Bound(0., 0., math.inf)  # same-SSA subtraction only
            else:
                return None
            if not math.isfinite(z.magnitude):
                return None
            vals[i] = z
        z = vals[ids[h.output]]
        lo, hi = min(lo, z.lo), max(hi, z.hi)
    return (lo, hi) if lo <= hi else None


def register(hints, types, exits):
    # Share the existing exit lookup. Never replace or cross a recipe exit.
    order = {v: i for i, v in enumerate(types)}
    groups = {}
    for h in hints:
        if (h.input in order and h.output in order and order[h.input] < order[h.output] and
                types[h.input]['kind'] == types[h.output]['kind'] == 'fhe.ct' and h.output not in exits):
            groups.setdefault(h.output, []).append(h)
    for v, group in groups.items():
        if len(group) > 1:
            group.sort(key=lambda h: h._key(order))
        exits[v] = None
    return order, groups


def tighten(group, order, y, sb, env):
    import numpy as np
    from ._native_analysis import _SlotBound
    if y.lo is None:
        return y, sb
    for h in group:
        ref = _envelope(h, env, order)
        if ref is None:
            continue
        lo, hi = max(y.lo, ref[0]), min(y.hi, ref[1])
        if lo > hi or (lo == y.lo and hi == y.hi):
            continue
        if sb is not None:
            # Identity operations can alias a live sibling's vector.
            low = np.where(sb.lo < lo, lo, sb.lo)
            high = np.where(sb.hi > hi, hi, sb.hi)
            if (low > high).any():
                continue
            sb = _SlotBound(low, high)
        y = replace(y, lo=lo, hi=hi)
    return y, sb
