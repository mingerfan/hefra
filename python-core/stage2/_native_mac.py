"""Multi-MAC analysis and static CUDA outlining before Flow/arena packing.

Step 7c.2 static CUDA ABI:

  hefra_poly_mac{4,8}_{u32,u64}(A0,B0,...,A{k-1},B{k-1},C,M,O ; N,acc)

* Fixed 2*k+3 bindings, in order: k independent pairs of RO canonical
  polynomials, RO accumulator C, RO raw Mod[L] table M (4 words/row, same
  order as the basis), one RW canonical output O. No slab adjacency implied.
  With acc=0 bind A0 again as C (valid RO span, not loaded); acc=1 reads a
  residual or the previous chunk's output. No optional pointer slots.
* Two u64 constants N, acc (0/1) within dispatch_c4's budget of four. As for
  poly_madd: word-aligned limb-major [L,N], grid (ceil(N/256),L,1), block
  (256,1,1), no shared bytes. Reduce each product and addition modulo M[l].q.
* RO spans may alias. O must not overlap ANY input, including C and M; use
  fresh/ping-pong storage, not an in-place update. Before dispatch, extend
  captures' closed lifetimes through their reads and prove simultaneous slot
  residency, offsets, extents and disjointness after physical placement.
  Otherwise keep the original path. SSA input counts are not slot proofs.

The analysis is read-only. Its records borrow MLIR handles.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index
from types import MappingProxyType
from typing import Literal

from ..mlir import inspect_type, ir
from ._native_simplify import _INVALID_AFFINITY, _affinity


_MUL, _ADD, _MADD = 'rns.poly_mul', 'rns.poly_add', 'rns.poly_madd'
_ARITH = {_MUL, _ADD, _MADD}
_BARRIERS = {'rns.ct_pack', 'rns.ct_unpack', 'rns.opaque_call', 'flow.buffer_call', 'rns.automorphism'}
_PT_SOURCES = {'rns.pt_unpack', 'rns.pt_ref', 'rns.encode_ckks'}
_PT_MAPS = {'rns.ntt', 'rns.intt', 'rns.drop_limbs', 'rns.poly_neg'}
_WIDTHS = (8, 4)
_Affinity = tuple[str, tuple[int, ...]] | None


@dataclass(frozen=True, slots=True)
class MacTerm:
    lhs: ir.Value
    rhs: ir.Value
    op: ir.Operation  # poly_mul or the unsplit source poly_madd


def _inputs(terms, init):
    values = dict.fromkeys(v for t in terms for v in (t.lhs, t.rhs))
    if init is not None:
        values[init] = None
    return tuple(values)


@dataclass(frozen=True, slots=True)
class MacTree:
    root_op: ir.Operation
    result: ir.Value
    poly_type: ir.Type
    affinity: _Affinity  # effective (device, ordered queues), or unplaced
    terms: tuple[MacTerm, ...]
    residual: ir.Value | None
    internal_ops: tuple[ir.Operation, ...]  # single-use, in block order

    @property
    def all_ops(self):
        """Replacement set in SSA order. Only the root may have outside users."""
        return (*self.internal_ops, self.root_op)

    @property
    def inputs(self):
        """Distinct factor captures, then the residual, not physical bindings."""
        return _inputs(self.terms, self.residual)


@dataclass(frozen=True, slots=True)
class MacChunk:
    terms: tuple[MacTerm, ...]
    init: ir.Value | Literal['acc'] | None  # residual, previous chunk, or zero
    is_final: bool
    width: int | None  # exact kernel width; None = len(terms) scalar mul/madd launches

    @property
    def is_fallback(self):
        return self.width is None

    @property
    def live_inputs(self):
        return len(_inputs(self.terms, self.init))


@dataclass(frozen=True, slots=True)
class MacPlan(Sequence[MacTree]):
    trees: tuple[MacTree, ...]
    chunks_by_tree: Mapping[MacTree, tuple[MacChunk, ...]]
    stats: Mapping

    def __len__(self):
        return len(self.trees)

    def __getitem__(self, i):
        return self.trees[i]


def plan_mac_chunks(tree, *, widths=_WIDTHS, allow_madd_tail=True):
    """Minimize tail size, then launches, then prefer wider first chunks.

    Even non-nested widths can tile exactly (e.g. 8 with widths 6 and 4).
    Never pad or silently drop a product. Return () for an infeasible plan
    when scalar tails are disabled.
    """
    widths = tuple(widths)
    if any(type(w) is not int or w < 2 for w in widths):
        raise ValueError('MAC widths must be integers >= 2')
    widths = sorted(set(widths), reverse=True)
    k = len(tree.terms)
    # For each remaining length: (uncovered terms, exact launches), first width.
    best = [(0, 0)]
    first = [None]
    for n in range(1, k+1):
        cost, pick = (n, 0), None
        for w in widths:
            if w <= n:
                tail, count = best[n-w]
                if (tail, count+1) < cost:
                    cost, pick = (tail, count+1), w
        best.append(cost)
        first.append(pick)
    if best[k][0] and not allow_madd_tail:
        return ()
    chunks = []
    start = 0
    while start < k:
        width = first[k-start]
        end = k if width is None else start+width
        chunks.append(MacChunk(tree.terms[start:end], tree.residual if not start else 'acc', end == k, width))
        start = end
    return tuple(chunks)


def eval_mac_plan_reference(chunks, values, q):
    """Evaluate one residue; values maps captured SSA Values to integer words.

    Use Python integers even for fixed-width input scalars. The fallback is
    one mul (if uninitialized) followed by madds, never a padded vector read.
    """
    q = index(q)
    if q < 2 or not chunks:
        raise ValueError('expected a nonempty MAC plan and modulus >= 2')
    acc = 0
    for i, chunk in enumerate(chunks):
        if (chunk.is_final != (i == len(chunks)-1) or (chunk.init == 'acc') != bool(i)
                or not chunk.terms or chunk.width not in (None, len(chunk.terms))):
            raise ValueError('invalid MAC chunk chain')
        if not i and chunk.init is not None:
            acc = index(values[chunk.init]) % q
        for term in chunk.terms:
            acc = (acc + index(values[term.lhs]) * index(values[term.rhs])) % q
    return acc


@dataclass(frozen=True, slots=True)
class _Node:
    """A pending root. Link children instead of copying growing term lists."""
    op: ir.Operation
    affinity: _Affinity
    parts: tuple[_Node | MacTerm, ...]
    residual: ir.Value | None


def _node(op, roots, available, single, plaintext, skipped):
    """Try one local merge. On failure leave all child roots intact."""
    ty = op.result.type
    info = inspect_type(ty)
    if (not info or info['kind'] != 'rns.poly' or info['domain'] != 'ntt'
            or any(v.type != ty for v in op.operands)):
        skipped['type'] += 1
        return None
    # Inductively every leaf dominates its first use and hence the root.
    if any(v not in available for v in op.operands):
        skipped['dominance'] += 1
        return None
    if any(key not in ('affinity', 'flow.affinity') for key in op.attributes):
        skipped['attribute'] += 1
        return None
    placement = _affinity(op)
    if placement is _INVALID_AFFINITY:
        skipped['affinity'] += 1
        return None
    affinity = (placement['device'], tuple(placement['queues'])) if placement else None
    parts = []
    addends = tuple(op.operands)
    if op.name != _ADD:
        lhs, rhs, *addends = addends
        if plaintext is not None and (lhs in plaintext) == (rhs in plaintext):
            skipped['pt_factor'] += 1
            return None
        parts.append(MacTerm(lhs, rhs, op))  # never descend into factors

    residual = None
    for v in addends:
        if v in single:
            child = roots.get(v.owner.operation)
            if child is None or child.affinity != affinity:
                # Don't launder a rejected product into an opaque residual.
                skipped['boundary' if child is None else 'affinity'] += 1
                return None
            parts.append(child)
            extra = child.residual
        else:
            # Includes shared sums/products: capture the value, not its op.
            extra = v
        if extra is not None:
            if residual is not None:
                skipped['multiple_residuals'] += 1
                return None
            residual = extra

    # Visit a running sum before its new product. In mul+mul keep LHS first,
    # just as the contractor embeds the LHS and keeps the RHS as its addend.
    # This gives the same factor order before and after 7b.2 contraction.
    if (len(parts) == 2 and (isinstance(parts[0], MacTerm) or parts[0].op.name == _MUL)
            and parts[1].op.name != _MUL):
        parts.reverse()
    for part in parts:
        if isinstance(part, _Node):
            del roots[part.op]
    return _Node(op, affinity, tuple(parts), residual)


def _block_trees(block, min_terms, require_pt_factor, skipped):
    available = set(block.arguments)
    plaintext = set() if require_pt_factor else None
    single = set()  # single-use arithmetic edges in the current segment
    order = {}
    roots = {}
    finished = []
    for i, view in enumerate(block.operations):
        op = view.operation
        # Propagate provenance only, never absorb a map or look through a
        # pack, arbitrary cast, external call or permutation to infer PT.
        if plaintext is not None and (op.name in _PT_SOURCES or
                                      (op.name in _PT_MAPS and op.operands[0] in plaintext)):
            plaintext.update(op.results)
        if op.name in _BARRIERS:
            # Captures stay available, but never sink computations across a
            # pack, call or permutation, even on interleaved independent edges.
            finished.extend(roots.values())
            roots.clear()
            single.clear()
        elif op.name in _ARITH:
            # An add of two external inputs is already a materialized value:
            # it can initialize a later MAC, but is not part of that MAC.
            if op.name != _ADD or any(v in single for v in op.operands):
                order[op] = i
                node = _node(op, roots, available, single, plaintext, skipped)
                if node is not None:
                    roots[op] = node
                if len(list(op.result.uses)) == 1:
                    single.add(op.result)
        available.update(op.results)
    finished.extend(roots.values())

    # Every successful merge removed only exclusive child roots. Thus this
    # forest is disjoint by construction; flatten once, without recursion.
    for root in finished:
        stack = [root]
        terms, ops = [], []
        while stack:
            item = stack.pop()
            if isinstance(item, MacTerm):
                terms.append(item)
            else:
                ops.append(item.op)
                stack.extend(reversed(item.parts))
        if len(terms) < min_terms:
            skipped['min_terms'] += 1
            continue
        internal = tuple(sorted(ops[1:], key=order.__getitem__))
        yield MacTree(root.op, root.op.result, root.op.result.type, root.affinity,
                      tuple(terms), root.residual, internal)


def _stats(trees, plans, skipped):
    # Data words per coefficient, weighted by limb count. Exclude cached
    # modulus records. Compare with the actual source, not an expanded MADD.
    before = after = max_bindings = max_chunk_inputs = 0
    for tree in trees:
        rows = len(inspect_type(tree.poly_type)['basis'])
        before += rows * sum(len(op.operands)+1 for op in tree.all_ops)
        for chunk in plans[tree]:
            k = len(chunk.terms)
            if chunk.is_fallback:
                words = 4*k - (chunk.init is None)
                bindings = 5 if k > 1 or chunk.init is not None else 4
            else:
                words = 2*k + 1 + (chunk.init is not None)
                bindings = 2*k + 3
            after += rows * words
            max_bindings = max(max_bindings, bindings)
            max_chunk_inputs = max(max_chunk_inputs, chunk.live_inputs)
    return dict(trees=len(trees), terms_total=sum(len(t.terms) for t in trees),
                ops_replaced=sum(len(t.all_ops) for t in trees),
                by_arity=MappingProxyType(dict(Counter(len(t.terms) for t in trees))),
                skipped_reasons=MappingProxyType(dict(skipped)),
                max_live_inputs=max((len(t.inputs) for t in trees), default=0),
                max_chunk_inputs=max_chunk_inputs, max_bindings=max_bindings,
                estimated_words_before=before, estimated_words_after=after,
                estimated_word_ratio=after/before if before else 1.)


def match_mac_trees(module, *, min_terms=2, max_width=8, require_pt_factor=False, stats=None):
    """Return a MacPlan iterable in root order, without editing the module.

    Scan direct function blocks independently, never nested dispatch bodies.
    max_width caps the default static widths, NOT tree arity. Smaller trees
    remain visible as explicit scalar fallbacks. skipped_reasons counts local
    failed merges and unselected roots, not every prefix of an accepted tree.
    """
    if type(min_terms) is not int or min_terms < 1 or type(max_width) is not int or max_width < 1:
        raise ValueError('min_terms and max_width must be positive integers')
    skipped = Counter()
    trees = tuple(tree for fn in module.body.operations if fn.operation.name == 'func.func'
                  for block in fn.regions[0].blocks
                  for tree in _block_trees(block, min_terms, require_pt_factor, skipped))
    widths = tuple(w for w in _WIDTHS if w <= max_width)
    plans = {t: plan_mac_chunks(t, widths=widths) for t in trees}
    summary = _stats(trees, plans, skipped)
    if stats is not None:
        # Keep the caller's diagnostics JSON-friendly and independent of the plan.
        stats.update({k: dict(v) if isinstance(v, Mapping) else v for k, v in summary.items()})
    return MacPlan(trees, MappingProxyType(plans), MappingProxyType(summary))


def _mac_entry(module, symbols, ty, width, accumulate):
    """Outline one exact chunk as a typed Flow export with a scalar RNS body."""
    from ._native_mlir import _integer, _op
    from ._native_stream import _function
    box = ir.RankedTensorType.get([], ty)
    inputs = [box] * (2*width + accumulate)
    with ir.InsertionPoint(module.body):
        exe = _op('flow.executable', regions=1, sym_name=ir.StringAttr.get('hefra_mac'),
                  sym_visibility=ir.StringAttr.get('private'), **{'hefra.mac_width': _integer(width, 32)})
    symbol = symbols.insert(exe).value  # preserve even a user function named hefra_mac
    with ir.InsertionPoint(ir.Block.create_at_start(exe.regions[0])):
        _op('flow.executable_export', entry=ir.FlatSymbolRefAttr.get('entry'))
        fn = _function('entry', inputs, [box])
    body = ir.Block.create_at_start(fn.regions[0], inputs)
    with ir.InsertionPoint(body):
        factors = [_op('builtin.unrealized_conversion_cast', [v], [ty]).result for v in body.arguments]
        acc = factors.pop() if accumulate else None
        for i in range(0, len(factors), 2):
            args = factors[i:i+2]
            if acc is not None:
                args.append(acc)
            acc = _op(_MUL if acc is None else _MADD, args, [ty]).result
        _op('func.return', [_op('builtin.unrealized_conversion_cast', [acc], [box]).result])
    return ir.SymbolRefAttr.get([symbol, 'entry']), box


def outline_mac_trees(module, policy, *, blocked_pt=frozenset()):
    """Replace disjoint SSA trees at their sinks, before generic pointwise fusion.

    Each chunk is a separate logical site. Thus even repeated PT captures
    count once per reader group and every intermediate gets a closed arena
    interval through its successor. No physical offsets are guessed here.
    """
    if not policy.mac_width:
        return
    from ._cpp_fusion import mac
    return mac(module, policy, blocked_pt, _outline_mac_trees)


def _placement(module):
    affinity = module.operation.attributes['flow.affinity']
    placement = _affinity(module.operation)
    return affinity, (placement['device'], tuple(placement['queues']))


def _outline_mac_trees(module, policy, *, blocked_pt):
    from ._native_mlir import _constant, _op
    plan = match_mac_trees(module, min_terms=4, max_width=policy.mac_width)
    if not plan:
        return
    affinity, local = _placement(module)
    symbols, entries = ir.SymbolTable(module.operation), {}
    # Consumers first: replacing a producer then updates all newly outlined
    # captures too, without consulting a stale result in the borrowed plan.
    for tree in reversed(plan.trees):
        if tree.affinity != local or (blocked_pt and not blocked_pt.isdisjoint(tree.inputs)):
            continue
        ty, acc = tree.poly_type, tree.residual
        with tree.root_op.location, ir.InsertionPoint(tree.root_op):
            for chunk in plan.chunks_by_tree[tree]:
                if chunk.is_fallback:
                    for term in chunk.terms:
                        pair = [term.lhs, term.rhs]
                        if policy.effective_madd(ranks=1):
                            acc = _op(_MADD, [*pair, acc], [ty]).result
                        else:
                            prod = _op(_MUL, pair, [ty]).result
                            acc = _op(_ADD, [acc, prod], [ty]).result
                    continue
                key = ty, chunk.width, acc is not None
                if key not in entries:
                    entries[key] = _mac_entry(module, symbols, *key)
                ref, box = entries[key]
                inputs = [v for t in chunk.terms for v in (t.lhs, t.rhs)]
                if acc is not None:
                    inputs.append(acc)
                args = [_op('builtin.unrealized_conversion_cast', [v], [box]).result for v in inputs]
                one, zero = (_constant(n, ir.IndexType.get()) for n in (1, 0))
                call = _op('flow.dispatch', [one]*6 + [zero, *args], [box], callee=ref, affinity=affinity)
                acc = _op('builtin.unrealized_conversion_cast', [call.result], [ty]).result
        tree.result.replace_all_uses_with(acc)
        for op in reversed(tree.all_ops):
            op.erase()
    module.operation.verify()
