"""NTT/CRT recipes and typed Flow outlining on verified RNS SSA after cancellation.

Step 7d.2 static CUDA ABI (single GPU)
-------------------------------------
One logical site reads canonical NTT A[B+D,N] and optionally Z[B,N],
writes one fresh canonical NTT O[B,N]. B is the ordered prefix, D the
removed suffix (1..64). T is LE u32 or u64 (q < 2**32 or 2**60).
HDS1 offsets and lengths are bytes. Each pointer slot is an 8-byte device
address at the start of its span, not an index into the global catalogue.

New entries (all pointers in order, then two u64 constants, limit four):

  hefra_ntt_crt_center_{u32,u64}(U,M,C ; N,p)             # D=1 only
  hefra_ntt_crt_correct_{u32,u64}(K,R,M,P,O ; N,D)
  hefra_ntt_crt_correct_add_{u32,u64}(K,R,M,P,Z,O ; N,D)

All pointers except the last are RO; the last is RW, disjoint from every
input. No optional/null slots. Block (256,1,1), grid (ceil(N/256),B,1),
zero shared bytes. All aligned to sizeof(T). M is raw Mod[B] (4 T each),
P raw Pair[B,D] (2 T each: Montgomery radix and inverse), initialized once
in exact keep/radix order. All other bindings are canonical polynomials.
K=A[:B], C,R,Z,O each [B,N]. R=NTT(C) in the existing bit-reversed order.
Subtract R from K, apply P[l,t].inverse via mont for t=0..D-1, then add Z
if present. Check canonical inputs. Unlike physical mod_down_add, the add
entry never exports a second result: it requires an exclusive NTT edge.

Site-local scratch (root 1), one row = N*sizeof(T) bytes:

* INTT only A[B:] (byte offset B*N*sizeof(T)) into U[D,N]. D=1: use
  the actual removed modulus p, not its ID. Project d-p if d > p//2 else d
  modulo each M[l].q to C; U dies here. No Garner, X, Ps or work table.
* D>1 (including P2/P11): garner(U,X,Ms,Ps,W ; N,D) with **local** raw
  u32 indices X=0..D-1 (align 4), Ms=Mod[D], Ps=Pair[D,D]. Keep raw
  T[D+1,N] W (digits then sign) through mod_up(W,M,P,C ; N,D). This
  projection does NOT divide. U dies after Garner, W after projection.
* Forward C -> R (cols then rows, rows only for N<=512); inverse above
  uses rows then cols, normalizing once. R lives through correct[_add].
  Safe no-reuse budget in rows: D + (D+1 if D>1 else 0) + 2*B, plus D+B
  intermediate tile rows if N>512. Never carry scratch across Planner.site
  resets. Fence all reuses, including async groups; no in-place pairs.

Integration checklist:

* After cse_boundary, cancel_ntt and static MADD, reserve/outline recipes
  before pointwise fusion. In _native_stream.py (_sites/_entry/to_stream)
  emit at insert_anchor, recompute readers, parameter residency, closed
  lifetimes and packing for A and Z. Do not patch an already packed stream.
* _native_kernels.py: recheck _crt_indices, scratch_count/workspace_size
  and geometry; teach _native_vm._resolve the typed composite signature,
  never impersonate a coefficient primitive. Keep the original path if
  placement, extent, alias or lifetime proofs fail.
* _native_cuda_kernels.py: validate logical_ports, expand one primitive
  group via ntt/CRT tables, account for workspace peak. Commit .cu and
  sidecar together; audit HCK1/HDS1, validate_cuda_sidecar and both cubins.

MLIR handles are borrowed. Consume the plan before mutating the module.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from operator import index
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ..stage1._native_ntt import ntt, ntt_tables
from ._native_math import require, validate_basis

if TYPE_CHECKING:
    from ..mlir import ir


@dataclass(frozen=True, slots=True)
class NttCrtSite:
    kind: Literal['mod_down', 'rescale_last']
    intt_op: ir.Operation
    crt_op: ir.Operation
    ntt_op: ir.Operation
    tail_add_op: ir.Operation | None
    input_val: ir.Value
    tail_addend: ir.Value | None
    output_val: ir.Value
    ctx_symbol: str
    src_basis: tuple[int, ...]
    dst_basis: tuple[int, ...]
    removed_basis: tuple[int, ...]
    keep_indices: tuple[int, ...]
    removed_indices: tuple[int, ...]
    affinity: tuple[str, tuple[int, ...]] | None

    @property
    def insert_anchor(self) -> ir.Operation:
        """Insert immediately before the original definition of output_val."""
        return self.ntt_op if self.tail_add_op is None else self.tail_add_op

    @property
    def all_ops(self) -> tuple[ir.Operation, ...]:
        core = self.intt_op, self.crt_op, self.ntt_op
        return core if self.tail_add_op is None else (*core, self.tail_add_op)


@dataclass(frozen=True, slots=True)
class NttCrtPlan(Sequence[NttCrtSite]):
    sites: tuple[NttCrtSite, ...]
    stats: Mapping

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, i):
        return self.sites[i]


def _check_ops(ops, segments, available):
    from ._native_simplify import _INVALID_AFFINITY, _affinity

    # The forward scan admits results only after all operands, so membership
    # proves strict definition order even for indirect captures of a late add.
    if any(op not in segments or segments[op] != segments[ops[0]] for op in ops):
        return 'boundary'
    if any(op.result not in available for op in ops):
        return 'dominance'
    if any(k not in ('affinity', 'flow.affinity') for op in ops for k in op.attributes):
        return 'attribute'
    placement = _affinity(ops[0])
    if placement is _INVALID_AFFINITY or any(_affinity(op) != placement for op in ops[1:]):
        return 'affinity'
    return (placement['device'], tuple(placement['queues'])) if placement else None


def _core(crt, ctx, catalogue, segments, available):
    """Return a standalone recipe or the reason this CRT must stay as is."""
    from ..mlir import inspect_type, ir
    from ._native_kernels import _crt_indices

    kind = crt.name.removeprefix('rns.')
    coeff = crt.operands[0]
    if not isinstance(coeff, ir.OpResult) or coeff.owner.operation.name != 'rns.intt':
        return 'no_intt'
    inv = coeff.owner.operation
    if len(list(coeff.uses)) != 1:
        return 'intt_multi_use'
    users = [use.owner.operation for use in crt.result.uses]
    # Distinguish projections feeding only ModUps from a shared NTT input.
    if not any(op.name == 'rns.ntt' for op in users):
        return kind + '_no_ntt'
    if len(users) != 1:
        return 'crt_multi_use'
    fwd, = users
    affinity = _check_ops((inv, crt, fwd), segments, available)
    if isinstance(affinity, str):
        return affinity

    src, dst = (inspect_type(v.type) for v in (coeff, crt.result))
    if (not all(t and t['kind'] == 'rns.poly' and t['domain'] == 'coeff' for t in (src, dst))
            or src['ctx'] != dst['ctx']
            or inspect_type(inv.operands[0].type) != dict(src, domain='ntt')
            or inspect_type(fwd.result.type) != dict(dst, domain='ntt')):
        return 'type'
    a, b = tuple(src['basis']), tuple(dst['basis'])
    removed = a[len(b):]
    if (not b or a[:len(b)] != b or len(set(a)) != len(a) or not 1 <= len(removed) <= 64
            or (kind == 'rescale_last' and len(removed) != 1)):
        return 'basis'
    # A variable KeySwitch may use P[:D] rather than all of P. Compare
    # ordered IDs, not modulus values, and never classify a Q drop as P.
    if catalogue is not None:
        working, special = catalogue
        if not working.issuperset(b if kind == 'mod_down' else a):
            return 'catalogue'
        if kind == 'mod_down' and removed != special[:len(removed)]:
            return 'catalogue'
    indices = _crt_indices(crt, ctx)
    if indices != tuple(range(len(b), len(a))):
        return 'crt_indices'
    return NttCrtSite(kind=kind, intt_op=inv, crt_op=crt, ntt_op=fwd, tail_add_op=None,
                      input_val=inv.operands[0], tail_addend=None, output_val=fwd.result,
                      ctx_symbol=src['ctx'], src_basis=a, dst_basis=b, removed_basis=removed,
                      keep_indices=tuple(range(len(b))), removed_indices=indices, affinity=affinity)


def _with_tail(site, segments, available, claimed, skipped):
    users = [use.owner.operation for use in site.output_val.uses]
    if len(users) != 1:
        if len(users) > 1:
            skipped['ntt_multi_use'] += 1
        return site
    add, = users
    if add.name != 'rns.poly_add':
        return site
    if add in claimed:
        skipped['claimed'] += 1
        return site
    placement = _check_ops((site.ntt_op, add), segments, available)
    if isinstance(placement, str):
        skipped[placement] += 1
        return site
    lhs, rhs = add.operands
    other = rhs if lhs == site.output_val else lhs
    if not (other.type == site.output_val.type == add.result.type):
        skipped['type'] += 1
        return site
    # Only the add result may escape. Neither captured value can depend on
    # an internal result: each such result has exactly one use on the chain.
    return replace(site, tail_add_op=add, tail_addend=other, output_val=add.result)


def _block_sites(block, ctx, enabled, tail_kinds, skipped, tail_skipped):
    from ._native_kernels import _catalog, _get

    catalogue = None
    if ctx is not None:
        ids = tuple(_catalog(ctx))  # ordered working IDs followed by ordered P
        nwork = len(_get(ctx, 'working_prime_universe'))
        catalogue = frozenset(ids[:nwork]), ids[nwork:]
    available = set(block.arguments)
    segments = {}
    segment = 0
    for view in block.operations:
        op = view.operation
        # Do not sink through packing, other dynamic instances or external
        # effects. Independent pure RNS ops may interleave the matched edges.
        if not op.name.startswith('rns.') or op.name in ('rns.ct_pack', 'rns.ct_unpack', 'rns.opaque_call'):
            segment += 1
        segments[op] = segment
        if all(v in available for v in op.operands):
            available.update(op.results)

    claimed, anchors = set(), {}
    for crt in segments:
        if crt.name == 'rns.rescale_basis':
            skipped['rescale_basis'] += 1
            continue
        if crt.name not in enabled:
            continue
        if not enabled[crt.name]:
            skipped['disabled'] += 1
            continue
        site = _core(crt, ctx, catalogue, segments, available)
        if isinstance(site, str):
            skipped[site] += 1
            continue
        if site.kind in tail_kinds:
            site = _with_tail(site, segments, available, claimed, tail_skipped)
        # Single-use edges make the cores disjoint. Two windows may compete
        # for the same add; the first owns it, the other still emits its NTT.
        if not claimed.isdisjoint(site.all_ops):
            skipped['overlap'] += 1
            continue
        claimed.update(site.all_ops)
        anchors[site.insert_anchor] = site
    # A second branch can supply the first branch's late addend. Return
    # recipes in emission order, not discovery order, to preserve that edge.
    for op in segments:
        if op in anchors:
            yield anchors[op]


def match_ntt_crt(module, ctx, *, match_mod_down=True, match_rescale_last=True, match_tail_add=True,
                  match_mod_down_add=True, stats=None) -> NttCrtPlan:
    """Match direct post-cancel windows, never rewriting or looking through SSA.

    Kind counts include their *_add subsets. Row savings and remaining INTT
    rows cover selected sites only. A failed tail never rejects a safe core.
    Basis entries are ordered IR IDs; ctx is the Gate 1B catalogue (None for
    standalone dialect fragments). No matching by phase or level.
    """
    enabled = {'rns.mod_down': match_mod_down, 'rns.rescale_last': match_rescale_last}
    tails = {'rescale_last', 'mod_down'} if match_tail_add else set()
    if not match_mod_down_add:
        tails.discard('mod_down')  # leave a contested add available to RescaleLast
    skipped, tail_skipped = Counter(), Counter()
    sites = tuple(site for fn in module.body.operations if fn.operation.name == 'func.func'
                  for block in fn.regions[0].blocks
                  for site in _block_sites(block, ctx, enabled, tails, skipped, tail_skipped))
    kinds = Counter(s.kind for s in sites)
    adds = Counter(s.kind for s in sites if s.tail_add_op is not None)
    summary = dict(mod_down=kinds['mod_down'], mod_down_add=adds['mod_down'],
                   rescale_last=kinds['rescale_last'], rescale_last_add=adds['rescale_last'],
                   saved_intt_rows=sum(len(s.dst_basis) for s in sites),
                   remaining_intt_rows=sum(len(s.removed_basis) for s in sites),
                   skipped_reasons=MappingProxyType(dict(skipped)),
                   tail_skipped_reasons=MappingProxyType(dict(tail_skipped)))
    if stats is not None:
        stats.update({k: dict(v) if isinstance(v, Mapping) else v for k, v in summary.items()})
    return NttCrtPlan(sites, MappingProxyType(summary))


def _crt_entry(module, symbols, site, inputs, output):
    """Keep the original RNS semantics inside a single, typed, non-pointwise export."""
    from ..mlir import ir
    from ._native_mlir import _op
    from ._native_stream import _function

    with ir.InsertionPoint(module.body):
        exe = _op('flow.executable', regions=1, sym_name=ir.StringAttr.get('hefra_ntt_crt'),
                  sym_visibility=ir.StringAttr.get('private'), **{'hefra.ntt_crt': ir.StringAttr.get(site.kind)})
    symbol = symbols.insert(exe).value
    with ir.InsertionPoint(ir.Block.create_at_start(exe.regions[0])):
        _op('flow.executable_export', entry=ir.FlatSymbolRefAttr.get('entry'))
        fn = _function('entry', inputs, [output])
    body = ir.Block.create_at_start(fn.regions[0], inputs)
    with ir.InsertionPoint(body):
        value, *tail = [_op('builtin.unrealized_conversion_cast', [arg], [arg.type.element_type]).result
                        for arg in body.arguments]
        for op in site.all_ops:
            args = [value, *tail] if op.name == 'rns.poly_add' else [value]
            value = _op(op.name, args, [op.result.type]).result
        _op('func.return', [_op('builtin.unrealized_conversion_cast', [value], [output]).result])
    return ir.SymbolRefAttr.get([symbol, 'entry'])


def checked_ntt_crt_body(exe, inputs, outputs, ctx):
    """Recover the recipe from the cloned export, not its name or marker alone."""
    from ._native_kernels import _unbox
    from ._native_mlir import _block

    export, fn = (v.operation for v in _block(exe).operations)
    require(export.name == 'flow.executable_export' and fn.name == 'func.func' and
            export.attributes['entry'].value == fn.attributes['sym_name'].value == 'entry',
            'invalid NTT-CRT export')
    block = _block(fn)
    kind = exe.attributes['hefra.ntt_crt'].value
    require(kind in ('mod_down', 'rescale_last') and 'hefra.mac_width' not in exe.attributes,
            'invalid NTT-CRT kind')
    # Re-prove prefix, catalogue, _crt_indices and the exclusive chain, then
    # require exactly one unbox per ordered input and one boxed return.
    sites = tuple(_block_sites(block, ctx, {'rns.'+kind: True}, {kind}, Counter(), Counter()))
    require(len(sites) == 1, 'expected one NTT-CRT chain matching the export kind and catalogue')
    site, = sites
    captures = (site.input_val,) if site.tail_addend is None else (site.input_val, site.tail_addend)
    ops = tuple(v.operation for v in block.operations)
    casts, box, ret = ops[:len(captures)], ops[-2], ops[-1]
    cast = 'builtin.unrealized_conversion_cast'
    require(ops[len(captures):-2] == site.all_ops and tuple(v.type for v in block.arguments) == tuple(inputs)
            and all(op.name == cast and tuple(op.operands) == (arg,) and op.result == value
                    and value.type == _unbox(arg.type)
                    for op, arg, value in zip(casts, block.arguments, captures, strict=True))
            and box.name == cast and tuple(box.operands) == (site.output_val,)
            and site.output_val.type == _unbox(box.result.type) and tuple(outputs) == (box.result.type,)
            and ret.name == 'func.return' and tuple(ret.operands) == (box.result,), 'invalid NTT-CRT body')
    return site


def outline_ntt_crt(module, ctx, policy):
    """Reserve windows before MAC/pointwise fusion and before computing any lifetimes."""
    from ._cpp_fusion import ntt_crt
    from ._native_simplify import _INVALID_AFFINITY, _affinity

    placement = _affinity(module.operation)
    if (not policy.ntt_crt or placement is _INVALID_AFFINITY or not placement
            or 'flow.affinity' not in module.operation.attributes):
        return
    return ntt_crt(module, ctx, policy, _outline_ntt_crt)


def _outline_ntt_crt(module, ctx, policy):
    from ..mlir import ir
    from ._native_mlir import _constant, _op
    from ._native_simplify import _affinity

    placement = _affinity(module.operation)
    plan = match_ntt_crt(module, ctx, match_mod_down=policy.ntt_mod_down != 'off',
                         match_rescale_last=policy.ntt_rescale != 'off',
                         match_mod_down_add=policy.ntt_mod_down in ('auto', 'add'))
    if not plan:
        return
    affinity = module.operation.attributes['flow.affinity']
    local = placement['device'], tuple(placement['queues'])
    symbols, entries = ir.SymbolTable(module.operation), {}
    # Consumers first: replacing an earlier producer updates already outlined
    # captures (including late addends), never a stale borrowed result.
    for site in reversed(plan.sites):
        if site.affinity != local:
            continue
        captures = [site.input_val]
        if site.tail_addend is not None:
            captures.append(site.tail_addend)
        inputs = tuple(ir.RankedTensorType.get([], v.type) for v in captures)
        output = ir.RankedTensorType.get([], site.output_val.type)
        key = site.kind, inputs, output
        with site.insert_anchor.location, ir.InsertionPoint(site.insert_anchor):
            if key not in entries:
                entries[key] = _crt_entry(module, symbols, site, inputs, output)
            args = [_op('builtin.unrealized_conversion_cast', [v], [ty]).result
                    for v, ty in zip(captures, inputs, strict=True)]
            one, zero = (_constant(n, ir.IndexType.get()) for n in (1, 0))
            call = _op('flow.dispatch', [one]*6 + [zero, *args], [output], callee=entries[key], affinity=affinity)
            result = _op('builtin.unrealized_conversion_cast', [call.result], [site.output_val.type]).result
        site.output_val.replace_all_uses_with(result)
        for op in reversed(site.all_ops):
            op.erase()
    module.operation.verify()


def _intt(row, q):
    """Gentleman-Sande inverse of stage1._native_ntt.ntt; normalize once."""
    a, n = list(row), len(row)
    first, delta = ntt_tables(n, q, True)
    for h in reversed(range(len(first))):
        groups, w = 1 << h, first[h]
        step = n // (2 * groups)
        for i in range(groups):
            for j in range(2*i*step, (2*i+1)*step):
                u, v = a[j], a[j+step]
                a[j], a[j+step] = (u+v) % q, (u-v)*w % q
            k = i+1
            w = w * delta[(k & -k).bit_length()-1] % q
    inv = pow(n, -1, q)
    return tuple(x*inv % q for x in a)


def _garner(column, radices, inverses):
    digits, neg = [], False
    for d, p, row in zip(column, radices, inverses, strict=True):
        for prev, inv in zip(digits, row, strict=True):
            d = (d - prev % p)*inv % p
        digits.append(d)
        # The highest differing digit wins. Equality at every digit is +P//2.
        if d != p//2:
            neg = d > p//2
    return digits, neg


def _project(digits, neg, radices, q):
    x = q-1 if neg else 0
    for i in reversed(range(len(radices))):
        x = (x*radices[i] + digits[i]) % q
    return x


def _centered_rows(rows, radices, dst, fast_d1):
    if fast_d1 and len(radices) == 1:
        p, = radices
        centered = [d-p if d > p//2 else d for d in rows[0]]
        return [[x % q for x in centered] for q in dst]
    inverses = [[pow(t, -1, p) for t in radices[:i]] for i, p in enumerate(radices)]
    work = [_garner(col, radices, inverses) for col in zip(*rows, strict=True)]
    return [[_project(digits, neg, radices, q) for digits, neg in work] for q in dst]


def _canonical(rows, basis, n):
    rows = tuple(tuple(map(index, row)) for row in rows)
    require(len(rows) == len(basis) and all(len(row) == n and all(0 <= x < q for x in row)
                                            for row, q in zip(rows, basis)), 'expected canonical [limb,N] residues')
    return rows


def eval_ntt_crt_reference(input_ntt, src_basis, dst_basis, tail_addend=None, *, fast_d1=True, word_bytes=8):
    """Return (coefficient path, NTT path), both immutable [B,N] NTT words.

    Pass prime *values*, not catalogue ordinals, and canonical limb-major
    bit-reversed input and optional addend. This pure Python evaluator has
    no MLIR dependency. fast_d1 only affects the second path; the baseline
    always does full INTT, Garner and per-radix division just like CUDA.
    """
    src, dst = tuple(map(index, src_basis)), tuple(map(index, dst_basis))
    b, n = len(dst), len(input_ntt[0]) if len(input_ntt) else 0
    require(2 <= n <= 65536 and not n & (n-1), 'expected power-of-two CUDA ring degree')
    require(b and src[:b] == dst and 1 <= len(src)-b <= 64, 'expected proper prefix and 1..64 removed rows')
    validate_basis(n, src, word_bytes)
    a = _canonical(input_ntt, src, n)
    z = None if tail_addend is None else _canonical(tail_addend, dst, n)
    radices = src[b:]

    def finish(i, row):
        if z is None:
            return tuple(row)
        return tuple((x+y) % dst[i] for x, y in zip(row, z[i], strict=True))

    coeff = [_intt(row, q) for row, q in zip(a, src, strict=True)]
    projections = _centered_rows(coeff[b:], radices, dst, False)
    baseline = []
    for i, q in enumerate(dst):
        quotient = [(x-r) % q for x, r in zip(coeff[i], projections[i], strict=True)]
        for p in radices:
            inv = pow(p, -1, q)
            quotient = [x*inv % q for x in quotient]
        baseline.append(finish(i, ntt(quotient, q)))

    suffix = [_intt(row, p) for row, p in zip(a[b:], radices, strict=True)]
    corrections = _centered_rows(suffix, radices, dst, fast_d1)
    divisor = prod(radices)
    fused = []
    for i, q in enumerate(dst):
        r = ntt(corrections[i], q)
        inv = pow(divisor, -1, q)
        fused.append(finish(i, ((x-y)*inv % q for x, y in zip(a[i], r, strict=True))))
    return tuple(baseline), tuple(fused)
