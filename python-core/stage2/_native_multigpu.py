"""Physical CUDA lowering of a resolved, arena-packed HAL program (HDS1 v3/v4).

Each rank retains the *original* arena allocation/offsets. Ordinary values
occupy a compact prefix of their logical span. Only uploaded/downloaded CTs
have a padded stride between components. Digit temporaries have a different
layout: an entire extended polynomial on exactly one rank. These layouts are
properties of definitions, NOT offsets, types, or kernel ordinals.
"""
from collections import defaultdict
from dataclasses import dataclass

from ._external_cuda import LinkedCudaEntry, LocalCudaCall
from ._native_async_schedule import check_buffer_call
from ._native_communication import (BROADCAST as _BROADCAST, GATHER as _GATHER, GATHER_LIMBS as _GATHER_LIMBS,
                                    REDUCE as _REDUCE, SCATTER, append_transfer as _transfer)
from ._native_cuda_kernels import (_ARITH, _ALIGN, _PERSISTENT, _Planner, _sub,
                                  plan_cuda_sites, slot_schedule)
from ._native_kernels import _crt_indices, _get, _info
from ._native_math import require
from ._native_schedule import pack
from ._native_params import project_evk
from ._native_wire import FENCE_SLOTS, slot_size
from ._sync_host import HostSite


def contract_multiply_add(module):
    """Contract single-use products *before* packing SSA lifetimes.

    The static library already has exact modular madd. Folding at SSA level
    (rather than patching two physical launches) keeps all three operands
    live at the consumer, even when the product and add aren't adjacent.
    """
    from ._native_mlir import _block, _host, _op
    from ..mlir import ir
    for add in list(_block(_host(module)).operations):
        if add.operation.name != 'rns.poly_add':
            continue
        a, b = add.operands
        for x, y in ((a, b), (b, a)):
            mul = x.owner
            if getattr(mul, 'name', None) == 'rns.poly_mul' and len(list(x.uses)) == 1:
                with ir.InsertionPoint(add):
                    value = _op('rns.poly_madd', [*mul.operands, y], [add.result.type]).result
                add.result.replace_all_uses_with(value)
                add.operation.erase()
                mul.erase()
                break


def _ceil(n, g):
    return (n + g - 1) // g


def _addr(span):
    r, _, off, n = span
    return r, off, n


def _view(views, i, j, rank, g, logical):
    per_rank = views.get((i, j))
    require(per_rank is not None and len(per_rank) == g, 'missing ranked parameter views')
    span = tuple(per_rank[rank])
    r, fmt, off, n = span
    require(2 <= r < _PERSISTENT and fmt == logical[1] and 0 <= off and 0 <= n and
            off % _ALIGN[fmt] == n % _ALIGN[fmt] == 0 and off+n < 2**63, 'invalid ranked parameter view')
    return span


@dataclass(slots=True)
class _Site:
    index: int
    op: object
    route: str
    inputs: tuple
    outputs: tuple
    reads: tuple
    writes: tuple
    uses: tuple  # reaching definitions; None for slot inputs
    defs: tuple
    digit: int | None = None  # full-E digit producer (ModUp or its forward NTT)


def _host_ports(logical, site):
    """Recover whole arena bindings before assigning any rank-local layout."""
    if not site.impl.v3:
        types = (site.impl.port_type,)
        require(logical.length(types[0]) == site.size, 'invalid buffer host port span')
        return types, types, ((0, logical.fmt, site.src, site.size),), ((0, logical.fmt, site.dst, site.size),)

    def ports(args):
        for port in args:
            require((_info(port.type) or {}).get('kind') in ('rns.ct', 'rns.pt') and
                    port.offset % logical.width == 0 and port.size == logical.length(port.type),
                    'invalid buffer host port span')
        return tuple(p.type for p in args), tuple((0, logical.fmt, p.offset, p.size) for p in args)

    inputs, reads = ports(site.inputs)
    outputs, writes = ports(site.outputs)
    check_buffer_call(reads, writes, 1)  # shrinking must not conceal a logical output alias
    return inputs, outputs, reads, writes


def _analyze(logical, kernels, sites, inputs, results, g):
    """Recover SSA edges before shrinking spans. Stream.pack gives whole-value
    reads/writes and closed lifetimes, so the last writer of each original
    (resource, offset, size) is the reaching definition at a read. In
    particular two switches can have exactly the same set of arena offsets.
    """
    latest = {tuple(s): (-1, i) for i, s in enumerate(inputs)}
    external = set(latest.values())
    digits, nodes = {}, []
    for i, site in enumerate(sites):
        if isinstance(site, HostSite):
            op, route = site, None
            ins, outs, reads, writes = _host_ports(logical, site)
        else:
            ordinal, *_, bindings = site
            require(0 <= ordinal < len(kernels), 'unknown logical CUDA kernel ordinal')
            entry = kernels[ordinal]
            if isinstance(entry, LinkedCudaEntry):
                op = entry.placement
                require(isinstance(op, LocalCudaCall) and len(bindings) == 2 and
                        logical.length(op.port_type) == entry.byte_length, 'missing ranked CUDA port contract')
                ins = outs = (op.port_type,)
                route = None
                reads, writes = (bindings[0],), (bindings[1],)
            else:
                op, route, reads, writes = logical.logical_ports(entry, bindings)
                ins, outs = entry[1:3]
        require(all(r[0] != 0 or _addr(r) in latest for r in reads), 'arena read without reaching definition')
        uses = tuple(latest.get(_addr(r)) for r in reads)
        defs = tuple((i, j) for j in range(len(writes)))
        latest.update((_addr(w), d) for w, d in zip(writes, defs, strict=True))
        s = _Site(i, op, route, ins, outs, reads, writes, uses, defs)
        tags = tuple(digits.get(u) for u in uses)
        if op.name == 'rns.mod_up':
            require(uses[0] is not None and tags == (None,), 'expected striped working-basis ModUp source')
            s.digit = int(op.attributes['digit_idx'])
        elif op.name == 'rns.ntt' and tags[0] is not None:
            kind, s.digit = tags[0]
            require(kind == 'rns.mod_up', 'expected coefficient-domain digit')
        elif op.name == 'rns.key_switch_inner':
            active = tuple(_info(s.inputs[-1])['active_digits'])
            require(active and len(set(active)) == len(active) and
                    tags == tuple(('rns.ntt', d) for d in active) + (None,),
                    'KeySwitch digits must come from corresponding ModUp/NTT definitions')
        else:
            require(not any(tags), 'unsupported consumer of an owner-only digit')
        if s.digit is not None:
            out, = defs
            digits[out] = op.name, s.digit
        nodes.append(s)
    require(nodes and results and all(tuple(v) in latest for v in results), 'missing final CUDA result')
    external.update(latest[tuple(v)] for v in results)
    return nodes, external


class _Rank(_Planner):
    def __init__(self, logical, rank, g):
        super().__init__(logical.ctx, logical.width, v3=True)
        self.logical, self.rank, self.g = logical, rank, g
        nwork = len(_get(self.ctx, 'working_prime_universe'))
        self.special = tuple(self.catalog.values())[nwork:]
        self.local_bases = {}

    def split_basis(self, basis):
        # Replicate exactly the P prefix of this value, not the context's
        # maximum P. A rank with no working limb has no ModDown to perform.
        n = next((i for i, q in enumerate(basis) if q in self.special), len(basis))
        special = basis[n:]
        require(n and special == self.special[:len(special)], 'unsupported partial special basis')
        return basis[:n], special

    def basis(self, ty):
        if ty not in self.local_bases:
            work, special = self.split_basis(self.logical.basis(ty))
            local = work[self.rank::self.g]
            self.local_bases[ty] = local + special if local else ()
        return self.local_bases[ty]

    def flush(self, commands):
        commands.extend(('launch', self.rank, x) for x in self.group)
        self.group.clear()

    def alloc_rows(self, n):
        return self.scratch.alloc(n*self.row, self.fmt)

    def local_span(self, span, ty, external):
        rows = len(self.basis(ty))
        info = _info(ty)
        if rows and external and info['kind'] in ('rns.ct', 'rns.pt'):
            rows = _ceil(len(self.logical.basis(ty)), self.g)
        n = rows * self.row * info.get('ncomp', 1)
        return _sub(span, 0, n) if n else (*span[:3], 0)

    def ordinary(self, s, external, views, commands, aliases):
        name = s.op.name
        qs = self.basis(s.outputs[0])
        # The final gather reads only active rows, never the internal padding.
        if not qs:
            return
        reads = []
        for j, (span, ty, use) in enumerate(zip(s.reads, s.inputs, s.uses, strict=True)):
            if use in aliases:
                local = aliases[use]
            elif name == 'rns.encode_ckks':
                local = span  # raw slots / i64 coefficients are replicated
            elif name == 'rns.mod_reduce':
                full = self.logical.basis(s.outputs[0])
                require(span[3] == len(full)*self.n*(ty.element_type.width//8), 'invalid accumulator extent')
                local = _sub(span, 0, len(qs)*self.n*(ty.element_type.width//8))
            else:
                local = self.local_span(span, ty, use in external)
            if span[0] >= 2:
                physical = _view(views, s.index, j, self.rank, self.g, span)
                require(physical[3] == local[3], 'incorrect physical CUDA parameter length')
                local = physical
            reads.append(local)
        writes = tuple(self.local_span(w, t, d in external) for w, t, d in
                       zip(s.writes, s.outputs, s.defs, strict=True))
        if name in ('rns.ct_unpack', 'rns.ct_pack'):
            # Static pack/unpack infer the component stride from grid.y. On a
            # short host shard this would read/write the previous padding row.
            unpack = name == 'rns.ct_unpack'
            ct, parts = (reads[0], writes) if unpack else (writes[0], reads)
            stride = ct[3] // len(parts)
            if stride != len(qs)*self.row:
                for c, part in enumerate(parts):
                    block = _sub(ct, c*stride, part[3])
                    self.copy(block, part, qs) if unpack else self.copy(part, block, qs)
                return
        if name == 'flow.executable':
            self.flow(s.op, s.inputs, s.outputs, reads, writes, None)
        elif name == 'rns.mod_down':
            src = self.basis(s.inputs[0])
            full = self.logical.basis(s.inputs[0])
            rad = tuple(full[i] for i in _crt_indices(s.op, self.ctx))
            require(rad == self.split_basis(full)[1], 'expected ModDown by replicated special primes')
            self.crt_rows(name, reads[0], tuple(map(src.index, rad)), rad, qs, writes[0], reads[0],
                          tuple(map(src.index, qs)))
        else:
            self.primitive(s.op, s.route, tuple(reads), writes)


def _collective(cmds, hcg, op, root, limbs, n, mods, sends, recvs):
    bindings = []
    for rank, (src, dst) in enumerate(zip(sends, recvs, strict=True)):
        send = (op != _BROADCAST or rank == root) and (op != _GATHER_LIMBS or rank < limbs)
        recv = op != _GATHER_LIMBS or rank == root
        bindings.append((src[0] if send else 0, dst[0] if recv else 0, src[2] if send else 0, dst[2] if recv else 0))
    require(len(hcg) < 16384, 'too many HCG1 collectives')
    cmds.append(('collective', len(hcg)))
    hcg.append((op, root, limbs, n, mods, tuple(bindings)))


def gather_results(groups, hcg, ranks, results, types, arena_bytes, degree, width):
    """Materialize each ciphertext contiguously on one rank after its last writer.

    Allocate disjoint tails above the original arena, reusing the same offsets
    on distinct devices. The caller reserves the largest per-rank extent.
    Each group interleaves the valid rows of one component directly into its
    final position; there is no all-gather replica or host-side unpadding.
    """
    require(ranks > 1 and groups and results, 'missing ranked result producers')
    row_bytes = degree * width
    ends = [arena_bytes] * ranks
    outputs = []
    for i, ((resource, off, length), ty) in enumerate(zip(results, types, strict=True)):
        ct = _info(ty)
        limbs, components = len(ct['basis']), ct['ncomp']
        require(resource == 0 and ct['kind'] == 'rns.ct' and length == limbs * components * row_bytes
                and 0 <= off <= arena_bytes - length, 'invalid ciphertext result span')
        root = i % ranks
        if limbs == 1 and root == 0:
            # All components already reside on rank zero without padding.
            outputs.append((root, off, length))
            continue
        dst = (ends[root] + 63) & ~63
        ends[root] = dst + length
        outputs.append((root, dst, length))
        if limbs == 1:
            # Only this case has no holes between components on rank zero.
            _transfer(groups[-1], hcg, 0, root, (0, 0, off, length), (0, 0, dst, length))
            continue
        for component in range(components):
            source = (0, 0, off + component * _ceil(limbs, ranks) * row_bytes)
            target = (0, 0, dst + component * limbs * row_bytes)
            _collective(groups[-1], hcg, _GATHER_LIMBS, root, limbs, degree,
                        (), [source] * ranks, [target] * ranks)
    return outputs, max(ends)


def _pair_gathers(nodes, logical):
    """Amortize repeated two-way digit exchanges over the same definition.

    A two-rank AllGather uses exactly the same two links and one group
    submission. Never widen a one-way exchange or gather across idle ranks.
    The gathered view is live from the first to the last ModUp of that SSA
    definition, not until the next reuse of its original arena offset.
    """
    directions, first, last, sizes = defaultdict(set), {}, {}, {}
    for s in nodes:
        if s.op.name != 'rns.mod_up':
            continue
        source, = s.uses
        owner = s.digit % 2
        first.setdefault(source, s.index)
        last[source] = s.index
        if any(k % 2 != owner for k in _crt_indices(s.op, logical.ctx)):
            directions[source].add(owner)
            if len(directions[source]) == 2:
                sizes[source] = 2 * _ceil(len(logical.basis(s.inputs[0])), 2) * logical.row
    offsets, peak = pack(sizes, first, last)
    return {d: (first[d], (1, logical.fmt, offset, sizes[d])) for d, offset in offsets.items()}, peak


def _digit_up(s, ranks, cmds, hcg, gathers):
    g = len(ranks)
    p = ranks[s.digit % g]
    qs = p.logical.basis(s.inputs[0])
    E = p.logical.basis(s.outputs[0])
    work, special = p.split_basis(E)
    require(work == qs and special, 'digit ModUp must produce working basis || P')
    selection = _crt_indices(s.op, p.ctx)
    # Use a single source for the whole digit family on the paired path:
    # the common wait allows both ranks' Garner launches to share a range.
    if s.uses[0] in gathers:
        first, source = gathers[s.uses[0]]
        padded = _ceil(len(qs), g)
        if s.index == first:
            # The original arena span bounds the padded final row. As in
            # the upload layout, no index below ever consumes that row.
            send = _sub(s.reads[0], 0, padded * p.row)
            _collective(cmds, hcg, _GATHER, 0, padded, p.n, (), [send]*g, [source]*g)
        rows = tuple((k % g)*padded + k//g for k in selection)
    elif all(k % g == p.rank for k in selection):
        source = _sub(s.reads[0], 0, len(p.basis(s.inputs[0])) * p.row)
        rows = tuple(k // g for k in selection)
    else:
        source = p.alloc_rows(len(selection))
        rows = tuple(range(len(selection)))
        for j, k in enumerate(selection):
            send = _sub(s.reads[0], (k // g) * p.row, p.row)
            recv = _sub(source, j * p.row, p.row)
            if k % g == p.rank:
                p.copy(send, recv, (qs[k],))
            else:
                _transfer(cmds, hcg, k % g, p.rank, send, recv)
    p.crt_rows(s.op.name, source, rows, tuple(qs[k] for k in selection), E, s.writes[0])
    p.flush(cmds)


def _switch(s, ranks, views, layouts, cmds, hcg, peer):
    g = len(ranks)
    logical = ranks[0].logical
    active = tuple(_info(s.inputs[-1])['active_digits'])
    owners = {d % g for d in active}
    E = logical.basis(s.outputs[0])
    require(len(s.writes) == 2 and len(layouts) == g, 'invalid KeySwitch signature')
    work, special = ranks[0].split_basis(E)
    require(special, 'KeySwitch requires a special basis')
    q = len(work)
    scatter = peer and len(owners) > 1 and 0 < q < len(E) <= 128
    sends, recvs = [], []
    for p in ranks:
        send = p.alloc_rows(2*len(E)) if not scatter or p.rank in owners else None
        sends.append(send)
        rows = len(p.basis(s.outputs[0])) if scatter else len(E)
        recvs.append(p.alloc_rows(2*rows) if rows else None)
        if p.rank not in owners:
            if not scatter:
                cmds.append(('fill', p.rank, send[0], send[2], send[3], 0))
            continue
        evk = _view(views, s.index, len(active), p.rank, g, s.reads[-1])
        parts = tuple(_sub(send, c*len(E)*p.row, len(E)*p.row) for c in range(2))
        local = [(span, d) for span, d in zip(s.reads[:-1], active, strict=True) if d % g == p.rank]
        p.key_switch(local, evk, layouts[p.rank], parts, E)
        p.flush(cmds)
    if scatter:
        # Fused ReduceScatterMod(Q) + AllReduceMod(P). Contribution and
        # consumption are independent: an empty Q shard can still own a digit.
        bindings = tuple((a[0] if a else 0, b[0] if b else 0, a[2] if a else 0, b[2] if b else 0)
                         for a, b in zip(sends, recvs, strict=True))
        require(len(hcg) < 16384, 'too many HCG1 records')
        cmds.append(('collective', len(hcg)))
        hcg.append((SCATTER, 0, len(E), logical.n, E, bindings, q, sum(1 << r for r in owners)))
    else:
        op = _BROADCAST if len(owners) == 1 else _REDUCE
        _collective(cmds, hcg, op, min(owners) if op == _BROADCAST else 0, 2*len(E), logical.n,
                    () if op == _BROADCAST else E+E, sends, recvs)
    for p, received in zip(ranks, recvs, strict=True):
        local = p.basis(s.outputs[0])  # cyclic working limbs, then replicated P
        if scatter and local:
            size = len(local) * p.row
            for c, out in enumerate(s.writes):
                p.copy(_sub(received, c * size, size), _sub(out, 0, size), local)
            p.flush(cmds)
        elif local:
            x, m = p.indices(map(E.index, local)), p.mods(local)
            for c, out in enumerate(s.writes):
                src = _sub(received, c*len(E)*p.row, len(E)*p.row)
                p.static('drop_limbs', (src, x, m), (_sub(out, 0, len(local)*p.row),),
                         (p.n,), gy=len(local), aligns=(p.width, 4, p.width, p.width))
            p.flush(cmds)


def _distributed_crt(s, ranks, cmds, hcg):
    g = len(ranks)
    logical = ranks[0].logical
    src = logical.basis(s.inputs[0])
    selection = _crt_indices(s.op, logical.ctx)
    rad = tuple(src[k] for k in selection)
    # Keep the removed rows (rescale) or ALL source rows (centered lift)
    # live in CRT order until Garner reads them, only on ranks with output.
    consumers = [p for p in ranks if p.basis(s.outputs[0])]
    received = [p.alloc_rows(len(selection)) for p in consumers]
    for j, k in enumerate(selection):
        root = k % g
        send = _sub(s.reads[0], (k//g)*logical.row, logical.row)
        rows = [_sub(buf, j*logical.row, logical.row) for buf in received]
        if len(consumers) == g:
            _collective(cmds, hcg, _BROADCAST, root, 1, logical.n, (), [send]*g, rows)
        else:
            for p, recv in zip(consumers, rows, strict=True):
                if p.rank == root:
                    p.copy(send, recv, (src[k],))
                else:
                    _transfer(cmds, hcg, root, p.rank, send, recv)
    for p, buf in zip(consumers, received, strict=True):
        dst = p.basis(s.outputs[0])
        keep_src = keep = None
        if s.op.name != 'rns.mod_raise':
            local = p.basis(s.inputs[0])
            require(set(dst) <= set(local), 'rescale would change surviving limb ownership')
            keep_src = _sub(s.reads[0], 0, len(local)*p.row)
            keep = tuple(map(local.index, dst))
        out = _sub(s.writes[0], 0, len(dst)*p.row)
        p.crt_rows(s.op.name, buf, tuple(range(len(rad))), rad, dst, out, keep_src, keep)
        p.flush(cmds)


def _plaintext_tiles(nodes, logical, g, views, mappings, start):
    """Tile independent offline-coefficient encodes from the SAME mounted slab.

    Their transforms are row independent: concatenate up to eight local
    polynomials and launch one NTT on the repeated basis. Permit hoisting
    only for immutable slot reads. Each tile output lives through the last
    use of every unpacked polynomial (no copies through an arena mailbox).
    """
    uses = defaultdict(list)
    for s in nodes:
        for u in s.uses:
            uses[u].append(s)
    batches, skip, exports = [], set(), {}
    previous = None
    for s in nodes:
        if s.op.name != 'rns.encode_ckks' or s.route != 'coeff':
            continue
        # A borrowed PT (even a repeated, non-first operand) must remain
        # materialized in arena 0. Never redirect its definition into a tile.
        users = uses[s.defs[0]]
        if len(users) != 1 or users[0].op.name != 'rns.pt_unpack':
            continue
        unpack, = users
        poly, = unpack.defs
        if not uses[poly] or any(u.op.name not in (*_ARITH, 'flow.executable') for u in uses[poly]):
            continue
        slot = views[s.index, 0][0][0] - 2
        param, = (p for p, physical in mappings[s.index].items() if physical == slot)
        key = (s.outputs[0], slot, param)
        if key != previous or len(batches[-1]) == 8 or s.index - batches[-1][0].index > 128:
            batches.append([])
        batches[-1].append(s)
        previous = key
        exports[s.index] = poly
        skip.update((s.index, unpack.index))
    sizes, starts, ends = {}, {}, {}
    for batch in batches:
        head = batch[0]
        sizes[head.index] = len(batch) * _ceil(len(logical.basis(head.outputs[0])), g) * logical.row
        starts[head.index] = head.index
        ends[head.index] = max(u.index for s in batch for u in uses[exports[s.index]])
    offsets, peak = pack(sizes, starts, ends)
    tiles = {b[0].index: (b, start + offsets[b[0].index]) for b in batches}
    return tiles, skip, exports, start + peak


def _encode_tile(tile, offset, p, views, aliases, exports):
    qs = p.basis(tile[0].outputs[0])
    if not qs:
        return
    stride = len(qs)*p.row
    out = (1, p.fmt, offset, len(tile)*stride)
    # For N > 512 the two-pass transform ping-pongs out -> scratch -> out.
    poly = out if p.n > 512 else p.alloc_rows(len(qs)*len(tile))
    for j, s in enumerate(tile):
        coeff = _view(views, s.index, 0, p.rank, p.g, s.reads[0])
        p.static('coeff_to_ntt', (coeff, p.mods(qs)), (_sub(poly, j*stride, stride),), (p.n,), gy=len(qs))
        aliases[exports[s.index]] = _sub(out, j*stride, stride)
    p.ntt(poly, out, qs*len(tile), False)


def _local_external(s, site, entry, image, ranks, host_defs, cmds):
    """Prove residency from typed ownership, not from a padded buffer's capacity."""
    loc = s.op
    owner = ranks[loc.rank]
    whole = owner.logical.basis(loc.port_type)
    layout = [p.basis(loc.port_type) for p in ranks]
    where = f'{loc.semantic_id} at site {s.index} on {loc.device} (rank {loc.rank})'
    require(layout[loc.rank] == whole, f'{where}: input[0] is not wholly local: '
            f'need ordered basis {whole}; actual bases by rank: {layout}; no implicit transfer')
    # Same-type arena output inherits the ordinary cyclic placement. Merely
    # computing one replica would not materialize any other nonempty result.
    require(not any(qs for r, qs in enumerate(layout) if r != loc.rank),
            f'{where}: output[0] requires a nonlocal write; no implicit transfer')
    ports = [owner.local_span(span, loc.port_type, d in host_defs) for span, d in
             zip((*s.reads, *s.writes), (*s.uses, *s.defs), strict=True)]
    owner.external_site(entry, ports, image, *site[2:5])
    owner.flush(cmds)


def _buffer_call(s, ranks, external, commands):
    """Emit one call with independent port-major cyclic layouts in each direction."""
    site = s.op
    src_pad = tuple(u in external for u in s.uses)
    dst_pad = tuple(d in external for d in s.defs)
    if site.impl.v3:
        for port, padded in zip((*site.inputs, *site.outputs), (*src_pad, *dst_pad), strict=True):
            port.padded = padded
    else:
        site.src_padded, site.dst_padded = src_pad[0], dst_pad[0]

    def expand(types, spans, padding):
        for ty, span, padded in zip(types, spans, padding, strict=True):
            basis = ranks[0].logical.basis(ty)
            for p in ranks:
                require(p.basis(ty) == basis[p.rank::p.g], 'unsupported non-cyclic buffer call layout')
                yield p.local_span(span, ty, padded)

    reads = tuple(expand(s.inputs, s.reads, src_pad))
    writes = tuple(expand(s.outputs, s.writes, dst_pad))
    commands.append(('buffer_call', site.index, reads, writes))


def plan_rank_sites(kernels, sites, ctx, width, G, param_views, input_spans, result_spans, fused_names=None,
                    *, evks, tile_mappings=None, external_images=None, transport=None, schedule_policy=None, report=None):
    """Return (groups, init, workspace_bytes, persistent_bytes, groups_hcg).

    groups[i] replaces logical site i. Commands are ('launch', rank, Launch),
    ('collective'|'transfer', record_id), buffer calls or zero fills.
    init contains only launches. Capacities are maxima *per rank*. HCG entries
    are Transfer or (op, root, limbs, coeffs, moduli, bindings, *extra) in issue order.
    Parameter bindings use the supplied physical (slot resource, fmt, offset,
    length); this function does not schedule loads or completion edges.
    """
    require(type(G) is int and 1 <= G <= 64, 'expected 1..64 CUDA ranks')
    logical = _Planner(ctx, width, v3=True)
    if G == 1:
        # Same specialized NVPTX/static kernel selection as the v2 planner,
        # but with rank-0 slab subviews and the static schedule capacity.
        rebased, layouts = [], {}
        for i, site in enumerate(sites):
            if isinstance(site, HostSite):
                continue
            *prefix, bindings = site
            bs = [_view(param_views, i, j, 0, 1, span) if span[0] >= 2 else span
                  for j, span in enumerate(bindings)]
            if i in evks:
                layouts[len(rebased)] = evks[i][0]
            rebased.append((*prefix, bs))
        plan = plan_cuda_sites(kernels, rebased, ctx, width, fused_names, v3=True, external_images=external_images,
                               host_boundaries=len(rebased) != len(sites), evks=layouts)
        launches = iter(plan.groups)
        groups = []
        for site in sites:
            if isinstance(site, HostSite):
                _, _, reads, writes = _host_ports(logical, site)
                if site.impl.v3:
                    # No sharding: both public and internal values are compact.
                    for port in (*site.inputs, *site.outputs):
                        port.padded = False
                groups.append([('buffer_call', site.index, reads, writes)])
            else:
                groups.append([('launch', 0, x) for x in next(launches)])
        return (groups,
                [('launch', 0, x) for x in plan.init], plan.workspace_bytes, plan.persistent_bytes, [])

    images = dict(external_images or {})
    require(images.keys() == {i for i, k in enumerate(kernels) if isinstance(k, LinkedCudaEntry)},
            'invalid ranked external CUDA image mapping')
    nodes, external = _analyze(logical, kernels, sites, input_spans, result_spans, G)
    # Both transports support AllGather. The existing heuristic only
    # amortizes two-way P2P exchanges. The policy can also group paired
    # staged transfers without changing any digit's owner or live range.
    default_pairs = transport == 'p2p'
    use_pairs = (schedule_policy or {}).get('pair_gathers', default_pairs)
    gathers, reserved = _pair_gathers(nodes, logical) if G == 2 and (default_pairs or use_pairs) else ({}, 0)
    if report is not None:
        report.update(paired_sources=len(gathers) if use_pairs else 0,
                      regrouped_sources=len(gathers) if use_pairs != default_pairs else 0,
                      ungrouped_sources=len(gathers) if not use_pairs else 0)
    if not use_pairs:
        gathers, reserved = {}, 0
    tiles, skip, exports = {}, set(), {}
    if tile_mappings is not None:
        tiles, skip, exports, reserved = _plaintext_tiles(nodes, logical, G, param_views, tile_mappings, reserved)
    aliases = [{} for _ in range(G)]
    ranks = [_Rank(logical, r, G) for r in range(G)]
    groups, hcg = [], []
    for s in nodes:
        cmds = []
        for p in ranks:
            p.scratch.end = reserved  # protect live digit gathers and plaintext tiles
        if isinstance(s.op, HostSite):
            _buffer_call(s, ranks, external, cmds)
        elif isinstance(s.op, LocalCudaCall):
            site = sites[s.index]
            ordinal = site[0]
            _local_external(s, site, kernels[ordinal], images[ordinal], ranks, external, cmds)
        elif s.index in tiles:
            batch, off = tiles[s.index]
            for p in ranks:
                _encode_tile(batch, off, p, param_views, aliases[p.rank], exports)
                p.flush(cmds)
        elif s.index in skip:
            pass  # definitions are views into the still-live tile
        elif s.op.name == 'rns.mod_up':
            _digit_up(s, ranks, cmds, hcg, gathers)
        elif s.digit is not None:
            p = ranks[s.digit % G]
            p.ntt(s.reads[0], s.writes[0], logical.basis(s.outputs[0]), False)
            p.flush(cmds)
        elif s.op.name == 'rns.key_switch_inner':
            _switch(s, ranks, param_views, evks[s.index], cmds, hcg, transport == 'p2p')
        elif s.op.name in ('rns.rescale_last', 'rns.rescale_basis', 'rns.mod_raise'):
            _distributed_crt(s, ranks, cmds, hcg)
        else:
            previous_down = s.index and nodes[s.index - 1].op.name == 'rns.mod_down'
            if previous_down:
                # The immediately preceding local operation has no copy or
                # collective boundaries. Keep its per-rank Garner prefix;
                # fuse_down_add validates liveness/overlap of both results.
                by_rank = [[] for _ in ranks]
                for _, rank, site in groups[-1]:
                    by_rank[rank].append(site)
            for p in ranks:
                p.ordinary(s, external, param_views, cmds, aliases[p.rank])
                if previous_down and p.group:
                    prior = [by_rank[p.rank]]
                    p.fuse_down_add(prior)
                    by_rank[p.rank] = prior[0]
                p.flush(cmds)
            if previous_down:
                groups[-1] = [('launch', i, site) for i, seq in enumerate(by_rank) for site in seq]
        groups.append(cmds)
    require(sum(p.site_count for p in ranks) <= logical.site_limit, 'too many ranked HDS1 sites')
    init = [('launch', p.rank, x) for p in ranks for x in p.init]
    return groups, init, max(reserved, *(p.scratch.peak for p in ranks)), max(p.persist.peak for p in ranks), hcg


def _physical_slots(readers, params, target, num_slots):
    """Separate EVK cache and ping-pong weight slots unless the caller caps the pool."""
    require(num_slots is None or type(num_slots) is int and num_slots >= 1, 'slot count must be positive')
    if num_slots is None:
        max_key = max((slot_size(p) for p in params if p['scope'] == 'evk'), default=1)
        # Keep the default per-rank EVK cache and VRAM budget unchanged when
        # the session-wide fence bank grows.
        keys = max(2, min(59, target.limits.memory_bytes // (4 * max_key)))
        groups = [(lambda p: p['scope'] == 'evk', keys), (lambda p: p['scope'] != 'evk', 2)]
    else:
        # Leave room for zero, compute and a join. This per-rank heuristic
        # cannot bound cross-rank prefetches; HAL checks actual live signals.
        groups = [(lambda p: True, min(num_slots, FENCE_SLOTS - 3))]
    caps, mappings = [], [{} for _ in readers]
    for predicate, limit in groups:
        filtered = [tuple(p for p in row if predicate(params[p])) for row in readers]
        _, selected, sizes = slot_schedule(filtered, params, limit)
        for mapping, mine in zip(mappings, selected, strict=True):
            mapping.update({p: len(caps) + s for p, s in mine.items()})
        caps.extend(sizes)
    if len(caps) == 1 and num_slots != 1:
        caps.append(caps[0])  # double buffer even for a degenerate one-entry catalog
    return mappings, caps


def parameter_uses(order, sites, kernels, planner, ranks):
    """Resolve immutable identities before packing or reassigning physical slots."""
    resident, operands = {}, []
    for command, *args in order:
        if command == 'param.load_slot':
            param, slot = args
            resident[2 + slot] = param
        elif command in ('sync.host_call', 'sync.host_result'):
            continue  # v2 host views do not have a logical device site
        elif command == 'sync.buffers':
            require(args == [len(operands)] and isinstance(sites[args[0]], HostSite), 'invalid buffer call order')
            operands.append({})
        else:
            require(command == 'hal.dispatch' and args == [len(operands)], 'invalid CUDA submission order')
            operands.append({j: resident[r] for j, (r, *_) in enumerate(sites[args[0]][-1]) if r >= 2})
    # A kernel ordinal or reusable slot can refer to several distinct keys.
    # Only actual dispatch operands contribute to a key's maximum live basis.
    uses, keys = defaultdict(set), {}
    for i, row in enumerate(operands):
        for j, p in row.items():
            rec = planner.parameters[p]
            if rec['scope'] != 'evk':
                continue
            op, inputs, outputs, *_ = kernels[sites[i][0]]
            require(op.name == 'rns.key_switch_inner' and j == len(inputs) - 1 and
                    sites[i][-1][j][2:] == (0, rec['byte_length']), 'expected a whole logical EVK binding')
            info = _info(inputs[j])
            require(info['kind'] == 'rns.evk' and info['basis'] == _info(outputs[0])['basis'],
                    'EVK and KeySwitch output bases disagree')
            uses[p].add((tuple(info['basis']), tuple(info['active_digits'])))
            keys[i] = p
    for p, live in uses.items():
        rec = planner.parameters[p]
        rec['_layouts'] = project_evk(planner.ctx, planner.word_bytes, ranks, live, rec['evk'].get('storage'))
    evks = {i: planner.parameters[p]['_layouts'] for i, p in keys.items()}
    if ranks == 1:
        # Both v2 and scheduled single-GPU sites consume the compact binding.
        for i, layouts in evks.items():
            j = len(kernels[sites[i][0]][1]) - 1
            bindings = sites[i][-1]
            bindings[j] = _sub(bindings[j], 0, layouts[0].size)
    return operands, evks


def bind_parameters(operands, sites, planner, target, num_slots, pack_slabs, *, dedicated=False):
    index, slices = planner.finalize_cuda((p for row in operands for p in row.values()), len(target.devices), pack_slabs)
    readers = [tuple(index[p] for p in row.values()) for row in operands]
    if dedicated:
        # Keep packed ordinals as resource IDs through rank expansion. No
        # eviction, spare ping-pong slot or inference fence per resident key.
        mappings = [{p: p for p in row} for row in readers]
        caps = [slot_size(p) for p in planner.parameters]
    else:
        mappings, caps = _physical_slots(readers, planner.parameters, target, num_slots)
    views = {(i, j): [(2 + mapping[index[p]], sites[i][-1][j][1], off, n) for off, n in slices[p]]
             for i, (row, mapping) in enumerate(zip(operands, mappings, strict=True)) for j, p in row.items()}
    return views, mappings, caps
