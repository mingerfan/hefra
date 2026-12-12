"""Physical CUDA lowering of a resolved, arena-packed HAL program (HDS1 v3).

Each rank retains the *original* arena allocation/offsets. Ordinary values
occupy a compact prefix of their logical span. Only uploaded/downloaded CTs
have a padded stride between components. Digit temporaries have a different
layout: an entire extended polynomial on exactly one rank. These layouts are
properties of definitions, NOT offsets, types, or kernel ordinals.
"""
from collections import defaultdict
from dataclasses import dataclass, field

from ._external_cuda import LinkedCudaEntry, LocalCudaCall
from ._native_cuda_kernels import _ARITH, _ALIGN, _PERSISTENT, _Planner, _sub, plan_cuda_sites, slot_schedule
from ._native_kernels import _crt_indices, _get, _info
from ._native_math import require
from ._native_schedule import pack

_BROADCAST, _GATHER, _REDUCE = 1, 2, 3


def contract_multiply_add(module):
    """Contract single-use products *before* packing SSA lifetimes.

    The static library already has exact modular madd. Folding at SSA level
    (rather than patching two physical launches) keeps all three operands
    live at the consumer, even when the product and add aren't adjacent.
    """
    from ._native_mlir import _block, _host, _op
    from ..mlir import ir, passmanager, selected_components
    passes = selected_components()['passes']
    if {'canonicalize', 'cse'}.issubset(passes):
        passmanager.PassManager.parse('builtin.module(canonicalize,cse)').run(module.operation)
    else:
        # Also support minimal wheels with no optional upstream passes. Dead
        # pack operations don't count as uses of the arithmetic they box.
        for view in list(_block(_host(module)).operations):
            if view.operation.name == 'rns.ct_pack' and not list(view.result.uses):
                view.operation.erase()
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


def _analyze(logical, kernels, sites, inputs, result, g):
    """Recover SSA edges before shrinking spans. Stream.pack gives whole-value
    reads/writes and closed lifetimes, so the last writer of each original
    (resource, offset, size) is the reaching definition at a read. In
    particular two switches can have exactly the same set of arena offsets.
    """
    latest = {tuple(s): (-1, i) for i, s in enumerate(inputs)}
    external = set(latest.values())
    digits, nodes = {}, []
    sizes, first, last = {}, {}, {}
    for i, (ordinal, _, _, _, _, bindings) in enumerate(sites):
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
            src = uses[0]
            sizes[src] = g * _ceil(len(logical.basis(s.inputs[0])), g) * logical.row
            first.setdefault(src, i)
            last[src] = i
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
    require(nodes and tuple(result) in latest, 'missing final CUDA result')
    external.add(latest[tuple(result)])
    # Gather buffers live across site boundaries (including intervening
    # non-KS operations); only disjoint logical intervals may reuse bytes.
    offsets, reserved = pack(sizes, first, last)
    gathers = {k: (1, logical.fmt, off, sizes[k]) for k, off in offsets.items()}
    return nodes, external, first, gathers, reserved


class _Rank(_Planner):
    def __init__(self, logical, rank, g):
        super().__init__(logical.ctx, logical.width, v3=True)
        self.logical, self.rank, self.g = logical, rank, g
        nwork = len(_get(self.ctx, 'working_prime_universe'))
        self.special = tuple(self.catalog.values())[nwork:]
        self.local_bases = {}

    def basis(self, ty):
        if ty not in self.local_bases:
            qs = self.logical.basis(ty)
            p = self.special
            if p and qs[-len(p):] == p:
                work = qs[:-len(p)][self.rank::self.g]
                self.local_bases[ty] = work + p if work else ()
            else:
                require(not set(qs).intersection(p), 'unsupported partial special basis')
                self.local_bases[ty] = qs[self.rank::self.g]
        return self.local_bases[ty]

    def flush(self, commands):
        commands.extend(('launch', self.rank, x) for x in self.group)
        self.group.clear()

    def alloc_rows(self, n):
        return self.scratch.alloc(n*self.row, self.fmt)

    def local_span(self, span, ty, external):
        rows = len(self.basis(ty))
        info = _info(ty)
        if info['kind'] == 'rns.ct' and external:
            rows = _ceil(len(self.logical.basis(ty)), self.g)
        n = rows * self.row * info.get('ncomp', 1)
        return _sub(span, 0, n) if n else (*span[:3], 0)

    def ordinary(self, s, external, views, commands, aliases):
        name = s.op.name
        qs = self.basis(s.outputs[0])
        # Unused tail rows of external results aren't part of the math, but
        # are returned over the wire. Initialize those bytes deterministically.
        packed = s.defs[0] in external and name == 'rns.ct_pack'
        if packed and len(qs) < _ceil(len(self.logical.basis(s.outputs[0])), self.g):
            r, _, off, n = self.local_span(s.writes[0], s.outputs[0], True)
            commands.append(('fill', self.rank, r, off, n, 0))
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
            require(rad == self.special, 'expected ModDown by replicated special primes')
            self.crt_rows(name, reads[0], tuple(map(src.index, rad)), rad, qs, writes[0], reads[0],
                          tuple(map(src.index, qs)))
        else:
            self.primitive(s.op, s.route, tuple(reads), writes)


def _collective(cmds, hcg, op, root, limbs, n, mods, sends, recvs):
    bindings = []
    for rank, (src, dst) in enumerate(zip(sends, recvs, strict=True)):
        # Non-root BROADCAST sends must be canonical (resource=offset=0).
        used = op != _BROADCAST or rank == root
        bindings.append((src[0] if used else 0, dst[0], src[2] if used else 0, dst[2]))
    require(len(hcg) < 16384, 'too many HCG1 collectives')
    cmds.append(('collective', len(hcg)))
    hcg.append((op, root, limbs, n, mods, tuple(bindings)))


def _digit_up(s, ranks, first, gathers, cmds, hcg):
    g = len(ranks)
    p = ranks[s.digit % g]
    qs = p.logical.basis(s.inputs[0])
    E = p.logical.basis(s.outputs[0])
    require(E == qs + p.special, 'digit ModUp must produce working basis || P')
    padded = _ceil(len(qs), g)
    source, = s.uses
    gathered = gathers[source]
    if first[source] == s.index:
        # The original full arena span bounds this read even on a rank with
        # no local rows. The gather never interprets the unused padding, and
        # none of the Garner indices below can reference it.
        send = _sub(s.reads[0], 0, padded*p.row)
        _collective(cmds, hcg, _GATHER, 0, padded, p.n, (), [send]*g, [gathered]*g)
    selection = _crt_indices(s.op, p.ctx)
    rows = tuple((k % g)*padded + k//g for k in selection)
    p.crt_rows(s.op.name, gathered, rows, tuple(qs[k] for k in selection), E, s.writes[0])
    p.flush(cmds)


def _switch(s, ranks, views, cmds, hcg):
    g = len(ranks)
    logical = ranks[0].logical
    active = tuple(_info(s.inputs[-1])['active_digits'])
    owners = {d % g for d in active}
    E, full = logical.basis(s.outputs[0]), tuple(logical.catalog.values())
    ndigit = len(_get(logical.ctx, 'digit_partition'))
    require(len(s.writes) == 2 and all(0 <= d < ndigit for d in active), 'invalid KeySwitch signature')
    stride = 2*len(full)*logical.row
    sends, recvs = [], []
    for p in ranks:
        send = p.alloc_rows(2*len(E))
        sends.append(send)
        recvs.append(p.alloc_rows(2*len(E)))
        if p.rank not in owners:
            cmds.append(('fill', p.rank, send[0], send[2], send[3], 0))
            continue
        evk = _view(views, s.index, len(active), p.rank, g, s.reads[-1])
        # Full immutable EVK mount, or a rank shard retaining all original
        # d%G rows, in increasing digit order, each on the FULL catalog basis.
        whole = evk[3] == ndigit*stride
        require(whole or evk[3] == len(range(p.rank, ndigit, g))*stride, 'incorrect ranked EVK extent')
        rows = p.indices(map(full.index, E))
        parts = tuple(_sub(send, c*len(E)*p.row, len(E)*p.row) for c in range(2))
        acc = 0
        for span, d in zip(s.reads[:-1], active, strict=True):
            if d % g != p.rank:
                continue
            p.static('key_switch_inner', (span, evk, rows, p.mods(E)), parts,
                     (p.n, len(full), d if whole else d//g, acc), gy=len(E),
                     aligns=(p.width, p.width, 4, p.width, p.width, p.width))
            acc = 1
        p.flush(cmds)
    op = _BROADCAST if len(owners) == 1 else _REDUCE
    _collective(cmds, hcg, op, min(owners) if op == _BROADCAST else 0, 2*len(E), logical.n,
                () if op == _BROADCAST else E+E, sends, recvs)
    for p, received in zip(ranks, recvs, strict=True):
        local = p.basis(s.outputs[0])  # cyclic working limbs, then replicated P
        if local:
            x, m = p.indices(map(E.index, local)), p.mods(local)
            for c, out in enumerate(s.writes):
                src = _sub(received, c*len(E)*p.row, len(E)*p.row)
                p.static('drop_limbs', (src, x, m), (_sub(out, 0, len(local)*p.row),),
                         (p.n,), gy=len(local), aligns=(p.width, 4, p.width, p.width))
            p.flush(cmds)


def _rescale(s, ranks, cmds, hcg):
    g = len(ranks)
    logical = ranks[0].logical
    src = logical.basis(s.inputs[0])
    drop = _crt_indices(s.op, logical.ctx)
    rad = tuple(src[k] for k in drop)
    # Each receive row is distinct and remains live until Garner has read
    # ALL removed primes, even if they came from different roots.
    received = [p.alloc_rows(len(drop)) for p in ranks]
    for j, k in enumerate(drop):
        root = k % g
        send = _sub(s.reads[0], (k//g)*logical.row, logical.row)
        rows = [_sub(buf, j*logical.row, logical.row) for buf in received]
        _collective(cmds, hcg, _BROADCAST, root, 1, logical.n, (), [send]*g, rows)
    for p, buf in zip(ranks, received, strict=True):
        dst = p.basis(s.outputs[0])
        if dst:
            local = p.basis(s.inputs[0])
            require(set(dst) <= set(local), 'rescale would change surviving limb ownership')
            p.crt_rows(s.op.name, buf, tuple(range(len(rad))), rad, dst, _sub(s.writes[0], 0, len(dst)*p.row),
                       _sub(s.reads[0], 0, len(local)*p.row), tuple(map(local.index, dst)))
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
    if s.defs[0] in host_defs:
        # HOST_VIEW returns a uniform padded CT on every rank. Never expose
        # stale arena bytes on the empty ranks (including on repeated invoke).
        for p in ranks:
            if p is not owner:
                r, _, off, n = p.local_span(s.writes[0], loc.port_type, True)
                cmds.append(('fill', p.rank, r, off, n, 0))


def plan_rank_sites(kernels, sites, ctx, width, G, param_views, input_spans, result_span, fused_names=None,
                    *, tile_mappings=None, external_images=None):
    """Return (groups, init, workspace_bytes, persistent_bytes, groups_hcg).

    groups[i] replaces logical site i. Commands are ('launch', rank, Launch),
    ('collective', group_id), or ('fill', rank, resource, offset, bytes, value).
    init contains only launches. Capacities are maxima *per rank*. HCG entries
    are (op, root, limbs, coeffs, moduli, bindings) in communication order.
    Parameter bindings use the supplied physical (slot resource, fmt, offset,
    length); this function does not schedule loads, dependencies, or transfers.
    """
    require(type(G) is int and 1 <= G <= 64, 'expected 1..64 CUDA ranks')
    if G == 1:
        # Same specialized NVPTX/static kernel selection as the v2 planner,
        # but with rank-0 slab subviews and the v3 dispatch table capacity.
        rebased = []
        for i, (*prefix, bindings) in enumerate(sites):
            bs = [_view(param_views, i, j, 0, 1, span) if span[0] >= 2 else span
                  for j, span in enumerate(bindings)]
            rebased.append((*prefix, bs))
        plan = plan_cuda_sites(kernels, rebased, ctx, width, fused_names, v3=True, external_images=external_images)
        return ([[('launch', 0, x) for x in group] for group in plan.groups],
                [('launch', 0, x) for x in plan.init], plan.workspace_bytes, plan.persistent_bytes, [])

    images = dict(external_images or {})
    require(images.keys() == {i for i, k in enumerate(kernels) if isinstance(k, LinkedCudaEntry)},
            'invalid ranked external CUDA image mapping')
    logical = _Planner(ctx, width, v3=True)
    nodes, external, first, gathers, reserved = _analyze(logical, kernels, sites, input_spans, result_span, G)
    tiles, skip, exports = {}, set(), {}
    if tile_mappings is not None:
        tiles, skip, exports, reserved = _plaintext_tiles(nodes, logical, G, param_views, tile_mappings, reserved)
    aliases = [{} for _ in range(G)]
    ranks = [_Rank(logical, r, G) for r in range(G)]
    groups, hcg = [], []
    for s in nodes:
        cmds = []
        for p in ranks:
            p.scratch.end = reserved  # site-local scratch cannot clobber a live gather
        if isinstance(s.op, LocalCudaCall):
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
            _digit_up(s, ranks, first, gathers, cmds, hcg)
        elif s.digit is not None:
            p = ranks[s.digit % G]
            p.ntt(s.reads[0], s.writes[0], logical.basis(s.outputs[0]), False)
            p.flush(cmds)
        elif s.op.name == 'rns.key_switch_inner':
            _switch(s, ranks, param_views, cmds, hcg)
        elif s.op.name in ('rns.rescale_last', 'rns.rescale_basis'):
            _rescale(s, ranks, cmds, hcg)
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
    groups = [(lambda p: True, min(num_slots, 61))] if num_slots is not None else []
    if num_slots is None:
        max_key = max((p['byte_length'] for p in params if p['scope'] == 'evk'), default=1)
        # Leave room in the 64-element fence bank for two slab slots, the
        # compute chain, a scratch fence for cross-rank joins, and fence zero.
        keys = max(2, min(59, target.limits.memory_bytes // (4 * max_key)))
        groups = [(lambda p: p['scope'] == 'evk', keys), (lambda p: p['scope'] != 'evk', 2)]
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


def bind_parameters(order, sites, planner, target, num_slots, pack_slabs):
    """Resolve logical immutable inputs before merging blobs and reassigning slots."""
    resident, operands = {}, []
    for command, *args in order:
        if command == 'param.load_slot':
            param, slot = args
            resident[2 + slot] = param
        else:
            require(command == 'hal.dispatch' and args == [len(operands)], 'invalid CUDA submission order')
            operands.append({j: resident[r] for j, (r, *_) in enumerate(sites[args[0]][-1]) if r >= 2})
    index, slices = planner.finalize_cuda((p for row in operands for p in row.values()), len(target.devices), pack_slabs)
    readers = [tuple(index[p] for p in row.values()) for row in operands]
    mappings, caps = _physical_slots(readers, planner.parameters, target, num_slots)
    views = {(i, j): [(2 + mapping[index[p]], sites[i][-1][j][1], off, n) for off, n in slices[p]]
             for i, (row, mapping) in enumerate(zip(operands, mappings, strict=True)) for j, p in row.items()}
    return views, mappings, caps


@dataclass(eq=False, slots=True)
class _Residency:
    param: int
    slot: int
    previous: object
    first: int
    last: int
    ranks: set = field(default_factory=set)


def schedule_async(groups, init, mappings, target):
    """Batch static sites until a real dependency (collective or new slot version).

    Fence 0 is never signaled, 1 chains compute, 2 is a temporary, and
    3+slot carries the joined ready events for all ranks using that version.
    Each replacement is submitted immediately after the batch containing the
    previous version's LAST reader. At that point fence 1 *is* exactly its
    last-use fence, not a global barrier; unrelated batches needn't finish.
    """
    sites, blocks, versions, resident = [], [], [], {}

    def launch(initializing, rank, site):
        require(site.shared <= target.limits.shared_mem_per_block, 'CUDA launch exceeds shared memory capacity')
        sites.append((initializing, site, rank, 0))

    for _, rank, site in init:
        launch(True, rank, site)
    init_order = [('hal.dispatch_range_async', 0, len(init), 0, 1)] if init else []
    for group, mapping in zip(groups, mappings, strict=True):
        physical = {s: p for p, s in mapping.items()}
        for op, *args in group:
            if op != 'launch':
                symbol = {'collective': 'hal.collective_async', 'fill': 'hal.fill_rank'}[op]
                blocks.append([symbol, *args])
                continue
            rank, site = args
            slots = sorted({r-2 for r, *_ in site.bindings if 2 <= r < _PERSISTENT})
            fresh = any(s not in resident or resident[s].param != physical[s] for s in slots)
            if fresh or not blocks or blocks[-1][0] != 'hal.dispatch_range_async':
                blocks.append(['hal.dispatch_range_async', len(sites), 0])
            block = len(blocks) - 1
            blocks[block][2] += 1
            for s in slots:
                v = resident.get(s)
                if v is None or v.param != physical[s]:
                    v = _Residency(physical[s], s, v, block, block)
                    resident[s] = v
                    versions.append(v)
                v.last = block
                v.ranks.add(rank)
            launch(False, rank, site)

    loads, joins = defaultdict(list), defaultdict(list)
    for v in versions:
        # On first load prefetch before an intervening synchronous collective,
        # but after the preceding compute submit (staging a slab may block on
        # pinned-ring backpressure). For reuse the old reader defines the edge.
        i = v.first
        if v.previous is not None:
            i = v.previous.last + 1
        else:
            while i and blocks[i-1][0] != 'hal.dispatch_range_async':
                i -= 1
        loads[i].append(v)
        joins[v.first].append(3 + v.slot)
    order = []
    for i, cmd in enumerate(blocks):
        for v in loads[i]:
            ready = 3 + v.slot
            for j, r in enumerate(sorted(v.ranks)):
                order.append(('param.load_slot_async', r, v.param, v.slot, int(v.previous is not None),
                              2 if j else ready))
                if j:
                    order.append(('hal.fence_join', ready, ready, 2))
        for ready in joins[i]:
            order.append(('hal.fence_join', 1, 1, ready))
        order.append((*cmd, 1, 1))
    return sites, init_order, order
