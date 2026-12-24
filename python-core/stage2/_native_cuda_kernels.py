"""Plan physical launches for already-resolved, single-queue HAL dispatches.

plan_cuda_sites(kernels, sites, context, word_bytes, fused_names=None, *, evks=None, ...) -> CudaPlan

``kernels`` and ``sites`` are exactly the logical kernel and site lists from
_native_vm._resolve with EVK bindings projected by ``parameter_uses``.
``evks`` maps KeySwitch site (not kernel) ordinals to compact layouts. ``fused_names`` optionally maps
logical kernel ordinal -> NVPTX entry name or linked author Flow kernel;
omit entries that should expand to static kernels. ``external_images`` maps each linked external kernel ordinal
onto its physical CUBIN index. Neither the sites nor their bindings are mutated. CPU
geometry and a primitive's trailing CPU-only workspace span are replaced, not
forwarded. The physical ABI is documented in runtime/cuda/rns_dispatch_kernels.cu.

CudaPlan.init is a tuple of initializer-only Launch records. CudaPlan.groups[i]
is the ordered tuple of inference Launch records replacing logical site i;
insert these *at that site*, preserving all surrounding loads/fences. For an
adjacent ModDown/Add, the second group may materialize both results. The two
other fields, persistent_bytes and workspace_bytes, are the required total
capacities of root 0xffffffff and root 1, respectively (not increments).

Launch fields: image (by convention 0 = static library, 1 = fused image), name, grid, block,
shared (dynamic shared bytes), bindings (tuple of (resource, format, offset,
length), matching _resolve), access (0=RO, 1=RW), aligns (minimum byte
alignment per pointer), constants (u64 slots appended after all pointers).
No launch requires an in-place pair. Deduplicate HCK1 metadata by image/name,
not by logical ordinal. Neither geometry nor constants nor span lengths are executable IDs.
"""
from dataclasses import dataclass, replace
from math import prod
import re

from . import _hds
from ._external_cuda import LinkedCudaEntry
from ._kernel_override import LinkedFlowKernel
from ._native_geometry import CRT, CRT_LIFTS
from ._native_kernels import _catalog, _crt_indices, _embed_suffix, _evk_coordinates, _info, _unbox, _unwrap
from ._native_math import degree, require, root, validate_basis
from ._native_schedule import pack
from ._native_wire import slot_size


_PERSISTENT = 0xffffffff
_RAW, _U32, _U64, _I64, _F64 = range(5)
_ALIGN = (1, 4, 8, 8, 8)
_ARITH = {'rns.poly_add': 'add', 'rns.poly_sub': 'sub', 'rns.poly_neg': 'neg',
          'rns.poly_mul': 'mul', 'rns.poly_madd': 'madd'}
_REINDEX = {'rns.automorphism', 'rns.drop_limbs'}
_THREADS = 256
_NTT_ROW_BITS = 9  # ntt_tile in rns_dispatch_kernels.cu
_MAX_REG_GARNER = 12  # basis_conv in the same static image


@dataclass(frozen=True, slots=True)
class Launch:
    image: int
    name: str
    grid: tuple
    block: tuple
    shared: int
    bindings: tuple
    access: tuple
    aligns: tuple
    constants: tuple
    pt_readers: int = 0  # conditional unpack: logical reader groups, never part of HDS/HCK
    first_read_parent: tuple | None = None  # whole arena capture for a sliced RO port 0; planning only


@dataclass(frozen=True, slots=True)
class CudaPlan:
    init: tuple
    groups: tuple
    persistent_bytes: int
    workspace_bytes: int


def _overlap(a, b):
    r, _, off, size = a
    rr, _, o, n = b
    return r == rr and off < o+n and o < off+size


def _sub(span, relative, size):
    resource, fmt, offset, length = span
    require(0 <= relative and 0 < size <= length-relative, 'CUDA subspan exceeds parent binding')
    return resource, fmt, offset+relative, size


class _Heap:
    def __init__(self, resource):
        self.resource = resource
        self.end = self.peak = 0

    def alloc(self, size, fmt, align=None):
        align = align or _ALIGN[fmt]
        offset = (self.end + align-1) & -align
        require(0 < size < 2**63-offset, 'invalid CUDA allocation size')
        self.end = offset+size
        self.peak = max(self.peak, self.end)
        return self.resource, fmt, offset, size


def _signature(values, types):
    require(tuple(_unbox(v.type) for v in values) == tuple(map(_unbox, types)),
            'CUDA entry signature mismatch')


def _flow_body(op, inputs, outputs):
    """Resolve the single exported function, including transparent boxing casts."""
    decl, = op.regions[0].blocks
    decl = [v.operation for v in decl.operations]
    fn, = (v for v in decl if v.name == 'func.func')
    export, = (v for v in decl if v.name == 'flow.executable_export')
    require(len(decl) == 2 and export.attributes['entry'].value == fn.attributes['sym_name'].value,
            'expected one exported pointwise function')
    b, = fn.regions[0].blocks
    args = tuple(b.arguments)
    _signature(args, inputs)
    ops = [v.operation for v in b.operations]
    ret = ops.pop()
    require(ret.name == 'func.return' and len(ret.operands) == 1, 'expected one pointwise result')
    _signature(ret.operands, outputs)
    alias, body = {}, []
    for inst in ops:
        vals = tuple(alias.get(v, v) for v in inst.operands)
        result, = inst.results
        if inst.name == 'builtin.unrealized_conversion_cast':
            source, = vals
            require(_unbox(source.type) == _unbox(result.type), 'invalid pointwise boxing cast')
            alias[result] = source
        else:
            require(inst.name in _ARITH or inst.name in _REINDEX, f'unsupported pointwise instruction {inst.name}')
            body.append((inst, vals, result))
    value, = ret.operands
    return args, body, alias.get(value, value)


class _Planner:
    def __init__(self, ctx, width, *, v3=False):
        self.site_limit = _hds.MAX_SCHEDULE_SITES if v3 else 16384
        self.ctx, self.width, self.n = ctx, width, degree(ctx)
        self.catalog = _catalog(ctx)
        validate_basis(self.n, tuple(self.catalog.values()), width)
        require(self.n <= 65536, 'CUDA NTT supports N <= 65536')
        self.fmt = _U32 if width == 4 else _U64
        self.row = width*self.n
        self.persist, self.scratch = _Heap(_PERSISTENT), _Heap(1)
        self.tables = {}
        self.init, self.group = [], []
        self.site_count = 0

    def basis(self, ty):
        return tuple(self.catalog[k] for k in _info(ty)['basis'])

    def length(self, ty):
        info = _info(ty)
        require(info['kind'] in ('rns.ct', 'rns.pt', 'rns.poly'), 'unsupported RNS binding type')
        return self.row * len(self.basis(ty)) * info.get('ncomp', 1)

    def launch(self, name, reads, writes, constants=(), *, gx=None, gy=1, shared=0, init=False, image=0, aligns=None):
        gx = (self.n + _THREADS-1)//_THREADS if gx is None else gx
        require(0 < gx < 2**31 and 0 < gy < 2**16, 'invalid CUDA launch dimensions')
        self._append_launch(image, name, (gx, gy, 1), (_THREADS, 1, 1), shared, reads, writes, constants, aligns, init)

    def _append_launch(self, image, name, grid, block, shared, reads, writes, constants, aligns, init):
        require(self.site_count < self.site_limit, 'expanded CUDA plan exceeds the HDS1 site limit')
        bindings, constants = (*reads, *writes), tuple(constants)
        require(0 < len(bindings) <= 4096 and len(constants) <= 4 and
                all(type(c) is int and 0 <= c < 2**64 for c in constants), 'invalid CUDA launch parameters')
        access = (0,)*len(reads) + (1,)*len(writes)
        # Default raw table/CRT records consist of native residue-sized words;
        # u32 row indices, FFT storage and mixed-width accumulators override it.
        aligns = (tuple(self.width if fmt == _RAW else _ALIGN[fmt] for _, fmt, _, _ in bindings)
                  if aligns is None else tuple(aligns))
        for i, ((r, fmt, off, size), a) in enumerate(zip(bindings, aligns, strict=True)):
            require(0 <= r <= _PERSISTENT and 0 <= fmt < len(_ALIGN) and a >= _ALIGN[fmt] and
                    off >= 0 and off % a == 0 and size > 0 and size % _ALIGN[fmt] == 0 and off+size < 2**63,
                    'invalid CUDA binding extent or alignment')
            require(not access[i] or r < 2 or (r == _PERSISTENT and init), 'CUDA write to immutable resource')
            if access[i]:
                require(not any(_overlap(bindings[i], b) for b in bindings[:i]),
                        'overlapping CUDA input/output or temporary')
        self.site_count += 1
        (self.init if init else self.group).append(
            Launch(image, name, grid, block, shared, bindings, access, aligns, constants))

    def static(self, name, reads, writes, constants, *, raw=False, aligns=None, **dims):
        # In this cubin all RO pointers precede all RW pointers (raw_fft's
        # single Z is RW, as are the two key_switch accumulators).
        symbol = 'hefra_' + name + ('' if raw else f'_u{8*self.width}')
        self.launch(symbol, reads, writes, constants, aligns=aligns, **dims)

    def table(self, kind, rows, stride, align, initialize, *, arrays=1):
        """Reuse contiguous records when a projected basis is a slice (not a set).

        Multiple arrays are initialized together for the twiddle pair. Never
        gather by 'first prime + length': e.g. a lower-level Q || P need not
        be contiguous in the full-basis allocation.
        """
        rows = tuple(rows)
        require(rows, 'empty persistent CUDA table')
        cache = self.tables.setdefault(kind, {})
        if rows not in cache:
            for keys, spans in cache.items():
                for i, key in enumerate(keys):
                    if key == rows[0] and keys[i:i+len(rows)] == rows:
                        return tuple(_sub(s, i*stride, len(rows)*stride) for s in spans)
            spans = tuple(self.persist.alloc(len(rows)*stride, _RAW, align) for _ in range(arrays))
            initialize(rows, *spans)
            cache[rows] = spans
        return cache[rows]

    def mods(self, qs):
        def init(rows, m):
            stride = 4*self.width
            for i, q in enumerate(rows):
                self.static('init_mod', (), (_sub(m, i*stride, stride),), (self.n, q), gx=1, init=True)
        m, = self.table('mods', qs, 4*self.width, self.width, init)
        return m

    def twiddles(self, qs):
        m = self.mods(qs)
        def init(rows, fwd, inv):
            for i, q in enumerate(rows):
                rec = _sub(m, i*4*self.width, 4*self.width)
                dest = tuple(_sub(s, i*self.row, self.row) for s in (fwd, inv))
                self.static('init_twiddles', (rec,), dest, (self.n, root(self.n, q)), init=True)
        return self.table('twiddles', qs, self.row, self.width, init, arrays=2)

    def pairs(self, qs, radices):
        d = len(radices)
        require(0 < d <= 64, 'CUDA Garner supports 1..64 digits')
        # Cache complete rows, keyed by the ordered column basis. A slice is
        # reusable only at the same stride and with ALL its columns unchanged.
        def init(rows, p):
            self.static('init_pairs', (self.mods(rows), self.mods(radices)), (p,), (d,),
                        gx=1, gy=len(rows), init=True)
        p, = self.table(('pairs', tuple(radices)), qs, 2*self.width*d, self.width, init)
        return p

    def indices(self, indices):
        # Each u64 packs (u32 start, u32 count) for a run of consecutive
        # indices. Preserve gather order, including isolated/descending rows.
        def init(rows, x):
            require(all(0 <= i < 2**32 for i in rows) and len(rows) < 2**32, 'invalid CUDA row index')
            i = 0
            while i < len(rows):
                first, runs = i, []
                while len(runs) < 4 and i < len(rows):
                    j = i + 1
                    while j < len(rows) and rows[j] == rows[j-1]+1:
                        j += 1
                    runs.append(((j-i) << 32) | rows[i])
                    i = j
                count = i-first
                self.static('init_indices', (), (_sub(x, first*4, count*4),), runs+[0]*(4-len(runs)),
                            raw=True, gx=(count+_THREADS-1)//_THREADS, init=True, aligns=(4,))
        x, = self.table('indices', indices, 4, 4, init)
        return x

    def copy(self, src, out, qs):
        require(src[3] == out[3] == len(qs)*self.row, 'invalid CUDA copy extent')
        self.static('copy', (src, self.mods(qs)), (out,), (self.n,), gy=len(qs))

    def simple(self, op, reads, out):
        qs = self.basis(op.results[0].type)
        m, w = self.mods(qs), self.width
        if op.name in _ARITH:
            self.static('poly_'+_ARITH[op.name], (*reads, m), (out,), (self.n,), gy=len(qs))
        elif op.name == 'rns.drop_limbs':
            src = self.basis(op.operands[0].type)
            x = self.indices(map(src.index, qs))
            self.static('drop_limbs', (*reads, x, m), (out,), (self.n,), aligns=(w, 4, w, w), gy=len(qs))
        else:
            require(op.name == 'rns.automorphism', 'unsupported CUDA pointwise op')
            domain = _info(op.result.type)['domain']
            g = int(op.attributes['galois_elt']) % (2*self.n)
            require(domain in ('coeff', 'ntt') and g%2 == 1, 'invalid automorphism')
            self.static('automorphism_'+domain, (*reads, m), (out,), (self.n, g), gy=len(qs))

    def ntt(self, src, out, qs, inverse):
        # Same phase split as rns_cuda.cu::ntt: low-distance stages own
        # contiguous rows; high-distance stages own interleaved columns.
        k = self.n.bit_length()-1
        a = min(k, _NTT_ROW_BITS)
        b = k-a
        c = min(5, 10-b)
        phases = [('rows', 1 << b, self.width << a)]
        if b:
            phases.append(('cols', 1 << (a-c), self.width << (b+c)))
        if not inverse:
            phases.reverse()
        m = self.mods(qs)
        tw = self.twiddles(qs)[int(inverse)]
        for i, (axis, tiles, shared) in enumerate(phases):
            dst = self.scratch.alloc(out[3], self.fmt) if i+1 < len(phases) else out
            self.static(('intt_' if inverse else 'ntt_')+axis, (src, tw, m), (dst,), (self.n,),
                        gx=tiles, gy=len(qs), shared=shared)
            src = dst

    def crt(self, op, src, out, qs):
        src_qs = self.basis(op.operands[0].type)
        selection = _crt_indices(op, self.ctx)
        radices = tuple(src_qs[i] for i in selection)
        keep = None if op.name in CRT_LIFTS else tuple(map(src_qs.index, qs))
        self.crt_rows(op.name, src, selection, radices, qs, out, src, keep,
                      basis_conv='hefra.basis_conv' in op.attributes)

    def crt_rows(self, name, digit_src, selection, radices, qs, out, keep_src=None, keep=None, *, basis_conv=False):
        """Garner and project; digit and surviving rows need not share storage."""
        d, w = len(radices), self.width
        require(0 < d <= 64 and len(selection) == d and
                all(0 <= i < digit_src[3]//self.row for i in selection), 'invalid CUDA Garner rows')
        sources = (digit_src, self.indices(selection), self.mods(radices), self.pairs(radices, radices))
        constants = self.n, d
        if basis_conv and name in CRT_LIFTS and 1 < d <= _MAX_REG_GARNER:
            require(0 < len(qs) < 2**16 and out[3] == len(qs)*self.row, 'invalid CUDA basis conversion extent')
            self.static('basis_conv', (*sources, self.mods(qs), self.pairs(qs, radices)), (out,),
                        (*constants, len(qs)), aligns=(w, 4, w, w, w, w, w))
            return
        work = self.scratch.alloc((d+1)*self.row, _RAW, w)
        self.static('garner', sources, (work,), constants, aligns=(w, 4, w, w, w))
        reads = (work, self.mods(qs), self.pairs(qs, radices))
        if name in CRT_LIFTS:
            self.static('mod_up', reads, (out,), constants, gy=len(qs))
        else:
            require(len(keep) == len(qs) and all(0 <= i < keep_src[3]//self.row for i in keep),
                    'invalid surviving CRT rows')
            require(name != 'rns.rescale_last' or d == 1, 'rescale_last expects one removed prime')
            self.static(name.removeprefix('rns.'), (keep_src, self.indices(keep), *reads), (out,), constants,
                        aligns=(w, 4, w, w, w, w), gy=len(qs))

    def ntt_crt(self, site, reads, out, *, basis_conv=False):
        """One logical read of A, split only after closed arena and slot placement."""
        qs = tuple(self.catalog[i] for i in site.dst_basis)
        radices = tuple(self.catalog[i] for i in site.removed_basis)
        b, d = len(qs), len(radices)
        a, *z = reads
        keep = _sub(a, 0, b*self.row)
        suffix = _sub(a, b*self.row, d*self.row)
        m, pairs = self.mods(qs), self.pairs(qs, radices)
        mark = self.scratch.end
        # Two launches can reuse dead U for C. A single center/basis_conv
        # needs them disjoint; its inverse tile can instead borrow the lower
        # max(B,D) rows before C is live, even when D > B.
        fused = basis_conv and 1 < d <= _MAX_REG_GARNER
        lower = self.scratch.alloc(max(b, d)*self.row, self.fmt)
        c = _sub(lower, 0, b*self.row)
        if fused or d == 1:
            u = self.scratch.alloc(d*self.row, self.fmt)
            if fused:
                self.scratch.end = mark
        else:
            u = _sub(lower, 0, d*self.row)
        live = self.scratch.end
        first = len(self.group)
        self.ntt(suffix, u, radices, inverse=True)
        self.scratch.end = live  # any inverse tile is dead
        if d == 1:
            self.static('ntt_crt_center', (u, m), (c,), (self.n, radices[0]), gy=b)
        else:
            self.crt_rows('rns.mod_up', u, tuple(range(d)), radices, qs, c, basis_conv=fused)
        # Only C survives. Two-pass transforms ping-pong C -> tile -> R;
        # for a single pass R must instead live alongside C.
        self.scratch.end = c[2] + c[3]
        r = c if self.n > (1 << _NTT_ROW_BITS) else self.scratch.alloc(c[3], self.fmt)
        self.ntt(c, r, qs, inverse=False)
        self.static('ntt_crt_correct_add' if z else 'ntt_crt_correct', (keep, r, m, pairs, *z),
                    (out,), (self.n, d), gy=b)
        if a[0] == 0:
            # A conditional resident PT copy must forward BOTH slices and
            # retire exactly one logical reader, not two independent views.
            for i in (first, -1):
                self.group[i] = replace(self.group[i], first_read_parent=a)
        self.scratch.end = mark

    def key_switch(self, digits, evk, layout, writes, qs, *, max_digits=1):
        # A key can be shared by many levels. Use the uploaded stride and
        # local digit positions even for a lower-level invocation.
        require(layout is not None and digits and len(writes) == 2 and
                evk[3] == layout.size == 2*self.row*len(layout.basis)*len(layout.digits),
                'incorrect projected EVK extent')
        require(type(max_digits) is int and 1 <= max_digits <= 4, 'invalid KeySwitch dispatch width')
        spans, ids = zip(*digits, strict=True)
        local = tuple(layout.digits.index(d) for d in ids)
        if max_digits > 1:
            require(all(0 <= i < 65536 for i in local), 'KeySwitch local digit exceeds 16 bits')
            # Even the first chunk must not destroy inputs of a later one.
            require(not any(_overlap(out, src) for out in writes for src in spans),
                    'overlapping KeySwitch input/output')
        indices, m, w = self.indices(map(layout.basis.index, qs)), self.mods(qs), self.width
        for pos in range(0, len(spans), max_digits):
            chunk = spans[pos:pos+max_digits]
            packed = sum(i << (16*t) for t, i in enumerate(local[pos:pos+max_digits]))
            d = len(chunk)
            name = 'key_switch_inner' if d == 1 else f'key_switch_inner_d{d}'
            self.static(name, (*chunk, evk, indices, m), writes,
                        (self.n, len(layout.basis), packed, int(pos != 0)),
                        aligns=(w,)*d + (w, 4, w, w, w), gy=len(qs))

    def raw(self, op, raw):
        n, bits = self.n, _info(op.result.type)['scale_bits']
        slots = op.operands[0].type.shape[0]
        require(0 < slots <= n//2 and 0 < bits < 0x7ff0000000000000, 'invalid CUDA CKKS scale or slot count')
        def init(_, r):
            self.static('init_encode_roots', (), (r,), (n,), init=True, raw=True, aligns=(16,))
        roots, = self.table('encode_roots', (n,), 32*n, 16, init)
        # Keep C live after this subroutine. All larger FFT temporaries expire
        # before coeff_to_ntt, so the transform can reuse their storage.
        coeff = self.scratch.alloc(8*n, _I64)
        live = self.scratch.end
        pad = self.scratch.alloc(4*n, _F64)
        top = self.scratch.alloc(4, _RAW, 4)
        z = self.scratch.alloc(32*n, _RAW, 16)
        gx = (n//2 + _THREADS-1)//_THREADS
        def init_map(_, m):
            self.static('init_slot_map', (), (m,), (n,), init=True, raw=True, gx=gx, aligns=(4,))
        slot_map, = self.table('slot_map', (n,), 4*(n//2), 4, init_map)
        self.static('raw_prepare', (raw,), (pad, top), (n, slots), raw=True, gx=1, aligns=(8, 8, 4))
        self.static('raw_embed', (pad, top, slot_map), (z,), (n,), raw=True, gx=gx, aligns=(8, 4, 4, 16))
        for h in range(n.bit_length()-1):
            self.static('raw_fft', (roots,), (z,), (n, 1 << h), raw=True, gx=gx, aligns=(16, 16))
        self.static('online_encode', (z, roots, pad, top), (coeff,), (n, bits), raw=True,
                    aligns=(16, 16, 8, 4, 8))
        self.scratch.end = live
        return coeff

    def primitive(self, op, route, reads, writes):
        name, out = op.name, writes[0]
        qs = self.basis(op.results[0].type)
        if name in _ARITH or name in _REINDEX:
            self.simple(op, reads, out)
        elif name in ('rns.ntt', 'rns.intt'):
            self.ntt(reads[0], out, qs, name == 'rns.intt')
        elif name == 'rns.embed_p':
            src = self.basis(op.operands[0].type)
            special = _embed_suffix(self.ctx, src, qs)
            require(reads[0][3] == len(src)*self.row and out[3] == len(qs)*self.row, 'EmbedP binding extent')
            self.static('embed_p', (*reads, self.mods(qs), self.pairs(src, special)), writes,
                        (self.n, len(special)), gy=len(qs))
        elif name in CRT:
            self.crt(op, reads[0], out, qs)
        elif name == 'rns.encode_ckks':
            mark = self.scratch.end
            coeff = self.raw(op, reads[0]) if route == 'raw' else reads[0]
            # The two-pass transform can ping-pong out -> tmp -> out. The
            # one-pass transform needs a distinct conversion destination.
            two_pass = self.n > (1 << _NTT_ROW_BITS)
            poly = out if two_pass else self.scratch.alloc(out[3], self.fmt)
            self.static('coeff_to_ntt', (coeff, self.mods(qs)), (poly,), (self.n,), gy=len(qs))
            if two_pass:
                self.scratch.end = mark  # any online i64 coeff buffer is dead
            self.ntt(poly, out, qs, False)
        elif name == 'rns.mod_reduce':
            ty = op.operands[0].type
            bits = ty.element_type.width
            require(bits in (32, 64) and reads[0][3] == len(qs)*self.n*(bits//8), 'invalid modular accumulator')
            self.static(f'mod_reduce{bits}', (reads[0], self.mods(qs)), (out,), (self.n,),
                        aligns=(bits//8, self.width, self.width), gy=len(qs))
        elif name == 'rns.ct_pack' and len(reads) in (2, 3):
            self.static('ct_pack3' if len(reads) == 3 else 'ct_pack', (*reads, self.mods(qs)), writes,
                        (self.n,), gy=len(qs))
        elif name == 'rns.ct_unpack' and len(writes) in (2, 3):
            self.static('ct_unpack3' if len(writes) == 3 else 'ct_unpack', (*reads, self.mods(qs)), writes,
                        (self.n,), gy=len(qs))
        elif name == 'rns.pt_unpack':
            self.static('pt_unpack', (*reads, self.mods(qs)), writes, (self.n,), gy=len(qs))
            if 'hefra.pt_readers' in op.attributes:
                self.group[-1] = replace(self.group[-1], pt_readers=int(op.attributes['hefra.pt_readers']))
        elif name == 'rns.ct_pack':
            for i, val in enumerate(reads):
                self.copy(val, _sub(out, i*val[3], val[3]), qs)
        elif name == 'rns.ct_unpack':
            for i, val in enumerate(writes):
                self.copy(_sub(reads[0], i*val[3], val[3]), val, qs)
        else:
            raise ValueError(f'unsupported single-device CUDA instruction {name}')

    def flow(self, op, inputs, outputs, reads, writes, fused):
        if 'hefra.ntt_crt' in op.attributes:
            from ._native_ntt_crt import checked_ntt_crt_body
            require(fused is None, 'NTT-CRT cannot use a pointwise image')
            site = checked_ntt_crt_body(op, inputs, outputs, self.ctx)
            self.ntt_crt(site, reads, writes[0], basis_conv='hefra.basis_conv' in op.attributes)
            return
        args, body, result = _flow_body(op, inputs, outputs)
        env = dict(zip(args, reads, strict=True))
        out, = writes
        if isinstance(fused, LinkedFlowKernel):
            require(all(inst.name in _ARITH for inst, _, _ in body),
                    'flow_overrides require pointwise arithmetic without reindexing')
            qs = self.basis(outputs[0])
            self.launch(fused.entry, (*reads, self.mods(qs)), (out,), (self.n,), image=fused.image, gy=len(qs))
            return
        if 'hefra.mac_width' in op.attributes:
            # Recheck the outlined scalar semantics and operand order; don't
            # substitute a kernel merely because an attribute names a width.
            k = int(op.attributes['hefra.mac_width'])
            acc = len(args) - 2*k
            require(fused is None and k in (4, 8) and acc in (0, 1) and len(body) == k and
                    all(t == outputs[0] for t in inputs), 'invalid CUDA MAC signature')
            last = args[-1] if acc else None
            for t, (inst, vals, v) in enumerate(body):
                pair = args[2*t:2*t+2]
                expected = ('rns.poly_mul', pair) if last is None else ('rns.poly_madd', (*pair, last))
                require((inst.name, vals) == expected, 'invalid CUDA MAC chain')
                last = v
            require(last == result, 'invalid CUDA MAC result')
            qs = self.basis(outputs[0])
            c = reads[-1] if acc else reads[0]
            self.static(f'poly_mac{k}', (*reads[:2*k], c, self.mods(qs)), (out,), (self.n, acc), gy=len(qs))
            return
        if fused is not None:
            # NVPTX bakes in N, ordered moduli and any reindexing maps. Only
            # data pointers cross the ABI, in exported argument/result order.
            self.launch(fused, reads, (out,), image=1, gy=len(self.basis(outputs[0])))
            return
        # Materialize SSA temporaries once. Closed live intervals are essential:
        # an operand that dies in instruction i cannot alias its result at i.
        starts, ends, sizes = {}, {}, {}
        for i, (_, vals, v) in enumerate(body):
            for a in vals:
                if a in starts:
                    ends[a] = i
            if v != result:
                starts[v] = ends[v] = i
                sizes[v] = self.length(v.type)
        offsets, size = pack(sizes, starts, ends)
        if size:
            storage = self.scratch.alloc(size, self.fmt)
            env.update({v: _sub(storage, off, sizes[v]) for v, off in offsets.items()})
        if result not in env:
            env[result] = out
        for inst, vals, v in body:
            self.simple(inst, [env[a] for a in vals], env[v])
        if env[result] != out:  # Export can return a boxed argument directly.
            self.copy(env[result], out, self.basis(outputs[0]))

    def fuse_down_add(self, groups):
        """Only fuse adjacent physical operations across two logical sites.

        Keep Garner at the producer and read the addend at the consumer (possibly
        after a slot load). Do not move a slot read from the producer. Write BOTH
        results: the ModDown span can have other users, including a host download
        not represented in `sites`. No assumption about logical SSA lifetimes.
        """
        if not groups or len(groups[-1]) < 2:
            return
        down, add = groups[-1][-1], self.group[0]
        suffix = f'_u{8*self.width}'
        if (down.image or add.image or down.name != 'hefra_mod_down'+suffix or
                add.name != 'hefra_poly_add'+suffix or down.grid != add.grid or
                down.constants[:1] != add.constants):
            return
        a, keep, work, mods, pairs, mid = down.bindings
        x, y, add_mods, out = add.bindings
        if a[0] != 0 or mods != add_mods or mid not in (x, y):
            return
        b = y if mid == x else x
        if not (mid[1] == b[1] == out[1] and mid[3] == b[3] == out[3]):
            return
        # A closed arena lifetime at *each* site is insufficient: out may
        # reuse a or work from the previous site. No in-place ABI needed.
        reads = (a, keep, work, mods, pairs, b)
        if any(_overlap(w, r) for w in (mid, out) for r in reads) or _overlap(mid, out):
            return
        rest = self.group[1:]
        self.group = []
        self.site_count -= 2
        self.static('mod_down_add', reads, (mid, out), down.constants, gx=down.grid[0], gy=down.grid[1],
                    aligns=(*down.aligns[:-1], add.aligns[0], down.aligns[-1], add.aligns[-1]))
        self.group.extend(rest)
        groups[-1] = groups[-1][:-1]

    def logical_ports(self, entry, bindings, evk=None):
        """Validate whole SSA bindings, including any single-rank EVK projection."""
        impl, inputs, outputs, logical_workspace, _ = entry
        op, route = _unwrap(impl)
        count = len(inputs) + len(outputs)
        require(len(bindings) == count + bool(logical_workspace), 'CUDA logical binding count mismatch')
        reads = tuple(tuple(b) for b in bindings[:len(inputs)])
        writes = tuple(tuple(b) for b in bindings[len(inputs):count])
        require(writes, 'CUDA logical kernel has no outputs')
        ports = reads+writes
        for i, (span, ty) in enumerate(zip(ports, (*inputs, *outputs), strict=True)):
            if i == 0 and op.name == 'rns.encode_ckks':
                fmt, size = (_I64, 8*self.n) if route == 'coeff' else (_F64, 8*ty.shape[0])
            elif i == len(inputs)-1 and op.name == 'rns.key_switch_inner':
                # Ranked analysis still sees the logical file extent. After
                # projection, each physical launch checks its own rank view.
                if evk is None:
                    basis, digits = _evk_coordinates(op, self.ctx, self.catalog)
                    fmt, size = self.fmt, 2 * self.row * len(basis) * len(digits)
                else:
                    fmt, size = self.fmt, evk.size
            elif i == 0 and op.name == 'rns.mod_reduce':
                fmt, size = _RAW, prod(ty.shape)*(ty.element_type.width//8)
            else:
                fmt, size = self.fmt, self.length(ty)
            r, form, off, length = span
            require(form == fmt and length == size and size > 0 and off >= 0 and off % _ALIGN[fmt] == 0 and
                    off + size < 2**63, 'invalid CUDA logical binding format or extent')
            require(r == 0 or (i < len(inputs) and 2 <= r < _PERSISTENT), 'invalid logical CUDA resource')
            if i >= len(inputs):
                # Check even across component copies/individual launches: an
                # output may never clobber an input to a later subdispatch.
                require(all(rr != r or o+n <= off or off+size <= o for rr, _, o, n in ports[:i]),
                        'overlapping logical CUDA output binding')
        if op.name != 'flow.executable':
            _signature(op.operands, inputs)
            _signature(op.results, outputs)
        return op, route, reads, writes

    def external_site(self, entry, bindings, image, grid, block, shared):
        g = entry.geometry
        require((grid, block, shared) == (g.grid, g.block, g.shared_bytes), 'external CUDA site geometry mismatch')
        require(len(bindings) == 2 and entry.contract['binding_format'] == [self.fmt, self.fmt],
                'external CUDA ciphertext signature mismatch')
        ports = tuple(map(tuple, bindings))
        # Slot resources hold parameters, not ciphertexts. Imported kernels
        # cannot access planner workspace, persistent storage, or a sub-limb.
        for r, fmt, off, n in ports:
            require(r == 0 and fmt == self.fmt and n == entry.byte_length,
                    'expected whole arena ciphertexts for external CUDA dispatch')
        self.group = []
        self._append_launch(image, entry.entry, grid, block, shared, ports[:1], ports[1:], entry.constants,
                            entry.contract['binding_min_align'], False)

    def site(self, entry, bindings, fused, evk):
        op, route, reads, writes = self.logical_ports(entry, bindings, evk)
        self.group = []
        self.scratch.end = 0  # single queue: previous site and its scratch are dead
        if op.name == 'flow.executable':
            self.flow(op, entry[1], entry[2], reads, writes, fused)
        else:
            require(fused is None, 'NVPTX selection must reference a flow.executable')
            if op.name == 'rns.key_switch_inner':
                active = _info(op.operands[-1].type)['active_digits']
                require(len(set(active)) == len(active), 'invalid projected EVK digits')
                cap = int(op.attributes['hefra.ks_digits']) if 'hefra.ks_digits' in op.attributes else 1
                self.key_switch(list(zip(reads[:-1], active, strict=True)), reads[-1], evk, writes,
                                self.basis(op.results[0].type), max_digits=cap)
            else:
                self.primitive(op, route, reads, writes)
        require(self.group, 'empty CUDA site expansion')


def slot_schedule(readers, parameters, limit):
    """Single-queue LRU. Pin each site's entire read set until submit.

    Unlike a one-load-per-parameter schedule, an evicted parameter can be
    reloaded in a different slot. Reserve the peak byte length of each slot.
    """
    require(type(limit) is int and limit > 0, 'parameter slot count must be positive')
    caps, resident, touched, schedule, mappings = [], {}, {}, [], []
    for i, read in enumerate(readers):
        needed = dict.fromkeys(read)
        require(len(needed) <= limit, 'simultaneous parameter operands exceed slot budget')
        for p in needed:
            if p not in resident:
                if len(caps) < limit:
                    slot = len(caps)
                    caps.append(0)
                else:
                    victim = min((v for v in resident if v not in needed), key=touched.__getitem__)
                    slot = resident.pop(victim)
                resident[p] = slot
                caps[slot] = max(caps[slot], slot_size(parameters[p]))
                schedule.append(('load', p, slot))
            touched[p] = i
        mappings.append({p: resident[p] for p in needed})
        schedule.append(('dispatch', i, None))
    return schedule, mappings, caps


def plan_cuda_sites(kernels, sites, context, word_bytes, fused_names=None, *, v3=False, external_images=None,
                    host_boundaries=False, evks=None):
    """See the module docstring for the logical input and physical launch ABI."""
    planner = _Planner(context, word_bytes, v3=v3)
    fused = {} if fused_names is None else dict(fused_names)
    require(all(type(i) is int and 0 <= i < len(kernels) and
                (isinstance(s, LinkedFlowKernel) or isinstance(s, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,254}', s))
                for i, s in fused.items()),
            'invalid fused CUDA kernel mapping')
    external = {} if external_images is None else dict(external_images)
    require(all(type(i) is int and type(idx) is int and idx >= 0 for i, idx in external.items()) and
            external.keys() == {i for i, k in enumerate(kernels) if isinstance(k, LinkedCudaEntry)} and
            external.keys().isdisjoint(fused), 'invalid external CUDA image mapping')
    if not (fused or external or host_boundaries) and isinstance(sites, (list, tuple)) and sites:
        from . import _cpp_physical
        mode = _cpp_physical.backend()
        if mode != 'python':
            result = _cpp_physical.cuda(planner, kernels, sites, evks or {})
            if mode == 'shadow':
                reference = _expand_sites(_Planner(context, word_bytes, v3=v3), kernels, sites, fused, external,
                                          host_boundaries, evks)
                if result != reference:
                    raise AssertionError('CUDA launches, table order or high water differ from Python')
            return result
    return _expand_sites(planner, kernels, sites, fused, external, host_boundaries, evks)


def _expand_sites(planner, kernels, sites, fused, external, host_boundaries, evks):
    groups = []
    for i, _, grid, block, shared, bindings in sites:
        require(0 <= i < len(kernels), 'unknown logical CUDA kernel ordinal')
        if i in external:
            planner.external_site(kernels[i], bindings, external[i], grid, block, shared)
        else:
            planner.site(kernels[i], bindings, fused.get(i), (evks or {}).get(len(groups)))
            # Logical device sites need not be adjacent in a mixed host/device program.
            if not host_boundaries:
                planner.fuse_down_add(groups)
        groups.append(tuple(planner.group))
    require(groups or host_boundaries, 'empty CUDA plan')
    return CudaPlan(tuple(planner.init), tuple(groups), planner.persist.peak, planner.scratch.peak)
