"""Tiled CPU workgroup entries, specialized directly from native MLIR SSA.

One PIC image per Plan. Each k<i> takes its RO ports, its RW results, then its
optional RAW_BYTES scratch span. Each EVK is ONE canonical file binding
[stored digit][stored Q||P limb][b,a][coefficient].
"""
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from ._native_geometry import CRT, CRT_LIFTS, geometry_for_tile
from ._native_math import degree, encode_constant, encoder_source, ntt_tables, require, validate_basis


# HEFRA_BINDING_FORMAT (DispatchABI.h)
_RAW, _U32, _U64, _I64, _F64 = range(5)
_ARITH = {'rns.poly_add': 'addm({0},{1},q)', 'rns.poly_sub': 'subm({0},{1},q)',
          'rns.poly_neg': 'subm(0,{0},q)', 'rns.poly_mul': 'mulm({0},{1},q)',
          'rns.poly_madd': 'addm(mulm({0},{1},q),{2},q)'}
_REINDEX = {'rns.drop_limbs', 'rns.automorphism'}


def _get(context, key):
    return getattr(context, key) if hasattr(context, key) else context[key]


def _catalog(context):
    result = {}
    for key in ('working_prime_universe', 'ordered_P'):
        for item in _get(context, key):
            if isinstance(item, int) or hasattr(item, '__int__'):
                i = q = int(item)
            else:
                i, q = int(item['id']), int(item['value'])
            require(i not in result, 'duplicate prime ID')
            result[i] = q
    return result


def _unbox(t):
    from ..mlir import ir
    if isinstance(t, ir.RankedTensorType) and t.rank == 0 and t.encoding is None:
        return t.element_type
    return t


def _info(t):
    from ..mlir import inspect_type
    return inspect_type(_unbox(t))


def _unwrap(op):
    if isinstance(op, tuple):
        op, route = op
        require(op.operation.name == 'rns.encode_ckks' and route in ('raw', 'coeff'), 'invalid kernel route')
    else:
        route = 'raw'
    return op.operation, route


def _evk_coordinates(op, context, catalog):
    """The source layout captured when the logical EVK operand was still available."""
    if 'hefra.evk_source' in op.attributes:
        source = op.attributes['hefra.evk_source']
        return tuple(source['basis']), tuple(source['digits'])
    return tuple(catalog.values()), tuple(range(len(_get(context, 'digit_partition'))))


def _crt_indices(op, context):
    src, dst = (tuple(_info(v.type)['basis']) for v in (op.operands[0], op.results[0]))
    if op.name == 'rns.mod_raise':
        # Center the joint CRT representative, not each limb or digit.
        return tuple(range(len(src)))
    if op.name == 'rns.mod_up':
        i = int(op.attributes['digit_idx'])
        if 'hefra.digit_width' in op.attributes:
            # Partition the GLOBAL working catalog, then intersect the active
            # basis. Chunking `src` could silently renumber a surviving row.
            width = int(op.attributes['hefra.digit_width'])
            nwork = len(_get(context, 'working_prime_universe'))
            require(width > 0 and 0 <= i * width < nwork, 'invalid digit width or original digit ID')
            row = tuple(_catalog(context))[i * width:min((i + 1) * width, nwork)]
        else:
            digits = _get(context, 'digit_partition')
            require(0 <= i < len(digits), 'invalid original digit ID')
            row = digits[i]
        ids = [int(x) for x in row if int(x) in src]
        require(ids, 'mod_up cannot select an empty digit')
    else:
        require(set(dst) <= set(src), 'rescale with inserted primes is not supported')
        ids = [x for x in src if x not in dst]
        require(ids, 'empty CRT divisor')
    return tuple(src.index(x) for x in ids)


def _embed_suffix(context, src, dst):
    special = tuple(_get(context, 'ordered_P'))
    require(src and special and dst == src + special and
            any(src == tuple(basis) for basis in _get(context, 'basis_at_level')),
            'expected C2S EmbedP from B to ordered B || P')
    return special


def check_ntt_crt_dispatch(entry, context, access):
    """A typed Flow group has no coefficient primitive's trailing scratch port.

    Only the physical CUDA planner owns its transient workspace. The logical
    grid still tiles the B output rows like any other whole-poly Flow export.
    """
    exe, inputs, outputs, work, geometry = entry
    require(exe.name == 'flow.executable' and len(inputs) in (1, 2) and len(outputs) == 1
            and (len(inputs) == 1 or inputs[1] == outputs[0]) and tuple(access) == (0,)*len(inputs)+(1,)
            and not work and not scratch_count(exe, context), 'invalid logical NTT-CRT signature')
    rows = len(_info(outputs[0])['basis'])
    require(geometry == geometry_for_tile(exe.name, degree(context), rows, geometry.tile_n, 0),
            'invalid logical NTT-CRT geometry')


def scratch_count(op, context):
    return len(_crt_indices(op, context)) if op.name in CRT else 0


def workspace_size(op, context):
    op, route = _unwrap(op)
    if op.name == 'rns.encode_ckks' and route == 'raw':
        return 40*degree(context)  # two i128 coordinates + an i64 coefficient
    return 0


_CORE = r'''
// Not every specialized image needs every arithmetic primitive.
#define HELPER static inline __attribute__((unused))
HELPER word addm(word a, word b, word q) {
  word s=a+b;
  return (FULL_U32 && s<a) || s>=q ? s-q : s;
}
HELPER word subm(word a, word b, word q) { return a>=b ? a-b : a+q-b; }
HELPER word mulm(word a, word b, word q) { return ((dword)a*b)%q; }
HELPER size_t reverse_bits(size_t x) {
  size_t y=0;
  for (unsigned i=0; i<LOGN; ++i,x>>=1) y=(y<<1)|(x&1);
  return y;
}
static int check(const HefraCpuDispatchState *s, const HefraCpuWorkgroupState *wg,
                 size_t argc, size_t reads, const uint64_t *lens, const uint32_t *align,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t scratch_bytes, uint32_t scratch_align) {
  if (!s || s->abi_version!=HEFRA_DISPATCH_ABI_VERSION || s->struct_size<sizeof(*s) ||
      !wg || wg->struct_size<sizeof(*wg) || s->binding_count!=argc || s->constant_count ||
      !s->binding_ptrs || !s->binding_lengths) return 0;
  const uint32_t grid[3]={gx,gy,gz};
  for (unsigned d=0; d<3; ++d)
    if (s->workgroup_count[d]!=grid[d] || s->workgroup_size[d]!=1 || wg->workgroup_id[d]>=grid[d]) return 0;
  if (scratch_bytes && (!wg->local_scratch || wg->local_scratch_bytes<scratch_bytes ||
      !scratch_align || (uintptr_t)wg->local_scratch%scratch_align)) return 0;
  for (size_t i=0; i<argc; ++i) {
    uintptr_t p=(uintptr_t)s->binding_ptrs[i];
    if (!p || p%align[i] || s->binding_lengths[i]!=lens[i] || p>UINTPTR_MAX-lens[i]) return 0;
    if (i>=reads) for (size_t j=0; j<i; ++j) {
      uintptr_t r=(uintptr_t)s->binding_ptrs[j];
      if (p<r+lens[j] && r<p+lens[i]) return 0;
    }
  }
  return 1;
}
HELPER int copy_canonical(word *dst, const word *src, size_t n, word q) {
  for (size_t j=0; j<n; ++j) {
    word x=src[j];
    if (x>=q) return 0;
    dst[j]=x;
  }
  return 1;
}
// At stage h, twiddle i is psi^bitrev(2^h+i). The first twiddle is
// precomputed; incrementing i flips its low t ones and the following zero.
// Storing the LOGN multiplicative deltas avoids an N-word table per prime.
HELPER void transform(word *a, word q, const word *first, const word *delta, word inv_n, int inverse) {
  for (unsigned s=0; s<LOGN; ++s) {
    unsigned h=inverse ? LOGN-1-s : s;
    size_t groups=(size_t)1<<h, stride=N/(2*groups);
    word w=first[h];
    for (size_t i=0; i<groups; ++i) {
      word *lo=a+2*i*stride, *hi=lo+stride;
      for (size_t j=0; j<stride; ++j) {
        word x=lo[j], y=hi[j];
        if (inverse) { lo[j]=addm(x,y,q); hi[j]=mulm(subm(x,y,q),w,q); }
        else { word t=mulm(y,w,q); lo[j]=addm(x,t,q); hi[j]=subm(x,t,q); }
      }
      if (i+1<groups) w=mulm(w,delta[__builtin_ctzll(i+1)],q);
    }
  }
  if (inverse) for (size_t j=0; j<N; ++j) a[j]=mulm(a[j],inv_n,q);
}
HELPER word project(const uint64_t *digits, const word *radix, size_t k, word q, int negative) {
  // Horner from -1 projects the representative minus the full CRT product.
  word x=negative ? q-1 : 0;
  while (k) { --k; x=((dword)x*radix[k]+digits[k])%q; }
  return x;
}
'''


class _Image:
    def __init__(self, context, width):
        self.context, self.n, self.width = context, degree(context), width
        self.catalog = _catalog(context)
        validate_basis(self.n, tuple(self.catalog.values()), width)
        self.arrays, self.entries, self.meta = {}, [], []
        self.raw = False

    def array(self, ctype, values):
        key = ctype, tuple(values)
        if key not in self.arrays:
            self.arrays[key] = f't{len(self.arrays)}'
        return self.arrays[key]

    def basis(self, t):
        return tuple(self.catalog[i] for i in _info(t)['basis'])

    def transform(self, row, q, inverse=False):
        first, delta = (self.array('word', t) for t in ntt_tables(self.n, q, inverse))
        return f'transform({row},{q}ULL,{first},{delta},{pow(self.n, -1, q)}ULL,{int(inverse)});'

    def pointwise(self, args, returns, outputs):
        # Emit each scalar SSA definition once per (value, limb, coordinate).
        # Reindexing a producer cannot be expressed by blindly fusing loops:
        # pull the demanded coordinate back through drops and automorphisms.
        params = {arg: i for i, arg in enumerate(args)}
        require(len(outputs) == 1, 'expected one pointwise result')
        basis = self.basis(outputs[0])
        qs = self.array('word', basis)
        lines = [f'for (size_t l=l0;l<l1;++l) for (size_t j=j0;j<j1;++j) {{ word q={qs}[l];']
        cache = {}

        def scalar(v, limb, j):
            if v in params:
                return f'in{params[v]}[({limb})*N+({j})]', ()
            inst = v.owner.operation
            name = inst.name
            if name in _ARITH:
                return _ARITH[name], tuple((arg, limb, j) for arg in inst.operands)
            source, = inst.operands
            if name == 'builtin.unrealized_conversion_cast':
                require(len(inst.results) == 1 and _unbox(v.type) == _unbox(source.type),
                        'invalid pointwise tensor cast')
                return '{0}', ((source, limb, j),)
            if name == 'rns.drop_limbs':
                src, dst = self.basis(source.type), self.basis(v.type)
                perm = self.array('uint32_t', map(src.index, dst))
                return '{0}', ((source, f'{perm}[{limb}]', j),)
            require(name == 'rns.automorphism', f'unsupported fused CPU instruction {name}')
            g = int(inst.attributes['galois_elt']) % (2*self.n)
            if _info(v.type)['domain'] == 'ntt':
                j = f'reverse_bits((((2*reverse_bits({j})+1)*{g}ULL)%(2*N))/2)'
                return '{0}', ((source, limb, j),)
            e = f'((({j})*{pow(g, -1, 2*self.n)}ULL)%(2*N))'
            return e + '>=N ? subm(0,{0},q) : {0}', ((source, limb, f'({e}%N)'),)

        result = returns[0], 'l', 'j'
        pending = [(result, None, ())]
        while pending:
            key, expr, deps = pending.pop()
            if key in cache:
                continue
            if expr is None:
                expr, deps = scalar(*key)
                pending.append((key, expr, deps))
                pending.extend((d, None, ()) for d in reversed(deps) if d not in cache)
            elif expr == '{0}':  # alias of the same scalar at the remapped coordinates
                cache[key] = cache[deps[0]]
            else:
                ident = cache[key] = f'v{len(cache)}'
                lines.append(f'word {ident}=' + expr.format(*(cache[d] for d in deps)) + ';')
                if key[0] in params:
                    # Drops preserve the prime value; check the demanded *source*
                    # coordinate, including any composed automorphism permutation.
                    lines.append(f'if ({ident}>=q) return HEFRA_STATUS_VERIFICATION_FAILED;')
        return '\n'.join([*lines, f'out0[l*N+j]={cache[result]}; }}'])

    def crt(self, op, src, dst):
        indices = _crt_indices(op, self.context)
        rad = [src[i] for i in indices]
        rads = self.array('word', rad)
        ids = self.array('uint32_t', indices)
        inv = self.array('word', (pow(math.prod(rad[:k]), -1, q) for k, q in enumerate(rad)))
        qs = self.array('word', dst)
        lift = op.name in CRT_LIFTS
        count = len(indices)
        if lift:
            store = 'out0[l*N+j]=t;'
        else:
            divisor = math.prod(rad)
            inv_d = self.array('word', (pow(divisor, -1, q) for q in dst))
            keep = self.array('uint32_t', map(src.index, dst))
            store = f'''word v=in0[{keep}[l]*N+j];
              if (v>=q) return HEFRA_STATUS_VERIFICATION_FAILED;
              out0[l*N+j]=mulm(subm(v,t,q),{inv_d}[l],q);'''
        return f'''uint64_t *digit=wg->local_scratch;
          for (size_t j=j0;j<j1;++j) {{
            int negative=0;
            for (size_t k=0;k<{count};++k) {{
              word q={rads}[k], x=project(digit,{rads},k,q,0);
              word v=in0[{ids}[k]*N+j];
              if (v>=q) return HEFRA_STATUS_VERIFICATION_FAILED;
              digit[k]=mulm(subm(v,x,q),{inv}[k],q);
              // Most significant differing mixed-radix digit decides center.
              if (digit[k]!=q/2) negative=digit[k]>q/2;
            }}
            for (size_t l=0;l<{len(dst)};++l) {{ word q={qs}[l];
              word t=project(digit,{rads},{count},q,negative); {store}
            }}
          }}'''

    def body(self, op, route, inputs, outputs):
        name = op.name
        if name == 'flow.executable':
            block, = op.regions[0].blocks
            decl = [v.operation for v in block.operations]
            fn, = [d for d in decl if d.name == 'func.func']
            export, = [d for d in decl if d.name == 'flow.executable_export']
            require(len(decl) == 2 and export.attributes['entry'].value == fn.attributes['sym_name'].value,
                    'expected a single exported flow entry')
            block, = fn.regions[0].blocks
            ret = block.operations[-1].operation
            require(ret.name == 'func.return', 'missing executable return')
            self.signature(block.arguments, ret.operands, inputs, outputs)
            allowed = _ARITH.keys() | _REINDEX | {'func.return', 'builtin.unrealized_conversion_cast'}
            require(all(v.operation.name in allowed for v in block.operations), 'unsupported executable instruction')
            require(all(_info(t)['kind'] == 'rns.poly' for t in (*inputs, *outputs)), 'expected polynomial ports')
            return self.pointwise(block.arguments, ret.operands, outputs)
        self.signature(op.operands, op.results, inputs, outputs)
        if name in _REINDEX:
            return self.pointwise(op.operands, op.results, outputs)
        if name in _ARITH:
            # A direct SSA op can use the same operand twice. Its port bindings
            # are still independent positions; preserve that invocation ABI.
            basis = self.basis(outputs[0])
            qs = self.array('word', basis)
            expr = _ARITH[name].format(*(f'in{i}[k]' for i in range(len(inputs))))
            invalid = ' || '.join(f'in{i}[k]>=q' for i in range(len(inputs)))
            return f'''for (size_t l=l0;l<l1;++l) for (size_t j=j0;j<j1;++j) {{
              size_t k=l*N+j; word q={qs}[l];
              if ({invalid}) return HEFRA_STATUS_VERIFICATION_FAILED;
              out0[k]={expr}; }}'''
        dst = self.basis(outputs[0]); qs = self.array('word', dst)
        if name in ('rns.ntt', 'rns.intt'):
            cases = [f'case {i}: ' + self.transform('out0+l*N', q, name=='rns.intt') + ' break;'
                     for i, q in enumerate(dst)]
            return '\n'.join(['for (size_t l=l0;l<l1;++l) {',
                              f'if (!copy_canonical(out0+l*N,in0+l*N,N,{qs}[l])) return HEFRA_STATUS_VERIFICATION_FAILED;',
                              'switch (l) {', *cases, '} }'])
        if name == 'rns.embed_p':
            src = self.basis(inputs[0])
            product = math.prod(_embed_suffix(self.context, src, dst))
            factors = self.array('word', (product % q for q in src))
            return f'''for (size_t l=l0;l<l1;++l) for (size_t j=j0;j<j1;++j) {{
              size_t k=l*N+j;
              if (l>={len(src)}) {{ out0[k]=0; continue; }}
              word q={qs}[l], v=in0[k];
              if (v>=q) return HEFRA_STATUS_VERIFICATION_FAILED;
              out0[k]=mulm(v,{factors}[l],q); }}'''
        if name in CRT:
            return self.crt(op, self.basis(inputs[0]), dst)
        if name == 'rns.key_switch_inner':
            digits = len(inputs)-1
            active = _info(inputs[-1])['active_digits']
            require(digits == len(active), 'projected EVK arity mismatch')
            stored, original = _evk_coordinates(op, self.context, self.catalog)
            rows = self.array('uint32_t', map(original.index, active))
            limbs = self.array('uint32_t', map(stored.index, dst))
            return f'''const word *parts[]={{{','.join(f'in{i}' for i in range(digits))}}};
              for (size_t l=l0;l<l1;++l) for (size_t j=j0;j<j1;++j) {{
                size_t k=l*N+j; word q={qs}[l], b=0, a=0;
                for (size_t d=0;d<{digits};++d) {{
                  size_t row=(size_t){rows}[d]*{len(stored)}+{limbs}[l];
                  const word *key=in{digits}+2*row*N+j;
                  word v=parts[d][k];
                  if (v>=q || key[0]>=q || key[N]>=q) return HEFRA_STATUS_VERIFICATION_FAILED;
                  b=addm(b,mulm(v,key[0],q),q);
                  a=addm(a,mulm(v,key[N],q),q);
                }} out0[k]=b; out1[k]=a;
              }}'''
        if name == 'rns.encode_ckks':
            init = 'const int64_t *coeff=in0;'
            if route == 'raw':
                self.raw = True
                slots = inputs[0].shape[0]
                bits = _info(outputs[0])['scale_bits']
                require(0 < bits < 0x7ff0000000000000 and 0 < slots <= self.n//2, 'invalid CKKS scale/slots')
                init = f'''int64_t *coeff=(int64_t *)((cfixed *)scratch+N);
                    int rc=encode_raw(in0,{slots},UINT64_C({bits}),scratch,coeff);
                    if (rc) return rc;'''
            return '\n'.join([init, f'''for (size_t l=0;l<{len(dst)};++l) for(size_t j=0;j<N;++j) {{
                int64_t q={qs}[l], r=coeff[j]%q; out0[l*N+j]=(word)(r<0 ? r+q : r); }}''',
                              *(self.transform(f'out0+{i}*N', q) for i,q in enumerate(dst))])
        if name == 'rns.mod_reduce':
            require(math.prod(inputs[0].shape) == self.n*len(dst), 'invalid modular accumulator shape')
            return (f'for (size_t l=l0;l<l1;++l) for (size_t j=j0;j<j1;++j) '
                    f'out0[l*N+j]=in0[l*N+j]%{qs}[l];')
        if name in ('rns.pt_unpack', 'rns.ct_pack', 'rns.ct_unpack'):
            if name == 'rns.ct_pack':
                pairs = [(f'out0+{i}*N*{len(dst)}', f'in{i}') for i in range(len(inputs))]
            else:
                pairs = [(f'out{i}', f'in0+{i}*N*{len(dst)}') for i in range(len(outputs))]
            return '\n'.join(['for (size_t l=l0;l<l1;++l) { size_t k=l*N+j0;',
                              *(f'if (!copy_canonical({out}+k,{src}+k,j1-j0,{qs}[l])) '
                                'return HEFRA_STATUS_VERIFICATION_FAILED;' for out, src in pairs), '}'])
        raise ValueError(f'unsupported CPU kernel {name}')

    @staticmethod
    def signature(args, results, inputs, outputs):
        for vals, types in ((args, inputs), (results, outputs)):
            require([_unbox(v.type) for v in vals] == [_unbox(t) for t in types], 'CPU entry signature mismatch')

    def entry(self, op_route, inputs, outputs, workspace, geometry=None):
        from ..mlir import ir
        op, route = _unwrap(op_route)
        require(op.context.is_registered_operation(op.name), 'expected registered MLIR operation')
        op.verify()
        inputs, outputs = tuple(inputs), tuple(outputs)
        n_in, num = len(inputs), len(inputs)+len(outputs)+bool(workspace)
        require(0 < num <= 4096 and outputs, 'invalid CPU binding count')
        require(type(workspace) is int and workspace == workspace_size(op_route, self.context),
                'incorrect workspace span for CPU kernel')
        lengths, aligns, formats, ptrs = [], [], [], []
        for i, t in enumerate((*inputs, *outputs)):
            info = _info(t)
            ro = i < n_in
            var = f'in{i}' if ro else f'out{i-n_in}'
            if info:
                require(info['kind'] in ('rns.poly', 'rns.ct', 'rns.pt', 'rns.evk'), 'expected an RNS port')
                basis = self.basis(t)
                parts = info.get('ncomp', 1)
                if info['kind'] == 'rns.evk':
                    # The checked binding length is the whole stored file.
                    basis, original = _evk_coordinates(op, self.context, self.catalog)
                    parts = 2 * len(original)
                count, width, form, ctype = self.n*len(basis)*parts, self.width, (_U32 if self.width==4 else _U64), 'word'
            elif ro and op.name == 'rns.encode_ckks':
                require(isinstance(t, ir.RankedTensorType) and t.has_static_shape and t.rank==1 and
                        isinstance(t.element_type, ir.F64Type) and 0<t.shape[0]<=self.n//2, 'invalid raw slot type')
                count, width = (t.shape[0] if route=='raw' else self.n), 8
                form, ctype = (_F64, 'uint64_t') if route=='raw' else (_I64, 'int64_t')
            else:
                require(ro and op.name=='rns.mod_reduce' and isinstance(t, ir.RankedTensorType) and t.has_static_shape
                        and isinstance(t.element_type, ir.IntegerType) and t.element_type.width in (32,64),
                        'unsupported CPU tensor binding')
                count, width = math.prod(t.shape), t.element_type.width//8
                form, ctype = _RAW, f'uint{8*width}_t'
            ptrs.append(f'{"const " if ro else ""}{ctype} *{var}=s->binding_ptrs[{i}];')
            lengths.append(count*width); aligns.append(width); formats.append(form)
        if workspace:
            ptrs.append(f'void *scratch=s->binding_ptrs[{num-1}];')
            lengths.append(workspace); aligns.append(16); formats.append(_RAW)
        require(all(0 < size < 2**63 for size in lengths), 'invalid binding extent')
        limbs = len(self.basis(outputs[0]))
        # Also validate direct image builders, which need not come via HAL.
        tile = self.n if geometry is None else geometry.tile_n
        single = geometry is None or geometry.grid == (1, 1, 1)
        expected = geometry_for_tile(op.name, self.n, limbs, tile, scratch_count(op, self.context), single)
        require(geometry is None or geometry == expected, 'CPU entry/geometry mismatch')
        geometry = expected
        grid = ','.join(map(str, geometry.grid))
        scratch = geometry.local_scratch_bytes
        align_scratch = geometry.local_scratch_align
        bounds = []
        if op.name not in CRT and op.name != 'rns.encode_ckks':
            # A serial test entry owns every limb; a parallel entry owns one.
            bounds.append(f'const size_t l0=wg->workgroup_id[1], l1=l0+{limbs // geometry.grid[1]};')
        if op.name not in ('rns.ntt', 'rns.intt', 'rns.encode_ckks'):
            tile = geometry.tile_n
            bounds.append(f'const size_t j0=(size_t)wg->workgroup_id[0]*{tile}, j1=j0+{tile}<N ? j0+{tile} : N;')
        code = self.body(op, route, inputs, outputs)
        name = f'k{len(self.entries)}'
        lens, align = self.array('uint64_t', lengths), self.array('uint32_t', aligns)
        access, fmt = self.array('uint8_t', [0]*n_in+[1]*(num-n_in)), self.array('uint8_t', formats)
        self.entries.append(f'''static int32_t {name}(const HefraCpuDispatchState *s,const HefraCpuWorkgroupState *wg) {{
          if (!check(s,wg,{num},{n_in},{lens},{align},{grid},{scratch},{align_scratch}))
            return HEFRA_STATUS_INVALID_ARGUMENT;
          {' '.join(ptrs)}
          {' '.join(bounds)}
          {code}
          return 0;
        }}''')
        self.meta.append(f'{{.entry_name="{name}",.fn={name},.binding_count={num},.binding_access={access},'
                         f'.binding_format={fmt},.binding_min_align={align},.expected_block_dim={{1,1,1}},'
                         f'.local_scratch_bytes={scratch},.local_scratch_align={align_scratch}}}')

    def source(self, target_hash):
        bits = self.width*8
        decl = [f'static const {ty} {name}[] = {{{",".join(str(i)+"ULL" for i in vals)}}};'
                for (ty, vals), name in self.arrays.items()]
        # Normalize the imported raw encoder's unsigned sign bit to its int
        # predicate type. Keep sign-compare diagnostics enabled for the image.
        encoder = encoder_source(self.n).replace('neg != (bits>>63)', 'neg != (int)(bits>>63)') if self.raw else ''
        return '\n'.join(['#include <hefra/DispatchABI.h>', '#include <hefra/ExtFunc.h>', '#include <string.h>',
                          f'typedef uint{bits}_t word; typedef {"uint64_t" if bits==32 else "__uint128_t"} dword;',
                          f'#define FULL_U32 {int(bits == 32 and max(self.catalog.values()) >= 1 << 31)}',
                          f'#define N ((size_t){self.n})', f'#define LOGN {self.n.bit_length()-1}',
                          _CORE, encoder, *decl, *self.entries,
                          'static const HefraCpuKernelMeta kernels[] = {' + ',\n'.join(self.meta) + '};',
                          f'''static const HefraCpuExportTable table={{.abi_version=HEFRA_DISPATCH_ABI_VERSION,
                            .struct_size=sizeof(table),.target_triple_hash=UINT64_C({target_hash}),
                            .kernel_count={len(self.entries)},.kernels=kernels}};
                          __attribute__((visibility("default"))) const HefraCpuExportTable *
                          hefra_cpu_executable_query_v1(void) {{ return &table; }}'''])


def compile_elf(kernels, context, word_bytes, target_hash) -> bytes:
    """Compile (native op, input types, output types, workspace bytes, launch geometry) entries."""
    from .._native.loader import is_packaged_install
    require(type(target_hash) is int and 0 <= target_hash < 2**64, 'invalid target triple hash')
    image = _Image(context, word_bytes)
    for item in kernels:
        require(len(image.entries) < 16384, 'too many HDS1 CPU kernels')
        image.entry(*item)
    require(image.entries, 'empty CPU kernel image')
    parent = 1 if is_packaged_install() else 2
    include = Path(__file__).resolve().parents[parent] / 'include'
    march = {'aarch64':'armv8-a', 'x86_64':'x86-64'}[platform.machine()]
    with tempfile.TemporaryDirectory(prefix='hefra-aot-') as tmp:
        out = Path(tmp) / 'kernels.so'
        subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                        '-shared', '-fPIC', '-O2', f'-march={march}',
                        '-fvisibility=hidden', '-fno-strict-aliasing', '-Wl,-z,defs', '-I', str(include), '-x', 'c',
                        '-', '-lm', '-o', str(out)], input=image.source(target_hash), text=True, check=True)
        elf = out.read_bytes()
    require(elf.startswith(b'\x7fELF'), 'CPU compiler did not produce ELF')
    return elf
