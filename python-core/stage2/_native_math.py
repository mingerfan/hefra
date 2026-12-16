"""Exact AOT constants and CKKS arithmetic (no dependence on the reference IR).

The inverse embedding uses the pow5 slot order, zero extension, and a single
nearest-even rounding of the exact binary64 inputs/scale. Both encoders first
certify normalized, block-fixed FFT results; neither uses libm twiddles.
"""
from functools import lru_cache
from math import isfinite, isqrt
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def degree(context):
    n = context.N if hasattr(context, 'N') else int(context['ring']['N'])
    require(type(n) is int and 2 <= n <= 2**31 and n & (n-1) == 0, 'invalid CKKS ring degree')
    return n


@lru_cache(maxsize=2048)
def root(n, q):
    """Least quadratic non-residue convention; reject composites before root search."""
    require(type(q) is int and 2 < q < 2**60 and q % (2*n) == 1, 'invalid NTT modulus')
    odd = q-1
    while not odd & 1:
        odd >>= 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % q == 0:
            continue
        x, d = pow(a, odd, q), odd
        if x == 1:
            continue
        while x != q-1 and d < (q-1)//2:
            x, d = x*x % q, 2*d
        require(x == q-1, 'composite NTT modulus')
    g = 2
    while pow(g, (q-1)//2, q) != q-1:
        g += 1
    return pow(g, (q-1)//(2*n), q)


def modulus_limit(word_bytes):
    require(type(word_bytes) is int and word_bytes in (4, 8), 'expected u32 or u64 residues')
    return 1 << (32 if word_bytes == 4 else 60)


def validate_basis(n, basis, word_bytes):
    limit = modulus_limit(word_bytes)
    require(basis and len(set(basis)) == len(basis), 'expected distinct ordered primes')
    for q in basis:
        require(type(q) is int and 2 < q < limit, 'modulus outside physical profile')
        root(n, q)


@lru_cache(maxsize=2048)
def ntt_tables(n, q, inverse):
    """Compressed bit-reversed twiddles shared by embedded and offline NTT."""
    psi = root(n, q)
    if inverse:
        psi = pow(psi, -1, q)
    powers = [n >> (k+1) for k in range(n.bit_length()-1)]
    return tuple(pow(psi, k, q) for k in powers), tuple(pow(psi, 3*k-n, q) for k in powers)


def _ntt(row, q):
    n = len(row)
    first, delta = ntt_tables(n, q, False)
    for h, w in enumerate(first):
        groups = 1 << h
        step = n//(2*groups)
        for i in range(groups):
            for j in range(i*2*step, (i*2+1)*step):
                a, b = row[j], row[j+step]*w
                row[j], row[j+step] = (a+b) % q, (a-b) % q
            j = i+1
            w = w * delta[(j & -j).bit_length()-1] % q
    return row


@lru_cache(maxsize=8)
def cos_table(n, p):
    """Qp approximations of cos(pi*k/N), k=0..N/2, absolute error <= 1 ulp.

    Compute directed integer half-angle intervals with guard bits. Taking a
    square root on the negative-cosine branch reverses the input endpoints.
    Check the final certificate rather than relying on error propagation.
    """
    guard = 2*n.bit_length()+8
    while True:
        unit = 1 << (p+guard)
        bounds = [(unit, unit), (0, 0)]
        m = 2
        while m < n:
            newer = [None]*(m+1)
            newer[::2] = bounds
            for k in range(1, m, 2):
                lo, hi = bounds[k] if k <= m//2 else (-bounds[m-k][1], -bounds[m-k][0])
                newer[k] = (isqrt((unit+lo)*unit//2), isqrt((unit+hi)*unit//2)+1)
            bounds, m = newer, 2*m
        nearest = tuple((lo+hi+(1 << guard)) >> (guard+1) for lo, hi in bounds)
        if all(max((v << guard)-lo, hi-(v << guard)) <= 1 << guard
               for v, (lo, hi) in zip(nearest, bounds)):
            return nearest
        guard *= 2


def _rn(x, shift):
    if shift <= 0:
        return x << -shift
    q, r = divmod(x, 1 << shift)
    return q + (r > 1 << (shift-1) or r == 1 << (shift-1) and q & 1)


def _encode_reals(slots, scale, n):
    # Exactly represent input reals by integers with one binary exponent.
    pairs = [x.as_integer_ratio() for x in slots]
    den = max(b.bit_length()-1 for _, b in pairs)
    weights = [a << (den-b.bit_length()+1) for a, b in pairs]
    mant, d = scale.as_integer_ratio()
    scale_shift = den + d.bit_length()-1
    logn = n.bit_length()-1
    dc = _rn(sum(weights)*mant, scale_shift+logn-1)
    if len(weights) == n//2 and min(weights) == max(weights):
        return [dc] + [0]*(n-1)
    top = max(abs(w).bit_length() for w in weights)
    rev = [0]*n
    for k in range(1, n):
        rev[k] = (rev[k//2] >> 1) | ((k & 1)*(n//2))
    # Powers of the same primitive root fill conjugate pairs. The normalized
    # butterflies followed by exp(-i*pi*j/N) give the real coefficients.
    for p in (112, 224, 448, 896, 1792, 3584, 4096):
        cs = cos_table(n, p)
        roots = [(cs[k] if k <= n//2 else -cs[n-k], -cs[abs(n//2-k)]) for k in range(n)]
        work = [(0, 0)]*n
        e = 1
        for w in weights:
            k = rev[e//2]
            work[k] = work[n-1-k] = (_rn(w, top-p), 0)
            e = (5*e) % (2*n)
        half = 1
        while half < n:
            for base in range(0, n, 2*half):
                for j in range(half):
                    i = base+j
                    u, v = work[i]
                    x, y = work[i+half]
                    a, b = roots[j*(n//half)]
                    t, s = (x*a-y*b) >> p, (x*b+y*a) >> p
                    work[i] = ((u+t)//2, (v+s)//2)
                    work[i+half] = ((u-t)//2, (v-s)//2)
            half *= 2
        coeff = [dc]
        radius = 2 + 260*logn + 515  # see block-fixed error proof below
        for j in range(1, n):
            if j == n//2:  # all slots are real
                coeff.append(0)
                continue
            x, y = work[j]
            a, b = roots[j]
            v = (x*a-y*b) >> p
            shift = scale_shift + p - top
            lo, hi = (_rn((v+err)*mant, shift) for err in (-radius, radius))
            if lo != hi:
                break
            coeff.append(lo)
        else:
            return coeff
    raise ValueError('CKKS rounding is uncertified at 4096 bits')


def encode_constant(data, scale, basis, context, word_bytes, route):
    """Materialize compact LE i64 coefficients or limb-major bit-reversed NTT PT.

    ``basis`` contains prime *values*, not their catalog IDs. Unlike the coeff
    transfer route, offline PT conversion does not require integers to fit i64.
    """
    n = degree(context)
    data = memoryview(data).cast('B')
    require(0 < len(data) <= 4*n and len(data) % 8 == 0, 'invalid compact f64 slot length')
    values = [x for x, in struct.iter_unpack('<d', data)]
    require(isfinite(scale) and scale > 0 and all(map(isfinite, values)), 'invalid CKKS scale/slot')
    require(route in ('coeff', 'pt'), 'expected coeff or pt materialization')
    basis = tuple(basis)
    validate_basis(n, basis, word_bytes)
    coeff = _encode_reals(values, float(scale), n)
    if route == 'coeff':
        require(all(-2**63 <= x < 2**63 for x in coeff), 'encoded coefficient exceeds signed i64')
        return struct.pack(f'<{n}q', *coeff)
    fmt = f'<{n}' + ('I' if word_bytes == 4 else 'Q')
    return b''.join(struct.pack(fmt, *_ntt([x % q for x in coeff], q)) for q in basis)


def encoder_source(n):
    # Magnitudes in [0,2^112], with every coordinate certified to one ulp.
    # Reconstruct quadrants exactly, not via an accumulating libm recurrence.
    table = ',\n'.join(f'(((i128)UINT64_C({v >> 64}) << 64) | UINT64_C({v % 2**64}))'
                        for v in cos_table(n, 112))
    return _CERT.replace('/* COS_TABLE */', table)


# C11 specialization of the block-fixed FFT and directed half-angle fallback
# in hefra_rt/rns_kernels.h. Only real, compact f64 slots are MLIR M0 ports.
# N is the AOT ring degree. No malloc or external runtime function is used.
_CERT = r'''
typedef __int128 i128;
typedef unsigned __int128 u128;
typedef struct { i128 x, y; } cfixed;
static const i128 cos112[] = { /* COS_TABLE */ };
static cfixed omega(size_t k) {
  return (cfixed){k <= N/2 ? cos112[k] : -cos112[N-k],
                  -cos112[k <= N/2 ? N/2-k : k-N/2]};
}
static uint64_t mant(uint64_t bits) {
  return (bits & ((UINT64_C(1)<<52)-1)) | (((bits >> 52) & 2047) ? UINT64_C(1)<<52 : 0);
}
static int unit_exp(uint64_t bits) {
  int e = (bits >> 52) & 2047;
  return (e ? e : 1) - 1075;
}
static i128 fixed_mul(i128 a, i128 b) {
  u128 x = a < 0 ? -a : a, y = b < 0 ? -b : b;
  const uint64_t mask = (UINT64_C(1)<<56)-1;
  uint64_t xl = (uint64_t)x & mask, yl = (uint64_t)y & mask, xh = x>>56, yh = y>>56;
  u128 mid = (u128)xh*yl + (u128)yh*xl + (((u128)xl*yl)>>56);
  i128 p = (u128)xh*yh + (mid>>56);
  return (a < 0) != (b < 0) ? -p : p;
}

// Exact signed sums in base 2^32. A binary64 in units of 2^-1074 has
// at most 2098 bits; summing <= 2^30 real slots needs at most 67 limbs.
enum { WEIGHT=67, TRIG=129, SUM=WEIGHT+TRIG };
typedef uint32_t limb;
static void accum(limb *dst, int nd, const limb *a, int na, int neg) {
  uint64_t carry=0;
  for (int i=0; i<nd && (i<na || carry); ++i) {
    uint64_t x=(i<na ? a[i] : 0)+carry, d=dst[i];
    dst[i] = neg ? d-x : d+x;
    carry = neg ? d<x : (d+x)>>32;
  }
}
static int absolute(limb *a, int n) {
  if (!(a[n-1]>>31)) return 0;
  uint64_t carry=1;
  for (int i=0; i<n; ++i) { carry += (limb)~a[i]; a[i]=carry; carry >>= 32; }
  return 1;
}
static int used(const limb *a, int n) { while (n && !a[n-1]) --n; return n; }
static void product(limb *p, const limb *a, int na, const limb *b, int nb) {
  memset(p, 0, (na+nb)*sizeof(limb));
  for (int i=0; i<na; ++i) if (a[i]) {
    uint64_t carry=0;
    for (int j=0; j<nb; ++j) {
      carry += (uint64_t)a[i]*b[j]+p[i+j]; p[i+j]=carry; carry >>= 32;
    }
    p[i+nb]=carry;
  }
}
static unsigned getbit(const limb *a, int n, int pos) {
  return pos >= 0 && pos/32 < n ? (a[pos/32]>>(pos%32)) & 1 : 0;
}
// Consume a two's complement integer. Round exactly a*mant*2^-shift,
// with zero returned only for a representable rounded i64.
static int round_scaled(limb *a, int n, uint64_t m, int shift, int64_t *out) {
  int neg=absolute(a,n);
  limb p[SUM+2], b[2]={(limb)m,(limb)(m>>32)};
  n=used(a,n);
  product(p,a,n,b,2);
  n=used(p,n+2);
  if (!n) { *out=0; return 0; }
  int top=32*n-1;
  while (!getbit(p,n,top)) --top;
  if (top-shift >= 64) return neg ? -1 : 1;
  uint64_t v=0;
  for (int k=top; k>=shift; --k) v=(v<<1)|getbit(p,n,k);
  unsigned up=0;
  if (getbit(p,n,shift-1)) {
    up=v&1;
    for (int i=0; !up && i<n && 32*i < shift-1; ++i) {
      int bits=shift-1-32*i;
      up = bits >= 32 ? p[i]!=0 : (p[i] & ((UINT32_C(1)<<bits)-1))!=0;
    }
  }
  uint64_t limit=(uint64_t)INT64_MAX+neg;
  if (v>limit || (v==limit && up)) return neg ? -1 : 1;
  v+=up;
  *out = v == (UINT64_C(1)<<63) ? INT64_MIN : neg ? -(int64_t)v : (int64_t)v;
  return 0;
}
static void add_slot(limb *w, uint64_t bits, int neg) {
  uint64_t x=mant(bits);
  if (!x) return;
  int shift=unit_exp(bits)+1074, r=shift%32, i=shift/32;
  uint64_t low=x<<r;
  limb t[3]={(limb)low,(limb)(low>>32),r ? (limb)(x>>(64-r)) : 0};
  accum(w+i,WEIGHT-i,t,3,neg != (bits>>63));
}
static void shift_in(limb *dst, const limb *src, int n, int k, limb low) {
  for (int i=0; i<n; ++i) { limb x=src[i]; dst[i]=(x<<k)|low; low=x>>(32-k); }
}
// Restoring integer square root of U*(U +/- x)/2, U=2^prec.
static void half_angle(limb *x, int n, int minus, int ceil_root) {
  limb rad[TRIG]={0}, rem[TRIG]={0}, trial[TRIG];
  int prec=32*(n-1);
  rad[n-1]=1;
  accum(rad,n,x,n,minus);
  memset(x,0,n*sizeof(limb));
  for (int d=prec; d>=0; --d) {
    int pos=2*d-(prec-1), live=(prec-d+3)/32+1;
    limb pair=(getbit(rad,n,pos+1)<<1)|getbit(rad,n,pos);
    shift_in(rem,rem,live,2,pair);
    shift_in(trial,x,live,2,1);
    int i=live-1;
    while (i>=0 && rem[i]==trial[i]) --i;
    int take=i<0 || rem[i]>trial[i];
    if (take) accum(rem,live,trial,live,1);
    shift_in(x,x,live,1,take);
  }
  if (ceil_root && used(rem,n)) accum(x,n,(limb[]){1},1,0);
}
static uint32_t fold(uint32_t t, uint32_t m, int *neg) {
  t &= 2*m-1;
  if (t>m) t=2*m-t;
  *neg=t>m/2;
  return *neg ? m-t : t;
}
static void add_cos(limb *low, limb *high, limb *w, uint32_t m, uint32_t k, int n) {
  int neg=absolute(w,WEIGHT), nw=used(w,WEIGHT);
  if (!nw) return;  // exact cancellation before enclosing the irrational
  limb a[TRIG]={0}, b[TRIG]={0}, p[SUM], *lo=a, *hi=b;
  for (uint32_t d=2; d<m; d*=2) {
    int minus; fold(k,d,&minus);
    half_angle(lo,n,minus,minus);
    half_angle(hi,n,minus,!minus);
    if (minus) { limb *tmp=hi; hi=lo; lo=tmp; }
  }
  product(p,w,nw,neg ? hi : lo,n); accum(low,WEIGHT+n,p,nw+n,neg);
  product(p,w,nw,neg ? lo : hi,n); accum(high,WEIGHT+n,p,nw+n,neg);
}
static int slow_coeff(uint32_t j, const uint64_t *raw, size_t slots, uint64_t scale, int64_t *out) {
  int shift=1074-unit_exp(scale)+LOGN-1;
  if (!j || j==N/2) {
    limb w[WEIGHT]={0};
    if (!j) for (size_t i=0; i<slots; ++i) add_slot(w,raw[i],0);
    return round_scaled(w,WEIGHT,mant(scale),shift,out) ? HEFRA_STATUS_INVALID_ARGUMENT : 0;
  }
  uint32_t m=N;
  while (!(j&1)) { m/=2; j/=2; }
  // For the reduced odd phase, 5^(m/8) cycles the four quarter turns.
  // Collect identical/reflected cosines in exact dyadic bins per group.
  uint32_t stride=m>=8 ? m/8 : 1, mask=2*m-1, step=5;
  for (uint32_t s=1; s<stride; s*=2) step=(step*step)&mask;
  for (int prec=128; prec<=4096; prec*=2) {
    int len=prec/32+1, ns=WEIGHT+len;
    limb lo[SUM]={0}, hi[SUM]={0};
    uint32_t phase=j;
    for (uint32_t b=0; b<stride && b<slots; ++b,phase=(phase*5)&mask) {
      limb w[2][WEIGHT]={{0}};
      int neg;
      uint32_t k=fold(phase,m,&neg), t=phase;
      for (size_t i=b; i<slots; i+=stride,t=(t*step)&mask) {
        uint32_t r=fold(t,m,&neg); add_slot(w[r!=k],raw[i],neg);
      }
      add_cos(lo,hi,w[0],m,k,len);
      if (k!=m/2-k) add_cos(lo,hi,w[1],m,m/2-k,len);
    }
    int64_t a,b;
    int l=round_scaled(lo,ns,mant(scale),shift+prec,&a);
    int h=round_scaled(hi,ns,mant(scale),shift+prec,&b);
    if (l==h) {
      if (l) return HEFRA_STATUS_INVALID_ARGUMENT;
      if (a==b) { *out=a; return 0; }
    }
  }
  return HEFRA_STATUS_UNSUPPORTED;
}
static int round112(i128 v, uint64_t scale, int top, int64_t *out) {
  limb a[4]; u128 x=(u128)v;
  for (int i=0; i<4; ++i) { a[i]=(limb)x; x>>=32; }
  return round_scaled(a,4,mant(scale),112-top-unit_exp(scale),out);
}
static int encode_raw(const uint64_t *raw, size_t slots, uint64_t scale, cfixed *work, int64_t *coeff) {
  int max_exp=0;
  for (size_t i=0; i<slots; ++i) {
    int exp=(raw[i]>>52)&2047;
    if (exp==2047) return HEFRA_STATUS_INVALID_ARGUMENT;
    if (exp>max_exp) max_exp=exp;
  }
  int top=max_exp-1022;
  memset(work,0,N*sizeof(*work));
  for (size_t i=0,e=1; i<slots; ++i,e=(5*e)%(2*N)) {
    uint64_t bits=raw[i]; i128 m=mant(bits);
    int s=unit_exp(bits)-top+112;
    i128 x = s>=0 ? m<<s : s <= -53 ? 0 : m>>-s;
    size_t k=reverse_bits(e/2);
    work[k].x=work[N-1-k].x=bits>>63 ? -x : x;
  }
  // With S=2^112 the normalized exact butterfly has norm <= sqrt(2)*S.
  // Root error < 2 units in norm, fixed products truncate by < 1 each.
  // Even the runtime's looser 256-unit root bound increases norm error by
  // < 260 per normalized stage and < 515 on final untwist. Thus the two
  // endpoints below enclose the exact result before applying binary64 scale.
  for (size_t h=1; h<N; h*=2) for (size_t j=0; j<h; ++j) {
    cfixed w=omega(j*(N/h));
    for (size_t i=j; i<N; i+=2*h) {
      cfixed u=work[i], v=work[i+h];
      i128 x=fixed_mul(v.x,w.x)-fixed_mul(v.y,w.y), y=fixed_mul(v.x,w.y)+fixed_mul(v.y,w.x);
      work[i]=(cfixed){(u.x+x)/2,(u.y+y)/2}; work[i+h]=(cfixed){(u.x-x)/2,(u.y-y)/2};
    }
  }
  for (size_t j=0; j<N; ++j) {
    cfixed w=omega(j), v=work[j]; i128 x=fixed_mul(v.x,w.x)-fixed_mul(v.y,w.y);
    const int radius=2+260*LOGN+515;
    int64_t a,b; int l=round112(x-radius,scale,top,&a), h=round112(x+radius,scale,top,&b);
    if (l==h && l) return HEFRA_STATUS_INVALID_ARGUMENT;
    if (l==h && a==b) coeff[j]=a;
    else { int rc=slow_coeff(j,raw,slots,scale,&coeff[j]); if (rc) return rc; }
  }
  return 0;
}
'''
