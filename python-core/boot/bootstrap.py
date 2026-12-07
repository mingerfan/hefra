"""B4-toy: one public CKKS circuit, shared by the compiler and evaluators.

The only non-v0 primitive is the componentwise, centered coefficient lift.
No decoding, decryption, scale reset, or randomized operation in this circuit.
"""
from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, isqrt, log2, pi

import numpy as np

from ..stage1.ir import Builder, FheCT, FhePT, Tensor


@dataclass(frozen=True)
class BootstrapProfile:
    """Active slot count; v0 zero-fill by default, or explicit subring repeats."""
    slots: int
    input_scale: float
    packing: str = 'compact'

    @property
    def period(self):
        return 1 << (self.slots-1).bit_length()

    def angles(self, n):
        # Worst case for *any* ternary secret, not an empirical Gaussian bound.
        return ceil(log2(2*pi*(n/2 + 1.25)))

    def depth(self, n):
        return 13 + self.angles(n)

    def check(self, n, levels):
        if type(n) is not int or n < 2 or n > 4096 or n & (n-1):
            raise ValueError('B4-toy supports power-of-two N in [2, 4096]')
        if type(self.slots) is not int or not 1 <= self.slots <= n//2:
            raise ValueError('bootstrap requires 1 <= slots <= N/2')
        if self.packing not in ('compact', 'periodic') or (self.packing == 'periodic' and self.period != self.slots):
            raise ValueError('expected compact zero-fill or power-of-two periodic packing')
        if not levels or len(levels[0]) != 1 or any(b[:-1] != a for a, b in zip(levels, levels[1:])):
            raise ValueError('bootstrap profile requires a nested single-prime catalog')
        if type(self.input_scale) not in (int, float) or not 0 < self.input_scale <= levels[0][0]/16:
            raise ValueError('bootstrap needs headroom at B_0 (scale <= q0/16)')
        if len(levels)-1 <= self.depth(n):
            raise ValueError('bootstrap profile leaves no working levels')


class _Circuit:
    def __init__(self, n, levels, profile, input_type):
        self.n, self.levels, self.profile = n, levels, profile
        self.b = Builder('bootstrap', (input_type,))
        self.literals = {}

    def emit(self, name, x, *others, t=None, **attrs):
        return self.b.emit('fhe.'+name, (x, *others), (t or x.type,), attrs)[0]

    def drop(self, x, level):
        return x if x.type.level == level else self.emit('mod_drop', x, target_level=level,
                                                          t=replace(x.type, level=level))

    def rotate(self, x, k):
        return self.emit('rotate', x, step=k) if k else x

    def plain(self, x, values, scale):
        v = np.resize(values, self.n//2)
        real = not np.any(v.imag)
        data = np.asarray(v.real if real else v, dtype='<f8' if real else '<c16').tobytes()
        key = (real, data)
        if key not in self.literals:
            t = Tensor((self.n//2,), 'f64' if real else 'complex<f64>')
            self.literals[key] = self.b.emit('fhe.const_raw', (), (t,),
                {'raw_id': f'boot_{len(self.literals)}', 'data': data})[0]
        t = FhePT(x.type.ctx, x.type.level, scale)
        return self.emit('encode', self.literals[key], t=t, level=t.level, scale=scale)

    def rescale(self, x):
        l = x.type.level
        return self.emit('rescale_next', x, t=replace(x.type, scale=x.type.scale/self.levels[l][-1], level=l-1))

    def weight(self, x, vec):
        # Solve explicit PT scale. In particular never re-tag the raised input
        # with q0 as its scale (not a legal v0 reinterpret_scale).
        q = self.levels[x.type.level][-1]
        pt = self.plain(x, vec, float(q)*self.levels[-1][-1]/x.type.scale)
        return self.rescale(self.emit('mul_plain', x, pt, t=replace(x.type, scale=x.type.scale*pt.type.scale)))

    def offset(self, x, c):
        return self.emit('add_plain', x, self.plain(x, c, x.type.scale))

    def product(self, x, y=None):
        inputs = () if y is None else (self.drop(y, x.type.level),)
        t = replace(x.type, ncomp=3, scale=x.type.scale*(x if y is None else y).type.scale)
        v = self.emit('square' if y is None else 'mul', x, *inputs, t=t)
        return self.rescale(self.emit('relin', v, t=replace(t, ncomp=2)))


def _transform(c, x, matrix, mask=None):
    """Cyclic diagonals, BSGS; R_k(z)[i] = z[i+k]."""
    s = len(matrix)
    width = isqrt(s-1)+1
    baby = [c.rotate(x, k) for k in range(width)]
    rows = np.arange(s)
    total = None
    for g in range(0, s, width):
        block = None
        for j in range(min(width, s-g)):
            d = matrix[rows, (rows+g+j) % s]
            if mask is not None:
                d = np.resize(d, c.n//2) * mask
            term = c.weight(baby[j], np.roll(d, g))
            block = term if block is None else c.emit('add', block, term)
        block = c.rotate(block, g)
        total = block if total is None else c.emit('add', total, block)
    return total


def _embedding(s):
    exponents = np.array([pow(5, i, 4*s) for i in range(s)])
    return np.exp(1j*pi/(2*s)*(np.outer(exponents, np.arange(s)) % (4*s)))


def coeff_to_slot(c, x):
    """Two real ciphertexts of coefficients divided by q0, including carries."""
    s = c.profile.period
    repeat = c.n//(2*s)
    for j in range(repeat.bit_length()-1):
        x = c.emit('add', x, c.rotate(x, s << j))  # unnormalized subring trace
    inv = _embedding(s).conj().T * (x.type.scale / (c.levels[0][0]*2*s*repeat))

    def real_part(mat):
        z = _transform(c, x, mat)
        return c.emit('add', z, c.emit('conjugate', z))

    return real_part(inv), real_part(-1j*inv)


# Degree-16 Chebyshev truncation of cos(z) on [-b,b], b=2.25, converted
# to powers of z^2. Coefficients of T_{2j}(z/b): (2-delta_j0)*(-1)^j*J_{2j}(b).
_COS = (0.9999999999999976, -0.4999999999999218, 0.041666666666254154,
        -0.0013888888880512584, 2.4801586449221652e-05, -2.75572704689234e-07,
        2.0875116884990757e-09, -1.1438514357244055e-11, 4.43588833042081e-14)


def eval_mod(c, t):
    """Near integers sin(2πt)/(2π) preserves the signed fractional part."""
    r = c.profile.angles(c.n)
    angle = 2*pi/2**r
    # An *integer* period offset conditions the recurrence: typical small
    # carries start near cos(pi/3), rather than the ill-conditioned T'_k(1).
    shift = round(2**r/6) - .25
    u = c.product(c.offset(c.weight(t, angle), angle*shift))
    y = c.offset(c.weight(u, _COS[-1]), _COS[-2])
    for a in reversed(_COS[:-2]):
        y = c.offset(c.product(y, u), a)
    for _ in range(r):
        v = c.product(y)
        y = c.offset(c.emit('add', v, v), -1.)
    return c.weight(y, 1/(2*pi))


def slot_to_coeff(c, real, imag):
    s = c.profile.period
    gain = c.levels[0][0]/c.profile.input_scale
    mask = None
    if c.profile.packing == 'compact' and c.profile.slots < c.n//2:
        # Trace averaged a single live block with zero blocks. Undo that
        # normalization and restore zero-fill, fusing the mask into the diagonals.
        gain *= c.n//(2*s)
        mask = np.arange(c.n//2) < c.profile.slots
    mat = _embedding(s) * gain
    return c.emit('add', _transform(c, real, mat, mask), _transform(c, imag, 1j*mat, mask))


def build_program(n, levels, profile, *, keyset='ks', target_level=None):
    """Construct the closed, fully typed decomposition; no user callbacks."""
    if type(profile) is not BootstrapProfile:
        raise ValueError('expected a verified bootstrap profile')
    profile.check(n, levels)
    t = FheCT(level=0, scale=float(profile.input_scale), keyset=keyset)
    c = _Circuit(n, levels, profile, t)
    x = c.emit('mod_raise', c.b.args[0], t=replace(t, level=len(levels)-1))
    a, b = coeff_to_slot(c, x)
    out = slot_to_coeff(c, eval_mod(c, a), eval_mod(c, b))
    assert out.type.level == len(levels)-1-profile.depth(n)
    if target_level is not None:
        if type(target_level) is not int or not 1 <= target_level <= out.type.level:
            raise ValueError('infeasible bootstrap target_level')
        out = c.drop(out, target_level)
    return c.b.finish((out,))


def rns_mod_raise(ct_at_B0, B_boot, ctx):
    """Lift both coeff-domain components independently, via the backend's exact CRT."""
    basis = tuple(B_boot)
    if (basis != ctx.basis_at_level[-1] or not set(ctx.basis_at_level[0]) < set(basis)
            or len(ct_at_B0) != 2):
        raise ValueError('expected two B_0 coefficient polynomials and the top working basis')
    return tuple(ctx.raise_poly(p, basis) for p in ct_at_B0)


@dataclass(frozen=True)
class BootstrapKeys:
    profile: BootstrapProfile
    evaluator: object  # public arithmetic + pre-provisioned EVK rows, never a client


def bootstrap(ct, evks):
    """Execute the exact Pass 1.1 circuit using only public evaluation material."""
    ctx = evks.evaluator
    p = build_program(ctx.N, ctx.basis_at_level, evks.profile)
    if ct.basis != ctx.basis_at_level[0] or len(ct.components) != 2 or ct.scale != p.args[0].type.scale:
        raise ValueError('bootstrap needs two B_0 components at the profile input scale')
    env = {p.args[0]: ct}
    # Release intermediates after last use (especially the long, raised basis).
    uses = Counter(x for op in p.ops for x in op.operands)
    for op in p.ops:
        name, attrs = op.name[4:], op.attrs
        xs = [env[v] for v in op.operands]
        out, = op.results
        if name == 'mod_raise':
            polys = ctx.intt_components(xs[0])
            y = ctx.pack_ntt(rns_mod_raise(polys, ctx.basis_at_level[-1], ctx), xs[0])
        elif name == 'const_raw':
            data = attrs['data']
            y = np.frombuffer(data, dtype='<f8' if out.type.dtype == 'f64' else '<c16')
        elif name == 'encode':
            y = (xs[0], out.type.scale)  # encoded by the backend at use
        else:
            y = ctx.apply(name, xs, attrs)
        env[out] = y
        for v in op.operands:
            uses[v] -= 1
            if not uses[v]:
                del env[v]
    return env[p.returns[0]]
