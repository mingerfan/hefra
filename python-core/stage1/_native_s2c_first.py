"""Audited shape, uncertified accuracy: full-complex Q6 -> Q2 -> Q34 -> Q14.

The two outputs of this *private* FHE template are the bottom ciphertext and
final answer. Only L0 may splice the closed sparse lift between them. The
external strategy cannot supply constants or receive a sparse-key value.
"""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from io import BytesIO
import math

from ..mlir import ir
from ._native_contracts import DEFAULT_CUSTOM_CALLS
from ._native_data import feasible, require
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type
from .nonlinear import DEFAULT_RECIPES, digest

RECIPE = 'hefra.bootstrap@2:s2c_first_complex'
# Exact N, prime order, level catalogue, security profile and HYBRID partition.
Q34 = 'fc6eb33eaaa09595a1542295053a706414084d97546af615af547d805c61ed48'
SLOTS = 32768
# Spend an extra limb on the first power and recover it later. This buys
# precision for the C2S diagonals without consuming another output prime.
DROPS = (3, 2, 2, 1, 2, 2, 1, 2)  # final Q15 -> Q14 uses a real PT product
ENTRY, EVAL, EXIT = 3, 27, 11


@lru_cache(maxsize=2)
def _series(k, recovery):
    """Degree 30 Chebyshev expansion of a scaled complex exponential.

    After three squarings and conjugate subtraction the imaginary channel is
    2*sin(2*pi*f). Fold recovery/(4*pi) into the coefficients, not the scale.
    """
    with localcontext() as c:
        c.prec = 80
        pi = Decimal('3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986')
        z = pi*k/8
        gain = (recovery/(4*pi)).sqrt().sqrt().sqrt()
        result = []
        for j in range(31):
            term = value = z**j / math.factorial(j)
            for i in range(1, 200):
                term *= -z*z/(i*(j+i))
                value += term
                if abs(term) < Decimal('1e-75'):
                    break
            else:
                raise ArithmeticError('Bessel series failed to converge')
            result.append((1j**j)*float(gain*value*(2 if j else 1)))
    return tuple(result) + (0j,)  # balanced 32-leaf storage, not a 31st degree term


def _diagonals(stride, inverse):
    """Compose five pow5 butterflies as cyclic diagonals, never an S x S array."""
    import numpy as np
    index = np.arange(SLOTS)
    table = {0: np.ones(SLOTS)}
    for j in (reversed(range(5)) if inverse else range(5)):
        h = stride << j
        a = index % (2*h)
        e = np.fromiter((pow(5, i, 8*h) for i in range(h)), dtype=np.int64, count=h)
        w = np.exp(((-1 if inverse else 1)*1j*math.pi/(4*h))*e)[a % h]
        right, left = (1., w) if inverse else (w, 1.)
        layer = ((0, np.where(a < h, 1., -w)), (h, np.where(a < h, right, 0.)),
                 (-h, np.where(a >= h, left, 0.)))
        result = {}
        for shift, d in layer:
            for offset, v in table.items():
                key = (shift+offset) % SLOTS
                result[key] = result.get(key, 0.) + d*np.roll(v, -shift)
        table = result
    return table  # unnormalized in both directions


def _angle_scale(ctx):
    target, level = 2.**54, EXIT+1
    for count in reversed(DROPS):
        for _ in range(count):
            level += 1
            target *= ctx.divisor(level)
        target = math.sqrt(target)
    require(level == EVAL, 'invalid EvalMod drop schedule')
    return target


@dataclass(frozen=True)
class S2CFirst:
    max_abs_input: float
    recovery: int

    @property
    def k(self):
        return 16 if self.recovery == 128 else 17

    def fingerprint(self):
        c = _series(self.k, self.recovery)
        return dict(recipe_id=RECIPE, recipe_sha256=digest([RECIPE, self.max_abs_input, self.k, self.recovery, Q34]),
                    coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in c]),
                    template_sha256=digest(['pow5-5x3/chain8/sse-h32/exp30-da3/v1', DROPS]),
                    evidence_sha256=digest('research only; neither security nor accuracy certified'))

    def check(self, ctx, port, target, lift):
        feasible(ctx.context_id == Q34, 'S2C-first requires the Q34/P9 full-slot catalogue')
        require(lift and lift.weight == 32 and self.recovery in (128, 512), 'invalid S2C-first lift or gain')
        lift.check(ctx)
        feasible(type(target) is int and 1 <= target <= EXIT, 'S2C-first target exceeds Q14')
        feasible(port.get('keyset') == 'ks0' and port.get('ncomp') == 2 and port['ctx'] == 'ctx0' and
                 (port.get('level') == ENTRY if port['kind'] == 'fhe.ct' else
                  port['domain'] == 'ntt' and tuple(port['basis']) == ctx.basis_at_level[ENTRY]),
                 'S2C-first requires two components at Q6 under ks0')
        feasible(abs(math.log2(port['scale'])-40) <= 1, 'S2C-first needs a 39..41 bit input scale')

    def build(self, ctx, profile, port, target, lift):
        from ._native_analysis import _hard_gate
        from ._native_plan import _Plan
        self.check(ctx, port, target, lift)
        module = ir.Module.create()
        module.operation.attributes['fhe.crypto_context'] = crypto_attr(ctx)
        with ir.InsertionPoint(module.body):
            fn = ir.Operation.create('func.func', regions=1, attributes={'sym_name': attr('refresh')})
        block = fn.regions[0].blocks.append(ct_type(level=ENTRY, scale=port['scale']))
        plan = _Plan(ctx, profile, DEFAULT_CUSTOM_CALLS, {})
        literals = {}

        def pt(x, z, scale, op='mul_plain'):
            if scale == 1.:
                require(z == -1j, 'only the exact -i monomial has unit scale')
            else:
                feasible(math.log2(scale) >= profile.b_min, 'S2C-first plaintext scale below b_min')
            ty = pt_type(level=info(x.type)['level'], scale=scale)
            key = ty, z
            if key not in literals:
                literals[key] = block.add_argument(ty, ir.Location.unknown())
            return plan.emit(op, [x, literals[key]])

        def layer(x, stride, inverse, gain, desired):
            import numpy as np
            t = info(x.type)
            scale = ctx.divisor(t['level'])*desired/t['scale']
            diagonals = _diagonals(stride, inverse)
            # Baby table with one rotation key. Signed giant Horner chains
            # share one key per direction; the last block is cyclic.
            jump = 8*stride
            babies = [x]
            for _ in range(7):
                babies.append(plan.emit('rotate', [babies[-1]], step=stride))
            blocks = {}
            for k, d in sorted(diagonals.items()):
                g, b = divmod(k, jump)
                if stride != 1024 and g*jump >= SLOTS//2:
                    g -= SLOTS//jump
                row = np.roll(d, g*jump)*gain
                term = pt(babies[b//stride], row.astype('<c16', copy=False).tobytes(), scale)
                blocks[g] = term if g not in blocks else plan.emit('add', [blocks[g], term])
            out = blocks[0]
            for sign in (1, -1):
                end = max(sign*g for g in blocks)
                if not end:
                    continue
                acc = blocks[sign*end]
                for i in reversed(range(end)):
                    acc = plan.emit('rotate', [acc], step=sign*jump)
                    if i:
                        acc = plan.emit('add', [acc, blocks[sign*i]])
                out = plan.emit('add', [out, acc])
            return plan.emit('rescale_next', [out])

        def reduce_product(y, n):
            for _ in range(n):
                y = plan.emit('rescale_next', [y])
            return y

        def square(x, n):
            return reduce_product(plan.emit('relin', [plan.emit('square', [x])]), n)

        def add_constant(x, z):
            return pt(x, z, info(x.type)['scale'], 'add_plain')

        def periodic(x):
            # 2T_(2m) = (2T_m)^2 - 2. A low branch multiplies by an
            # encoded 1 at the scale of the matching high power, so the
            # addition before the common real rescales is bit-exact.
            powers = {1: plan.emit('add', [x, x])}
            for j in range(4):
                powers[2 << j] = add_constant(square(powers[1 << j], DROPS[j]), -2.)

            def tree(a):
                m = len(a)//2
                if m == 1:
                    return add_constant(reduce_product(pt(x, a[1], info(x.type)['scale']), DROPS[0]), a[0])
                lo, hi = list(a[:m]), list(a[m:])
                for i in range(1, m):
                    lo[i] -= hi[-i]
                hi[0] *= .5
                left = pt(tree(lo), 1., info(powers[m].type)['scale'])
                right = plan.emit('relin', [plan.emit('mul', [tree(hi), powers[m]])])
                return reduce_product(plan.emit('add', [left, right]), DROPS[m.bit_length()-1])

            y = tree(_series(self.k, self.recovery))
            for count in DROPS[5:]:
                y = square(y, count)
            return plan.emit('sub', [y, plan.emit('conjugate', [y])])

        with ir.InsertionPoint(block):
            # DFT maps slot entries into coefficients (in bit-reversed order).
            # Its inverse cancels that permutation after the lift. No external
            # bit reversal, scale retag or cleartext tap.
            x = block.arguments[0]
            bottom = math.prod(ctx.basis_at_level[0])
            for stride, desired in zip((1, 32, 1024), (2.**49, 2.**60, bottom/self.recovery), strict=True):
                x = layer(x, stride, False, 1., desired)
            low = x
            low_scale = info(low.type)['scale']
            top = block.add_argument(ct_type(level=len(ctx.basis_at_level)-1, scale=low_scale), ir.Location.unknown())
            # Real/imag extraction below doubles each component. Normalize by
            # S, by the actual B/Delta (not the requested gain), and by K.
            gain = low_scale/(bottom*2*self.k*SLOTS)
            x = layer(top, 1024, True, 1., 2.**67)
            x = layer(x, 32, True, 2.**-6, 2.**80)
            x = layer(x, 1, True, gain*64, _angle_scale(ctx))
            conj = plan.emit('conjugate', [x])
            re = periodic(plan.emit('add', [x, conj]))
            im = periodic(pt(plan.emit('sub', [x, conj]), -1j, 1.))
            y = plan.emit('add', [pt(re, -1j, 1.), im])
            # The rounded square-root ladder alone does not land on exactly
            # 2^50. Reserve Q15 for an actual encoded unit and a final drop.
            scale = ctx.divisor(EXIT+1)*2.**50/info(y.type)['scale']
            y = plan.emit('rescale_next', [pt(y, 1., scale)])
            end = info(y.type)
            require(end['level'] == EXIT and end['scale'] == 2.**50,
                    'unexpected S2C-first output scale or level')
            result = plan.to_level(y, target)
            ir.Operation.create('func.return', operands=[low, result])
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
            [v.type for v in block.arguments], [low.type, result.type]))
        _hard_gate(module, ctx, profile, DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
        return module, [z for _, z in literals]


def _constant(primes, n, scale, value):
    """Round the two monomial coefficients exactly, even above int64."""
    from fractions import Fraction
    import numpy as np
    from ._native_ntt import root
    a, b = (round(Fraction(x)*Fraction(scale)) for x in (value.real, value.imag))
    require(2*max(abs(a), abs(b)) < math.prod(primes), 'scalar plaintext exceeds centered capacity')
    data = np.empty((len(primes), 2, n//2), dtype='<u8')
    for i, q in enumerate(primes):
        w = pow(root(n, q), n//2, q)
        data[i, 0] = (a+b*w) % q
        data[i, 1] = (a-b*w) % q
    return data.tobytes()


def bind_constants(args, literals, ctx, staged):
    """Stream multi-GiB portable NTT assets through the immutable content store."""
    import numpy as np
    from ._native_wide_encoding import WideEncoder
    require(staged is not None, 'S2C-first requires the Stage 1 staging store')
    with WideEncoder(ctx) as encoder:
        for arg, z in zip(args, literals, strict=True):
            t = info(arg.type)
            q, scale = tuple(t['basis']), t['scale']
            if isinstance(z, bytes):
                data = encoder.encode(q, scale, np.frombuffer(z, dtype='<c16'))
            else:
                data = _constant(q, ctx.N, scale, z)
            h = staged.put(BytesIO(data))
            attrs = dict(pt_id=attr('planner_pt_'+h), sha256=attr(h), byte_len=attr(len(data)))
            v = ir.Operation.create('rns.pt_ref', results=[arg.type], attributes=attrs).result
            arg.replace_all_uses_with(v)
