"""Research templates: Q34 full complex or Q43 explicit real projection.

The two outputs of this *private* FHE template are the bottom ciphertext and
final answer. Only L0 may splice the closed sparse lift between them. The
external strategy cannot supply constants or receive a sparse-key value.
"""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
import struct

from .._native.inspect_cache import active_scope
from ..mlir import ir
from ._native_contracts import DEFAULT_CUSTOM_CALLS
from ._native_data import feasible, require, scale_bits
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type
from .nonlinear import DEFAULT_RECIPES, digest

RECIPE = 'hefra.bootstrap@2:s2c_first_complex'
# Exact N, prime order, level catalogue, security profile and HYBRID partition.
Q34 = 'fc6eb33eaaa09595a1542295053a706414084d97546af615af547d805c61ed48'
REAL_RECIPE = 'hefra.bootstrap@2:s2c_first_real'
# N=64, test-only-ternary, otherwise exactly the Q43/P11 ladder. A separate
# recipe: one five-butterfly layer covers all 32 slots, not all 32768.
SMALL_RECIPE = 'hefra.bootstrap@2:c2s_fixture64'
# A structural/arithmetical fixture. The three overlapping five-stage
# transforms exercise signed diagonals; they are NOT a 15-stage DFT.
SIGNED_RECIPE = 'hefra.bootstrap@2:c2s_signed512'
SIGNED512 = '32a4d9a396d36eca6ceec6f70e56f27ab8507967294aaf1a92b03d3f828124b4'
SMALL = 'e1ba7e8badb967fb30502d54a31370485235a6b4c88be672500d4e47521e1297'
Q43 = ('e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7',  # P11
       'faa2db962c57e36912500df5bcef68767aefc8c33678d6a5ee14cd1a03c4b9ca')  # P12
REAL_DROPS = (3, 2, 1, 2, 1, 2, 1, 2)  # Q39 -> Q25, then one more for -i
REAL_EXIT = 21  # Q24, not logical level 24
SLOTS = 32768
# Spend an extra limb on the first power and recover it later. This buys
# precision for the C2S diagonals without consuming another output prime.
DROPS = (3, 2, 2, 1, 2, 2, 1, 2)  # final Q15 -> Q14 uses a real PT product
ENTRY, EVAL, EXIT = 3, 27, 11


@lru_cache(maxsize=4)
def _series(k, recovery, degree=30):
    """Chebyshev expansion of a scaled complex exponential.

    After three squarings and conjugate subtraction the imaginary channel is
    2*sin(2*pi*f). Fold recovery/(4*pi) into the coefficients, not the scale.
    """
    with localcontext() as c:
        c.prec = 80
        pi = Decimal('3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986')
        z = pi*k/8
        gain = (recovery/(4*pi)).sqrt().sqrt().sqrt()
        result = []
        for j in range(degree+1):
            term = value = z**j / math.factorial(j)
            for i in range(1, 200):
                term *= -z*z/(i*(j+i))
                value += term
                if abs(term) < Decimal('1e-75'):
                    break
            else:
                raise ArithmeticError('Bessel series failed to converge')
            result.append((1j**j)*float(gain*value*(2 if j else 1)))
    return tuple(result) + (0j,)*(31-degree)  # zero-padded 32-leaf storage


def _diagonals(stride, inverse, slots=SLOTS):
    """Compose five pow5 butterflies as cyclic diagonals, never an S x S array."""
    import numpy as np
    index = np.arange(slots)
    table = {0: np.ones(slots)}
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
                key = (shift+offset) % slots
                result[key] = result.get(key, 0.) + d*np.roll(v, -shift)
        table = result
    return table  # unnormalized in both directions


def _angle_scale(ctx, drops=DROPS, exit_level=EXIT):
    target, level = (2.**45 if exit_level == REAL_EXIT else 2.**54), exit_level+1
    for count in reversed(drops):
        for _ in range(count):
            level += 1
            target *= ctx.divisor(level)
        target = math.sqrt(target)
    require(level == len(ctx.basis_at_level)-4, 'invalid EvalMod drop schedule')
    return target


@dataclass(frozen=True)
class S2CFirst:
    max_abs_input: float
    recovery: int
    real_k: int | None = None
    fixture64: bool = False
    signed512: bool = False

    @property
    def real_projection(self):
        return self.real_k is not None

    @property
    def k(self):
        return self.real_k if self.real_projection else (16 if self.recovery == 128 else 17)

    @property
    def degree(self):
        return 22 if self.real_k == 12 else 30

    @property
    def exit_level(self):
        return REAL_EXIT if self.real_projection else EXIT

    @property
    def output_scale(self):
        return 2.**40 if self.real_projection else 2.**50

    def fingerprint(self):
        c = _series(self.k, self.recovery, self.degree)
        if self.signed512:
            return dict(recipe_id=SIGNED_RECIPE, recipe_sha256=digest([SIGNED_RECIPE, self.max_abs_input, SIGNED512]),
                        coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in c]),
                        template_sha256=digest(['pow5-5x3/stride8-2-1/sse-h32/real-da3/v1', REAL_DROPS]),
                        evidence_sha256=digest('test-only; structural and arithmetic checks, not a DFT'))
        if self.fixture64:
            return dict(recipe_id=SMALL_RECIPE, recipe_sha256=digest([SMALL_RECIPE, self.max_abs_input, SMALL]),
                        coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in c]),
                        template_sha256=digest(['pow5-5/gain-only/sse-h32/real-da3/v1', REAL_DROPS]),
                        evidence_sha256=digest('test-only; no security or accuracy certificate'))
        if self.real_projection:
            return dict(recipe_id=REAL_RECIPE,
                        recipe_sha256=digest([REAL_RECIPE, self.max_abs_input, self.k, self.recovery, Q43]),
                        coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in c]),
                        template_sha256=digest(['pow5-5x3/chain8/sse-h32/real-da3/v1', self.degree, REAL_DROPS]),
                        evidence_sha256=digest('research only; no tail, security or accuracy certificate'))
        return dict(recipe_id=RECIPE, recipe_sha256=digest([RECIPE, self.max_abs_input, self.k, self.recovery, Q34]),
                    coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in c]),
                    template_sha256=digest(['pow5-5x3/chain8/sse-h32/exp30-da3/v1', DROPS]),
                    evidence_sha256=digest('research only; neither security nor accuracy certified'))

    def check(self, ctx, port, target, lift):
        if self.fixture64 or self.signed512:
            require(not (self.fixture64 and self.signed512) and
                    ctx.context_id == (SIGNED512 if self.signed512 else SMALL) and self.real_k == 17 and self.recovery == 32,
                    'invalid test-only C2S fixture')
        elif self.real_projection:
            feasible(ctx.context_id in Q43, 'real S2C-first requires the Q43/P11 or Q43/P12 catalogue')
            require(self.real_k in (12, 17) and self.recovery == 32, 'invalid real S2C-first approximation')
        else:
            feasible(ctx.context_id == Q34, 'S2C-first requires the Q34/P9 full-slot catalogue')
            require(self.recovery in (128, 512), 'invalid S2C-first gain')
        require(lift and lift.weight == 32, 'invalid S2C-first lift')
        lift.check(ctx)
        feasible(type(target) is int and 1 <= target <= self.exit_level, 'S2C-first target exceeds output level')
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
        drops = REAL_DROPS if self.real_projection else DROPS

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
            if self.fixture64 and stride != 1024:
                return plan.emit('rescale_next', [pt(x, gain, scale)])
            unsigned = stride == 1024
            slots = ctx.N//2
            if self.fixture64:
                stride = 1
            elif self.signed512:
                stride = {1024: 8, 32: 2, 1: 1}[stride]
            diagonals = _diagonals(stride, inverse, slots)
            # Baby table with one rotation key. Signed giant Horner chains
            # share one key per direction; the last block is cyclic.
            jump = 8*stride
            babies = [x]
            for _ in range(7):
                babies.append(plan.emit('rotate', [babies[-1]], step=stride))
            blocks = {}
            for k, d in sorted(diagonals.items()):
                g, b = divmod(k, jump)
                if not unsigned and g*jump >= slots//2:
                    g -= slots//jump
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
                powers[2 << j] = add_constant(square(powers[1 << j], drops[j]), -2.)

            def tree(a):
                m = len(a)//2
                if m == 1:
                    return add_constant(reduce_product(pt(x, a[1], info(x.type)['scale']), drops[0]), a[0])
                lo, hi = list(a[:m]), list(a[m:])
                for i in range(1, m):
                    lo[i] -= hi[-i]
                hi[0] *= .5
                left = pt(tree(lo), 1., info(powers[m].type)['scale'])
                # A padded zero branch contributes no product or switch. Keep the
                # low branch's actual unit multiplication and common rescale.
                if any(hi):
                    right = plan.emit('relin', [plan.emit('mul', [tree(hi), powers[m]])])
                    left = plan.emit('add', [left, right])
                return reduce_product(left, drops[m.bit_length()-1])

            y = tree(_series(self.k, self.recovery, self.degree))
            for count in drops[5:]:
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
            gain = low_scale/(bottom*2*self.k*(ctx.N//2))
            x = layer(top, 1024, True, 1., 2.**67)
            x = layer(x, 32, True, 2.**-6, 2.**80)
            x = layer(x, 1, True, gain*64, _angle_scale(ctx, drops, self.exit_level))
            conj = plan.emit('conjugate', [x])
            re = periodic(plan.emit('add', [x, conj]))
            if self.real_projection:
                # Re(x) is the requested ideal function. The final -i also
                # pays for the exact Q25 -> Q24 scale closure.
                y, unit = re, -1j
            else:
                im = periodic(pt(plan.emit('sub', [x, conj]), -1j, 1.))
                y, unit = plan.emit('add', [pt(re, -1j, 1.), im]), 1.
            scale = ctx.divisor(self.exit_level+1)*self.output_scale/info(y.type)['scale']
            y = plan.emit('rescale_next', [pt(y, unit, scale)])
            end = info(y.type)
            require(end['level'] == self.exit_level and end['scale'] == self.output_scale,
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


def _template_key(context_id, ordered_basis, scale, word_bytes, z):
    # The diagonal encoder and exact scalar monomial are distinct even for
    # identical byte patterns. Never narrow arbitrary numeric objects to f64.
    if type(z) is bytes:
        kind, contents = 'slots', z
    elif type(z) in (float, complex):
        kind, contents = 'monomial', struct.pack('<dd', z.real, z.imag)
    else:
        return None
    return context_id, ordered_basis, scale_bits(scale), word_bytes, kind, sha256(contents).digest()


def _stage_constant(staged, encoder, ctx, q, scale, z):
    import numpy as np
    if isinstance(z, bytes):
        data = encoder.encode(q, scale, np.frombuffer(z, dtype='<c16'))
    else:
        data = _constant(q, ctx.N, scale, z)
    return staged.put(BytesIO(data)), len(data)


def bind_constants(args, literals, ctx, staged):
    """Resolve the entire ordinary batch before mutating any MLIR use."""
    from .._native.offline import offline_backend
    from ._native_offline import stage_templates, template_task
    require(staged is not None, 'S2C-first requires the Stage 1 staging store')
    pairs = list(zip(args, literals, strict=True))
    if offline_backend() == 'python' or any(type(z) not in (bytes, float, complex) for _, z in pairs):
        # Do not silently narrow arbitrary exact numeric objects to binary64.
        handles = list(_python_constants(pairs, ctx, staged))
    else:
        tasks = []
        for arg, z in pairs:
            t = info(arg.type)
            tasks.append(template_task(ctx, tuple(t['basis']), t['scale'], z))
        handles = stage_templates(ctx, staged, tasks, recipe='s2c-first/pre-rotated-or-monomial@1')
    for (arg, _), (h, size) in zip(pairs, handles, strict=True):
        attrs = dict(pt_id=attr('planner_pt_'+h), sha256=attr(h), byte_len=attr(size))
        v = ir.Operation.create('rns.pt_ref', results=[arg.type], attributes=attrs).result
        arg.replace_all_uses_with(v)


def _python_constants(pairs, ctx, staged):
    from ._native_offline import verify_blob
    from ._native_wide_encoding import WideEncoder
    scope = active_scope()
    refs = scope.pt_refs.setdefault(staged, {}) if scope is not None else None
    with WideEncoder(ctx) as encoder:
        for arg, z in pairs:
            t = info(arg.type)
            q, scale = tuple(t['basis']), t['scale']
            key = _template_key(ctx.context_id, q, scale, 8, z) if refs is not None else None
            if key is not None and key in refs:
                h, size = refs[key]
                verify_blob(staged, h, size)
            else:
                h, size = _stage_constant(staged, encoder, ctx, q, scale, z)
                if key is not None:
                    refs[key] = h, size
            yield h, size
