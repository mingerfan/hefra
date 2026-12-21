"""Test-only full-slot CKKS refresh templates, expanded on native MLIR.

A private typed call freezes the boundary during outer planning. No client
callback, user-supplied decomposition or `verified` attribute is accepted.
At conversion the compiler replays the frozen body, lowers ordinary FHE ops with
its normal passes, binds the lifted input and public PTs, and inlines it.
"""
import cmath
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import math
import struct

from ..mlir import ir, passmanager
from ._native_contracts import DEFAULT_CUSTOM_CALLS, _basis_attr
from ._native_data import feasible, positive, require, scale_from_bits
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type, unpack
from ._native_ntt import ntt
from ._native_s2c_first import RECIPE as S2C_RECIPE, REAL_RECIPE, SIGNED_RECIPE, SMALL_RECIPE, S2CFirst
from .nonlinear import DEFAULT_RECIPES, digest


_DENSE = 'hefra.bootstrap@1:complex_taylor'
_RADIX2 = 'hefra.bootstrap@1:radix2_taylor'
S2C_RECIPES = frozenset((S2C_RECIPE, REAL_RECIPE, SMALL_RECIPE, SIGNED_RECIPE))
BOOTSTRAP_RECIPES = frozenset((_DENSE, _RADIX2)) | S2C_RECIPES
_PROFILE = 'hefra.bootstrap_profile_sha256'
_TARGET = 'hefra.bootstrap_target'
_COEFFICIENTS = tuple(1j**k / math.factorial(k) for k in range(11))


@lru_cache(maxsize=4)
def _roots(n):
    return tuple(cmath.exp(1j*math.pi*k/n) for k in range(2*n))


@dataclass(frozen=True)
class BootstrapProfile:
    """Opt-in B4 circuits, not a production security or error claim.

    ``dense`` is the original reference for N=8/16. ``radix2`` also accepts
    N=1024/4096 with the 51-bit work / 59-bit refresh test catalog. Both
    require full packing and a test-only ternary context.
    """
    slots: int
    evalmod_degree: int = 10
    double_angle: int | None = None
    max_abs_input: float = 1.
    transform: str = 'dense'

    def __post_init__(self):
        require(type(self.transform) is str and self.transform in ('dense', 'radix2'),
                'unsupported bootstrap transform')
        sizes = (4, 8) if self.transform == 'dense' else (4, 8, 512, 2048)
        require(type(self.slots) is int and self.slots in sizes, 'unsupported full-slot bootstrap size')
        require(type(self.evalmod_degree) is int and self.evalmod_degree == len(_COEFFICIENTS)-1,
                'bootstrap reference recipe requires EvalMod degree 10')
        # For a ternary key, |phase/q0| <= (N+1)/2. Keep |Taylor argument| <= 1/2.
        rounds = math.ceil(math.log2(2*math.pi*(2*self.slots+1)))
        if self.double_angle is None:
            object.__setattr__(self, 'double_angle', rounds)
        require(type(self.double_angle) is int and self.double_angle == rounds,
                'invalid bootstrap double-angle count for the ring')
        require(type(self.max_abs_input) in (int, float) and 0 < self.max_abs_input <= 1,
                'bootstrap max_abs_input must be in (0, 1]')

    @property
    def depth(self):
        stages = 1 if self.transform == 'dense' else self.slots.bit_length()-1
        return 2*stages + self.evalmod_degree + self.double_angle

    def fingerprint(self):
        # Include the actual binary64 twiddles (libm can differ across hosts).
        values = _COEFFICIENTS + _roots(2*self.slots)
        recipe, fft = _DENSE, 'pow5-diagonals'
        if self.transform == 'radix2':
            recipe, fft = _RADIX2, 'pow5-radix2/bitrev/51-59-51'
        return dict(recipe_id=recipe, recipe_sha256=digest([recipe, asdict(self)]),
                    coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in values]),
                    template_sha256=digest(fft + '/exp-horner/square/imag/pt-u64-v1'),
                    evidence_sha256=digest('test-only-ternary; no numerical certificate'))

    def check(self, ctx, port, target, lift=None):
        require(ctx.security_profile == 'test-only-ternary' and ctx.N == 2*self.slots,
                'bootstrap reference profile requires test-only-ternary and full packing')
        levels = ctx.basis_at_level
        if lift is None:
            feasible(ctx.catalog == 'single' and len(levels[0]) == 1,
                     'bootstrap needs a nested single-prime catalog')
        else:
            lift.check(ctx)
            feasible(ctx.catalog == 'single' and all(b[:-1] == a for a, b in zip(levels, levels[1:])),
                     'SSE reference needs single-prime drops above Q2')
        bottom = math.prod(levels[0])
        feasible(type(target) is int and 1 <= target <= len(levels)-1-self.depth,
                 'bootstrap target_level exceeds available working depth')
        feasible(ctx.ordered_P and math.prod(ctx.ordered_P) > max(map(math.prod, ctx.digit_partition)),
                 'bootstrap requires auxiliary P larger than each key-switch digit')
        require(port.get('kind') in ('fhe.ct', 'rns.ct') and port['ctx'] == 'ctx0' and port['ncomp'] == 2 and
                (port.get('level') == 0 if port['kind'] == 'fhe.ct' else
                 port['domain'] == 'ntt' and tuple(port['basis']) == levels[0]),
                'bootstrap requires a two-component level 0 ciphertext')
        scale = positive(port['scale'])
        feasible(scale <= bottom/256, 'insufficient bootstrap input headroom')
        # Narrow reference parameters: the tiny C2S weights lose precision at
        # low scales, and repeated squaring amplifies even small scale drift.
        if self.transform == 'dense':
            feasible(bottom.bit_length() == 58 and abs(math.log2(scale)-49) <= .01 and
                     all(abs(math.log2(b[-1])-49) < 1e-6 for b in levels[1:]),
                     'bootstrap reference needs a 58-bit bottom, 49-bit drops and working scale')
        else:
            # Only the refresh segment runs at high precision. Lower levels
            # are reserved for the caller, including any final projection.
            work = len(levels)-1-self.depth
            feasible(bottom.bit_length() == 60 and abs(math.log2(scale)-51) <= .01 and
                     all(abs(math.log2(b[-1]) - (51 if i <= work else 59)) < 1e-6
                         for i, b in enumerate(levels[1:], 1)),
                     'radix2 bootstrap needs 60-bit bottom, 51-bit work and 59-bit refresh primes')


@dataclass(frozen=True)
class BootstrapSite:
    profile: BootstrapProfile | S2CFirst
    target: int
    plan: object = None

    @classmethod
    def from_declaration(cls, attrs, profile):
        from ._native_bootstrap_plan import BootstrapBindings
        if _PROFILE not in attrs:
            return None
        if type(profile) is BootstrapBindings:
            site = profile.resolve(unpack(attrs['sym_name']))
            require(set(attrs) == {'sym_name', 'sym_visibility', 'function_type', _PROFILE, _TARGET} and
                    attrs['sym_visibility'] == attr('private') and attrs[_TARGET] == attr(site.target) and
                    attrs[_PROFILE] == attr(digest(site.plan.manifest())), 'bootstrap planned signature mismatch')
            return site
        require(type(profile) is BootstrapProfile and
                set(attrs) == {'sym_name', 'sym_visibility', 'function_type', _PROFILE, _TARGET} and
                unpack(attrs['sym_visibility']) == 'private' and unpack(attrs[_PROFILE]) == digest(profile.fingerprint()),
                'unverified bootstrap declaration or profile mismatch')
        return cls(profile, unpack(attrs[_TARGET]))

    def emit(self, fn, symbol, x, ctx, numeric):
        if self.plan is None:
            result = self.result_type(x.type, ctx, numeric)
        else:
            # The frozen schedule was extracted from the returned SSA value.
            # Gate 1A will replay the body independently against this signature.
            level, bits, ncomp = self.plan.schedule[-1]
            result = ct_type(keyset=self.plan.keyset, level=level, scale=scale_from_bits(bits), ncomp=ncomp)
        sig = ir.FunctionType.get([x.type], [result])
        fields = {'sym_name': attr(symbol), 'sym_visibility': attr('private'), 'function_type': ir.TypeAttr.get(sig),
                  _PROFILE: attr(digest(self.plan.manifest() if self.plan else self.profile.fingerprint())),
                  _TARGET: attr(self.target)}
        ir.Operation.create('func.func', regions=1, attributes=fields, ip=ir.InsertionPoint(fn))
        return ir.Operation.create('func.call', operands=[x], results=[result],
                                   attributes={'callee': ir.FlatSymbolRefAttr.get(symbol)}).result

    def body(self, ctx, numeric, port):
        if self.plan is not None:
            return self.plan.materialize(port, ctx, numeric)
        return _body(self, ctx, numeric, port)

    def result_type(self, ty, ctx, numeric):
        # Infer the boundary from the same native arithmetic used to lower it,
        # not a guessed steady scale or an independent depth/scale simulator.
        module, _ = self.body(ctx, numeric, info(ty) or {})
        block = module.body.operations[0].regions[0].blocks[0]
        return block.operations[-1].operands[-1].type

    def inline(self, op, ctx, numeric, sources, keyswitches, staged=None):
        require(sources is not None and len(op.operands) == len(op.results) == 1,
                'bootstrap lowering requires one ciphertext and a plaintext source table')
        x = op.operands[0]
        module, literals = self.body(ctx, numeric, info(x.type) or {})
        regions = self.plan and self.plan.regions
        if regions:
            from ._native_c2s_plan import detach
            detach(module, regions)
        keyswitches.annotate(module, module.body.operations[0].regions[0].blocks[0], ctx, unpack(op.attributes['callee']))
        passmanager.PassManager.parse('builtin.module(hefra-convert-fhe-to-rns)').run(module.operation)
        keyswitches.converted(module)
        block = module.body.operations[0].regions[0].blocks[0]
        *body, ret = [v.operation for v in block.operations]
        y = ret.operands[-1]
        require(y.type == op.result.type, 'bootstrap converted output type mismatch')
        with ir.InsertionPoint(op):
            if self.plan and self.plan.pre_steps:
                from ._native_s2c_first import bind_constants
                source, top, *handoff = (v for v in block.arguments if info(v.type)['kind'] == 'rns.ct')
                require(source.type == x.type, 'bootstrap pre-transform input mismatch')
                source.replace_all_uses_with(x)
                pts = [v for v in block.arguments if info(v.type)['kind'] == 'rns.pt']
                if regions:
                    local = {i for region in regions for i in region.indices}
                    ordinary = [(a, z) for i, (a, z) in enumerate(zip(pts, literals, strict=True)) if i not in local]
                    bind_constants(*zip(*ordinary), ctx, staged)
                else:
                    bind_constants(pts, literals, ctx, staged)
                x = ret.operands[0]
                cut = body.index(x.owner.operation)+1
                for inst in body[:cut]:
                    inst.move_before(op)
                body = body[cut:]
            else:
                top, *pts = block.arguments
            lift = self.plan and self.plan.contract.lift
            raised = (lift.inline(ctx, keyswitches, self.plan.symbol, x, op) if lift else _lift(x, top.type))
            require(raised.type == top.type, 'bootstrap lift type mismatch')
            if regions:
                # The temporary function returns real rescaled CTs between
                # cuts. Insert each call immediately before the converter's
                # fresh unpack; never forward components across a call.
                sources_ct = [raised, *list(ret.operands)[1:-1]]
                for r, source_ct, dest in zip(regions, sources_ct, handoff, strict=True):
                    use, = dest.uses
                    anchor = use.owner
                    require(anchor.name == 'rns.ct_unpack', 'missing C2S handoff unpack')
                    call = ir.Operation.create('func.call', operands=[source_ct], results=[dest.type],
                            attributes={'callee': ir.FlatSymbolRefAttr.get(r.symbol)}, ip=ir.InsertionPoint(anchor))
                    dest.replace_all_uses_with(call.result)
                body = [v.operation for v in block.operations if v.operation != ret]
            else:
                top.replace_all_uses_with(raised)
            if not (self.plan and self.plan.pre_steps):
                for arg, slots in zip(pts, literals, strict=True):
                    arg.replace_all_uses_with(_plaintext(arg.type, slots, ctx, sources))
        ret.erase()
        for inst in body:
            inst.move_before(op)
        op.result.replace_all_uses_with(y)
        op.erase()


def _body(site, ctx, numeric, port, lift=None):
    """Build an isolated FHE function (raised CT, public PTs...) -> CT."""
    from ._native_analysis import _hard_gate
    from ._native_plan import _Plan
    bp = site.profile
    bp.check(ctx, port, site.target, lift)
    top = len(ctx.basis_at_level)-1
    ty = ct_type(keyset=port['keyset'], level=top, scale=port['scale'])
    module = ir.Module.create()
    module.operation.attributes['fhe.crypto_context'] = crypto_attr(ctx)
    with ir.InsertionPoint(module.body):
        fn = ir.Operation.create('func.func', regions=1, attributes={'sym_name': attr('refresh')})
    block = fn.regions[0].blocks.append(ty)
    plan = _Plan(ctx, numeric, DEFAULT_CUSTOM_CALLS, {})
    literals = {}

    def plain(name, x, slots, scale):
        feasible(math.log2(scale) >= numeric.b_min, 'bootstrap plaintext scale below b_min')
        pt = pt_type(level=info(x.type)['level'], scale=scale)
        key = pt, slots
        if key not in literals:
            literals[key] = block.add_argument(pt, ir.Location.unknown())
        return plan.emit(name, [x, literals[key]])

    def weighted(x, slots):
        divisor = ctx.divisor(info(x.type)['level'])
        return plan.emit('rescale_next', [plain('mul_plain', x, slots, divisor)])

    def product(x, y):
        if x == y:
            z = plan.emit('square', [x])
        else:
            z = plan.emit('mul', [x, plan.to_level(y, info(x.type)['level'])])
        return plan.emit('rescale_next', [plan.emit('relin', [z])])

    def evalmod(x):
        # exp(i*x) on [-1/2, 1/2], then restore the angle and extract 2i*sin.
        y = weighted(x, (_COEFFICIENTS[-1],)*bp.slots)
        for k in reversed(range(bp.evalmod_degree)):
            y = plain('add_plain', y, (_COEFFICIENTS[k],)*bp.slots, info(y.type)['scale'])
            if k:
                y = product(y, x)
        for _ in range(bp.double_angle):
            y = product(y, y)
        return plan.emit('sub', [y, plan.emit('conjugate', [y])])

    def rotations(x):
        return [x] + [plan.emit('rotate', [x], step=k) for k in range(1, bp.slots)]

    def transform(rotated, element):
        acc = None
        for k, v in enumerate(rotated):
            diag = tuple(element(i, (i+k) % bp.slots) for i in range(bp.slots))
            term = weighted(v, diag)
            acc = term if acc is None else plan.emit('add', [acc, term])
        return acc

    def reduce_real(z):
        return evalmod(plan.emit('add', [z, plan.emit('conjugate', [z])]))

    def dense(x):
        roots = _roots(ctx.N)
        matrix = [[roots[(pow(5, i, 2*ctx.N)*j) % len(roots)] for j in range(bp.slots)] for i in range(bp.slots)]
        shared = rotations(x)
        channels = []
        for unit in (1, 1j):
            z = transform(shared, lambda i, j: (unit*matrix[j][i]).conjugate()*pre)
            reduced = reduce_real(z)
            channels.append(transform(rotations(reduced), lambda i, j: unit*matrix[i][j]*post))
        return plan.emit('add', channels)

    def butterfly(x, half, factor, inverse, target=None):
        t = info(x.type)
        pt_scale = ctx.divisor(t['level'])
        if target is not None:
            # Real arithmetic, not a metadata retag: raise precision before
            # the angle doublings, then return to the caller's scale band.
            pt_scale = plan.solve(x, target)
        acc = None
        for step, diagonal in _butterfly_diagonals(bp.slots, half, factor, inverse):
            v = plan.emit('rotate', [x], step=step) if step else x
            term = plain('mul_plain', v, diagonal, pt_scale)
            acc = term if acc is None else plan.emit('add', [acc, term])
        return plan.emit('rescale_next', [acc])

    def radix2(x):
        halves = [1 << k for k in range(bp.slots.bit_length()-1)]
        # Spread the tiny C2S normalization over the inverse butterflies,
        # using exact powers of two except for a single binary64 mantissa.
        mant, exponent = math.frexp(pre)
        shift, extra = divmod(exponent, len(halves))
        for i, half in enumerate(reversed(halves[1:])):
            x = butterfly(x, half, 2.**(shift + (i < extra)), True, 2.**59 if not i else None)
        channels = []
        for unit in (1, 1j):
            z = butterfly(x, 1, unit.conjugate()*math.ldexp(mant, shift), True)
            channels.append(butterfly(reduce_real(z), 1, unit*post, False))
        # The pointwise periodic circuit commutes with bit reversal. Fuse
        # both channels after the first forward stage; no explicit shuffle.
        x = plan.emit('add', channels)
        for half in halves[1:]:
            x = butterfly(x, half, 1., False, 2.**51 if 2*half == bp.slots else None)
        return x

    scale, q0 = port['scale'], math.prod(ctx.basis_at_level[0])
    pre = scale*(2*math.pi/(1 << bp.double_angle))/(2*bp.slots*q0)
    post = q0/(4j*math.pi*scale)
    with ir.InsertionPoint(block):
        result = (dense if bp.transform == 'dense' else radix2)(block.arguments[0])
        require(info(result.type)['level'] == top-bp.depth, 'bootstrap recipe depth mismatch')
        result = plan.to_level(result, site.target)
        ir.Operation.create('func.return', operands=[result])
    fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([v.type for v in block.arguments], [result.type]))
    # Verify every internal scale and transition, not just the signature.
    _hard_gate(module, ctx, numeric, DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
    return module, [slots for _, slots in literals]


def _butterfly_diagonals(slots, half, factor, inverse):
    """One pow5 stage as cyclic diagonals. Blocks have size 2*half.

    Roots i and i+half differ by a sign; their squares are the roots of
    the next smaller transform. Join (a,b) as (a+w*b, a-w*b), or split
    (u,v) into (u+v, conj(w)*(u-v)). The 1/S normalization lives in pre.
    """
    size = 2*half
    stride = slots // size
    roots = _roots(2*slots)
    w = tuple(roots[stride*pow(5, i, 4*size)] for i in range(half))
    if inverse:
        w = tuple(z.conjugate() for z in w)
    ones, zeros = (factor,)*half, (0.,)*half
    twiddles = tuple(factor*z for z in w)
    yield 0, (ones + tuple(-z for z in twiddles))*stride
    right, left = (ones, twiddles) if inverse else (twiddles, ones)
    if stride == 1:  # +half and -half name the same cyclic rotation.
        yield half, right + left
    else:
        yield half, (right + zeros)*stride
        yield -half, (zeros + left)*stride


def _lift(x, top):
    def poly(ty, domain):
        basis = _basis_attr(info(ty)['basis'])
        return ir.Type.parse(f'!rns.poly<ctx=@ctx0, basis={basis}, domain={domain}>')

    parts = ir.Operation.create('rns.ct_unpack', operands=[x], results=[poly(x.type, 'ntt')]*2).results
    lifted = []
    for part in parts:
        for op, ty, domain in (('intt', x.type, 'coeff'), ('mod_raise', top, 'coeff'), ('ntt', top, 'ntt')):
            part = ir.Operation.create('rns.'+op, operands=[part], results=[poly(ty, domain)]).result
        lifted.append(part)
    return ir.Operation.create('rns.ct_pack', operands=lifted, results=[top]).result


def _plaintext(ty, slots, ctx, sources):
    from ._native_encoding import encode_coeffs
    port = info(ty)
    coeff = encode_coeffs(slots, port['scale'], ctx.N)
    require(2*max(map(abs, coeff)) < math.prod(port['basis']), 'bootstrap plaintext exceeds centered capacity')
    data = b''.join(struct.pack(f'<{ctx.N}Q', *ntt([v % q for v in coeff], q)) for q in port['basis'])
    h = sha256(data).hexdigest()
    name = 'planner_pt_' + h
    require(sources.setdefault(name, data) == data, 'generated bootstrap pt_id collision')
    fields = {'pt_id': attr(name), 'sha256': attr(h), 'byte_len': attr(len(data))}
    return ir.Operation.create('rns.pt_ref', results=[ty], attributes=fields).result
