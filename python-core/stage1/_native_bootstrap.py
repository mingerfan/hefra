"""Closed, test-only full-slot CKKS refresh recipe, expanded on native MLIR.

A private typed call freezes the boundary during outer planning. No client
callback, user-supplied decomposition or `verified` attribute is accepted.
At conversion the compiler regenerates the body, lowers ordinary FHE ops with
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
from ._native_data import positive, require
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type, unpack
from ._native_ntt import ntt
from .nonlinear import DEFAULT_RECIPES, digest


BOOTSTRAP_RECIPE = 'hefra.bootstrap@1:complex_taylor'
_PROFILE = 'hefra.bootstrap_profile_sha256'
_TARGET = 'hefra.bootstrap_target'
_COEFFICIENTS = tuple(1j**k / math.factorial(k) for k in range(11))


@lru_cache(maxsize=2)
def _roots(n):
    return tuple(cmath.exp(1j*math.pi*k/n) for k in range(2*n))


@dataclass(frozen=True)
class BootstrapProfile:
    """Opt-in B4 reference circuit, not a production security or error claim."""
    slots: int
    evalmod_degree: int = 10
    double_angle: int | None = None
    max_abs_input: float = 1.

    def __post_init__(self):
        require(type(self.slots) is int and self.slots in (4, 8), 'bootstrap requires 4 or 8 full slots')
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
        return 2 + self.evalmod_degree + self.double_angle

    def fingerprint(self):
        # Include the actual binary64 twiddles (libm can differ across hosts).
        values = _COEFFICIENTS + _roots(2*self.slots)
        return dict(recipe_id=BOOTSTRAP_RECIPE, recipe_sha256=digest([BOOTSTRAP_RECIPE, asdict(self)]),
                    coefficients_sha256=digest([(z.real.hex(), z.imag.hex()) for z in values]),
                    template_sha256=digest('pow5-diagonals/exp-horner/square/imag/pt-u64-v1'),
                    evidence_sha256=digest('test-only-ternary; no numerical certificate'))

    def check(self, ctx, port, target):
        require(ctx.security_profile == 'test-only-ternary' and ctx.N == 2*self.slots,
                'bootstrap reference profile requires test-only-ternary and full packing')
        levels = ctx.basis_at_level
        require(ctx.catalog == 'single' and len(levels[0]) == 1,
                'UNSAT: bootstrap needs a nested single-prime catalog')
        require(type(target) is int and 1 <= target <= len(levels)-1-self.depth,
                'UNSAT: bootstrap target_level exceeds available working depth')
        require(ctx.ordered_P and math.prod(ctx.ordered_P) > max(map(math.prod, ctx.digit_partition)),
                'UNSAT: bootstrap requires auxiliary P larger than each key-switch digit')
        require(port.get('kind') in ('fhe.ct', 'rns.ct') and port['ctx'] == 'ctx0' and port['ncomp'] == 2 and
                (port.get('level') == 0 if port['kind'] == 'fhe.ct' else
                 port['domain'] == 'ntt' and tuple(port['basis']) == levels[0]),
                'bootstrap requires a two-component level 0 ciphertext')
        scale = positive(port['scale'])
        require(scale <= levels[0][0]/256, 'UNSAT: insufficient bootstrap input headroom')
        # Narrow reference parameters: the tiny C2S weights lose precision at
        # low scales, and repeated squaring amplifies even small scale drift.
        require(levels[0][0].bit_length() == 58 and abs(math.log2(scale)-49) <= .01 and
                all(abs(math.log2(b[-1])-49) < 1e-6 for b in levels[1:]),
                'UNSAT: bootstrap reference needs a 58-bit bottom, 49-bit drops and working scale')


@dataclass(frozen=True)
class BootstrapSite:
    profile: BootstrapProfile
    target: int

    @classmethod
    def from_declaration(cls, attrs, profile):
        if _PROFILE not in attrs:
            return None
        require(type(profile) is BootstrapProfile and
                set(attrs) == {'sym_name', 'sym_visibility', 'function_type', _PROFILE, _TARGET} and
                unpack(attrs['sym_visibility']) == 'private' and unpack(attrs[_PROFILE]) == digest(profile.fingerprint()),
                'unverified bootstrap declaration or profile mismatch')
        return cls(profile, unpack(attrs[_TARGET]))

    def emit(self, fn, symbol, x, ctx, numeric):
        result = self.result_type(x.type, ctx, numeric)
        sig = ir.FunctionType.get([x.type], [result])
        fields = {'sym_name': attr(symbol), 'sym_visibility': attr('private'), 'function_type': ir.TypeAttr.get(sig),
                  _PROFILE: attr(digest(self.profile.fingerprint())), _TARGET: attr(self.target)}
        ir.Operation.create('func.func', regions=1, attributes=fields, ip=ir.InsertionPoint(fn))
        return ir.Operation.create('func.call', operands=[x], results=[result],
                                   attributes={'callee': ir.FlatSymbolRefAttr.get(symbol)}).result

    def result_type(self, ty, ctx, numeric):
        # Infer the boundary from the same native arithmetic used to lower it,
        # not a guessed steady scale or an independent depth/scale simulator.
        module, _ = _body(self, ctx, numeric, info(ty) or {})
        block = module.body.operations[0].regions[0].blocks[0]
        return block.operations[-1].operands[0].type

    def inline(self, op, ctx, numeric, sources):
        require(sources is not None and len(op.operands) == len(op.results) == 1,
                'bootstrap lowering requires one ciphertext and a plaintext source table')
        x = op.operands[0]
        module, literals = _body(self, ctx, numeric, info(x.type) or {})
        passmanager.PassManager.parse('builtin.module(hefra-convert-fhe-to-rns)').run(module.operation)
        block = module.body.operations[0].regions[0].blocks[0]
        *body, ret = [v.operation for v in block.operations]
        y, = ret.operands
        require(y.type == op.result.type, 'bootstrap converted output type mismatch')
        with ir.InsertionPoint(op):
            top, *pts = block.arguments
            top.replace_all_uses_with(_lift(x, top.type))
            for arg, slots in zip(pts, literals, strict=True):
                arg.replace_all_uses_with(_plaintext(arg.type, slots, ctx, sources))
        ret.erase()
        for inst in body:
            inst.move_before(op)
        op.result.replace_all_uses_with(y)
        op.erase()


def _body(site, ctx, numeric, port):
    """Build an isolated FHE function (raised CT, public PTs...) -> CT."""
    from ._native_analysis import _hard_gate
    from ._native_plan import _Plan
    bp = site.profile
    bp.check(ctx, port, site.target)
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
        require(math.log2(scale) >= numeric.b_min, 'UNSAT: bootstrap plaintext scale below b_min')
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

    roots = _roots(ctx.N)
    matrix = [[roots[(pow(5, i, 2*ctx.N)*j) % len(roots)] for j in range(bp.slots)] for i in range(bp.slots)]
    scale, q0 = port['scale'], ctx.basis_at_level[0][0]
    pre = scale*(2*math.pi/(1 << bp.double_angle))/(2*bp.slots*q0)
    post = q0/(4j*math.pi*scale)
    with ir.InsertionPoint(block):
        # E*/S unpacks real and imaginary halves. Both need reduction even
        # for real user slots. The two inverse transforms share all rotations.
        shared = rotations(block.arguments[0])
        channels = []
        for unit in (1, 1j):
            z = transform(shared, lambda i, j: (unit*matrix[j][i]).conjugate()*pre)
            t = plan.emit('add', [z, plan.emit('conjugate', [z])])
            reduced = evalmod(t)
            channels.append(transform(rotations(reduced), lambda i, j: unit*matrix[i][j]*post))
        result = plan.emit('add', channels)
        require(info(result.type)['level'] == top-bp.depth, 'bootstrap recipe depth mismatch')
        result = plan.to_level(result, site.target)
        ir.Operation.create('func.return', operands=[result])
    fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([v.type for v in block.arguments], [result.type]))
    # Verify every internal scale and transition, not just the signature.
    _hard_gate(module, ctx, numeric, DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
    return module, [slots for _, slots in literals]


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
    from ._native_analysis import _small_coeffs
    port = info(ty)
    coeff = _small_coeffs(slots, port['scale'], ctx.N)
    require(2*max(map(abs, coeff)) < math.prod(port['basis']), 'bootstrap plaintext exceeds centered capacity')
    data = b''.join(struct.pack(f'<{ctx.N}Q', *ntt([v % q for v in coeff], q)) for q in port['basis'])
    h = sha256(data).hexdigest()
    name = 'planner_pt_' + h
    require(sources.setdefault(name, data) == data, 'generated bootstrap pt_id collision')
    fields = {'pt_id': attr(name), 'sha256': attr(h), 'byte_len': attr(len(data))}
    return ir.Operation.create('rns.pt_ref', results=[ty], attributes=fields).result
