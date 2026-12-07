"""Public primitive adapter for the independent big-integer oracle."""
from dataclasses import dataclass, replace

from . import ckks, rns_math as rns


@dataclass(frozen=True)
class PublicEvaluator:
    ctx: object
    relin: ckks.EvaluationKey
    rotations: dict
    conj: ckks.EvaluationKey

    @property
    def basis_at_level(self):
        return self.ctx.basis_at_level

    @property
    def N(self):
        return self.ctx.N

    def intt_components(self, ct):
        if ct.ctx != self.ctx:
            raise ValueError('wrong context')
        return tuple(rns.intt(p) for p in ct.components)

    def raise_poly(self, p, basis):
        if p.ctx != self.ctx or p.basis != self.basis_at_level[0] or basis != self.basis_at_level[-1]:
            raise ValueError('invalid mod_raise bases or context')
        return rns.Poly.from_coeffs(rns.centered_crt(p, p.basis), basis, self.ctx)

    def pack_ntt(self, parts, original):
        return replace(original, components=tuple(rns.ntt(p) for p in parts))

    def apply(self, name, xs, attrs):
        x = xs[0]
        if name == 'rotate':
            k = attrs['step']
            return ckks.rotate(x, k, self.rotations[k])
        if name == 'mod_drop':
            return ckks.mod_drop(x, self.basis_at_level[attrs['target_level']])
        if name in ('add_plain', 'mul_plain'):
            v, scale = xs[1]
            pt = ckks.encode_pt(v, x.basis, scale, ctx=self.ctx)
            if name == 'mul_plain':
                return ckks.mul_plain(x, pt, scale)
            assert x.scale == scale
            return replace(x, components=(rns.poly_add(x.components[0], pt), *x.components[1:]))
        if name == 'square':
            return ckks.mul(x, x)
        if name == 'relin':
            return ckks.relin(x, self.relin)
        if name == 'conjugate':
            return ckks.conjugate(x, self.conj)
        return {'mul': ckks.mul, 'add': ckks.add, 'sub': ckks.sub, 'rescale_next': ckks.rescale_next}[name](*xs)
