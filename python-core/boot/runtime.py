"""Native public-key-only executor. Key generation is a separate client operation."""
from collections import OrderedDict
from dataclasses import dataclass

from ..runtime_bridge import RuntimeFheEngine, _Op
from .bootstrap import BootstrapKeys, build_program


@dataclass(frozen=True)
class _BottomCoeffs:
    owner: object
    limb: object


class _PublicEvaluator(RuntimeFheEngine):
    """Borrow native arithmetic/allocator, *not* the client's keygen state.

    _keys is lookup-only, including on a miss. The client owns the runtime
    lifetime; keep its context open until the returned ciphertext is consumed.
    """
    def __init__(self, client, rows):
        for field in ('N', 'slots', 'depth', 'spec', 'backend', '_rt', '_owner',
                      '_top', '_P', '_ord', '_divisors', 'input_scale'):
            setattr(self, field, getattr(client, field))
        self.basis_at_level = self.spec.basis_at_level
        self.rows = rows
        self._pt_cache = OrderedDict()
        self._galois = {}
        self.rotation_steps = set()
        self.rotation_count = self.plaintext_count = 0

    def close(self):
        self.rows.clear()
        self._pt_cache.clear()

    def _keys(self, basis, ext, groups, g):
        return self.rows[basis, g]

    def intt_components(self, ct):
        self._validate(ct)
        if ct.basis != self.basis_at_level[0] or len(ct.components) != 2:
            raise ValueError('expected two B_0 components')
        return tuple(_BottomCoeffs(self._owner, self._poly(_Op.INTT, ct.basis, x)[0]) for x in ct.components)

    def raise_poly(self, p, basis):
        if not isinstance(p, _BottomCoeffs) or p.owner is not self._owner or basis != self._top:
            raise ValueError('wrong source or target for centered lift')
        rt = self._rt
        out = []
        for i, (rank, local) in enumerate(zip(rt.ranks, self.shards(basis), strict=True)):
            if not local:
                out.append(None)
                continue
            src = p.limb
            # MOD_UP's native indexed Garner kernel reads precisely source limb 0.
            # Include q0 temporarily on non-owners; no host CRT or SK operation.
            work = local
            if i:
                work = (basis[0],) + local
                src = rt.alloc(rank, rt.limb)
                rt.copy(src, p.limb)
            coeff = rt.kernel(_Op.MOD_UP, rank, work, src, count=1, indices=(0,))
            out.append(coeff.view(rt.limb, len(local)*rt.limb) if i else coeff)
        return tuple(out)

    def pack_ntt(self, parts, original):
        return self._ct((self._poly(_Op.NTT, self._top, p) for p in parts), self.depth, original.scale)

    def apply(self, name, xs, attrs):
        if name == 'rotate':
            return self.rotate(xs[0], attrs['step'])
        if name == 'mod_drop':
            return self.mod_drop(xs[0], self.depth-attrs['target_level'])
        if name in ('mul_plain', 'add_plain'):
            x, (values, scale) = xs
            return self.mul_plain(x, values, scale=scale) if name == 'mul_plain' else self.add_plain(x, values)
        if name == 'square':
            return self.tensor_product(xs[0], xs[0])
        fn = {'mul': self.tensor_product, 'add': self.add, 'sub': self.sub, 'conjugate': self.conjugate,
              'rescale_next': self.rescale, 'relin': self.relin}[name]
        return fn(*xs)


def runtime_boot_keys(client, profile, *, post_relin_levels=()):
    """Client-side EVK provisioning, including optional downstream products."""
    p = build_program(client.N, client.spec.basis_at_level, profile)
    rows = {}
    ranks = client._rt.ranks
    required = set()
    for level in post_relin_levels:
        if type(level) is not int or not 1 <= level <= p.returns[0].type.level:
            raise ValueError('invalid post-bootstrap relin level')
        required.add((level, 0))
    for op in p.ops:
        if op.name not in ('fhe.relin', 'fhe.rotate', 'fhe.conjugate'):
            continue
        g = (pow(5, op.attrs['step'], 2*client.N) if op.name == 'fhe.rotate' else
             2*client.N-1 if op.name == 'fhe.conjugate' else 0)
        required.add((op.operands[0].type.level, g))
    for level, g in sorted(required):
        basis = client.spec.basis_at_level[level]
        active = client._active(basis)
        groups = tuple(tuple(d for d in active if d[0] % len(ranks) == i) for i in range(len(ranks)))
        rows[basis, g] = client._keys(basis, basis+client._P, groups, g)
    return BootstrapKeys(profile, _PublicEvaluator(client, rows))
