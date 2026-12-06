"""Immutable declarative nonlinear recipes; no callbacks run during expansion."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from types import MappingProxyType
import math

from ..cache import canonical_json


def digest(obj):
    return sha256(canonical_json(obj)).hexdigest()


@dataclass(frozen=True)
class RecipeStep:
    op: str
    inputs: tuple[int, ...]  # 0 is the recipe input; step outputs start at 1.
    data: tuple = ()


@dataclass(frozen=True)
class Recipe:
    fn: str
    profile: str
    domain: tuple[float, float]
    approx_error: float
    steps: tuple[RecipeStep, ...]
    evidence: str
    params: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if (not isinstance(self.fn, str) or self.fn not in ('hefra.relu@1', 'hefra.silu@1', 'hefra.gelu@1')
                or not isinstance(self.profile, str) or not self.profile
                or type(self.domain) is not tuple or len(self.domain) != 2
                or not all(type(x) in (int, float) and math.isfinite(x) for x in self.domain)
                or self.domain[0] > self.domain[1] or not math.isfinite(self.approx_error)
                or self.approx_error < 0 or not isinstance(self.evidence, str) or not self.evidence
                or type(self.steps) is not tuple or not self.steps or type(self.params) is not tuple):
            raise ValueError('invalid nonlinear recipe')
        keys = set()
        for key, param in self.params:
            if not isinstance(key, str) or key in keys or type(param) not in (int, float) or not math.isfinite(param):
                raise ValueError('invalid immutable recipe parameter')
            keys.add(key)
        for i, step in enumerate(self.steps, 1):
            if type(step) is not RecipeStep or type(step.inputs) is not tuple or type(step.data) is not tuple:
                raise ValueError('invalid immutable recipe step')
            arity = {'poly_eval': 1, 'add': 2, 'sub': 2, 'mul': 2, 'neg': 1, 'square': 1}.get(step.op)
            if arity != len(step.inputs) or any(type(x) is not int or not 0 <= x < i for x in step.inputs):
                raise ValueError('recipe must be an isolated, pure SSA graph')
            if step.op == 'poly_eval':
                if (len(step.data) != 2 or step.data[0] not in ('monomial', 'chebyshev')
                        or type(step.data[1]) is not tuple or not step.data[1]
                        or not all(type(x) in (int, float) and math.isfinite(x) for x in step.data[1])):
                    raise ValueError('invalid recipe coefficients')
            elif step.data:
                raise ValueError('unexpected recipe step data')

    def fingerprint(self):
        return dict(recipe_id=f'{self.fn}:{self.profile}', recipe_sha256=digest(asdict(self)),
                    coefficients_sha256=digest([s.data for s in self.steps]),
                    template_sha256=digest([asdict(s) for s in self.steps]),
                    evidence_sha256=digest(self.evidence))


class RecipeRegistry:
    def __init__(self, recipes=()):
        entries = {}
        for r in recipes:
            key = (r.fn, r.profile, canonical_json(dict(r.params)))
            if key in entries and entries[key] != r:
                raise ValueError(f'conflicting nonlinear recipe: {key[:2]}')
            entries[key] = r
        self._entries = MappingProxyType(entries)

    def resolve(self, fn, profile, params=None, domain=None):
        if type(fn) is not str or type(profile) is not str or (params is not None and type(params) is not dict):
            raise ValueError('invalid nonlinear recipe selector')
        try:
            r = self._entries[fn, profile, canonical_json({} if params is None else params)]
        except KeyError:
            raise ValueError(f'unregistered nonlinear recipe: {fn} / {profile}') from None
        if domain is not None and tuple(domain) != r.domain:
            raise ValueError('nonlinear domain conflicts with registered recipe')
        return r


DEFAULT_RECIPES = RecipeRegistry((
    Recipe('hefra.relu@1', 'hefra.relu.composite@1', (-1., 1.), .125,
           (RecipeStep('poly_eval', (0,), ('monomial', (0., .5))),
            RecipeStep('poly_eval', (0,), ('monomial', (0., 0., .5))),
            RecipeStep('add', (1, 2))), 'max (|x|-x²)/2 = 1/8'),
    Recipe('hefra.relu@1', 'hefra.relu.positive@1', (.125, 1.), 0.,
           (RecipeStep('poly_eval', (0,), ('monomial', (0., 1.))),), 'ReLU equals identity on the positive half-line'),
    Recipe('hefra.silu@1', 'hefra.silu.quadratic@1', (-1., 1.), .021,
           (RecipeStep('poly_eval', (0,), ('monomial', (0., .5, .25))),),
           '0 <= t-tanh(t) <= t³/3 for t >= 0; error <= 1/48'),
    Recipe('hefra.gelu@1', 'hefra.gelu.quadratic@1', (-1., 1.), .067,
           (RecipeStep('poly_eval', (0,), ('monomial', (0., .5, .4))),),
           'bound the Gaussian integral using 1-u²/2 <= exp(-u²/2) <= 1'),
))
