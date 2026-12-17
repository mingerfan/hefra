"""Seeded B4.7.1 slot experiment, not encrypted execution or CIFAR accuracy."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
import math

import numpy as np

if __package__:
    from . import scale_plan as plan
else:
    import scale_plan as plan

# Derived from benchmarks/resnet20_staged/{resnet20_arch,poly_act}.py:
# preserve the untrained fixture and degree-7 budget, not the staged executor.
C = (1/(7*math.pi), .5, 24/(7*math.pi), 0., -80/(21*math.pi), 0., 64/(35*math.pi))
S = plan.SLOTS
REAL_NOISE, IMAG_NOISE = 8.e-6, 7.e-8


def norm(x):
    return float(np.max(np.abs(x), initial=0.))


def normalize(w, gain):
    return gain*w / np.abs(w).sum(axis=tuple(range(1, w.ndim)), keepdims=True)


@dataclass(frozen=True)
class Conv:
    w: np.ndarray
    b: np.ndarray | None
    stride: int

    def chw(self, x):
        k = self.w.shape[-1]
        pad = k//2
        padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(1, 2))
        result = np.einsum('cyxij,ocij->oyx', windows[:, ::self.stride, ::self.stride], self.w)
        return result if self.b is None else result + self.b[:, None, None]

    def slots(self, x, h):
        """Evaluate only nonzero diagonal entries, batched by tap, not by shift.

        Each pair (src, dst) contributes weight * rotate(x, src-dst)[dst].
        At stride 2 the intermediate already has contiguous columns; the
        second map needs only one masked rotation per (channel,row).
        """
        cout, cin, k, _ = self.w.shape
        w = h // self.stride
        y, col = np.indices((w, w)).reshape(2, -1)
        dest = np.arange(cout)[:, None]*h*h + self.stride*y*h + col
        z = np.zeros_like(x)
        for i in range(k):
            for j in range(k):
                r, c = self.stride*y+i-k//2, self.stride*col+j-k//2
                valid = (r >= 0) & (r < h) & (c >= 0) & (c < h)
                src = np.arange(cin)[:, None]*h*h + r[valid]*h + c[valid]
                z[dest[:, valid]] += np.einsum('oi,ip->op', self.w[:, :, i, j], x[src])
        if self.stride == 2:
            dst = np.arange(cout*w*w)
            gathered = np.zeros_like(x)
            gathered[dst] = z[dst + 3*w*(dst//w)]
            z = gathered
        if self.b is not None:
            z[:cout*w*w] += np.repeat(self.b, w*w)
        return z


def seeded_conv(rng, cin, cout, gain, stride=1):
    gamma = rng.uniform(.8, 1.2, cout)
    var = rng.uniform(.7, 1.3, cout)
    mean = rng.uniform(-.02, .02, cout)
    factor = gamma / np.sqrt(var+1.e-5)
    raw = normalize(rng.normal(size=(cout, cin, 3, 3)), gain) / factor[:, None, None, None]
    beta = mean*factor + rng.uniform(-.005, .005, cout)
    w, b = raw*factor[:, None, None, None], beta-factor*mean
    return Conv(w, b, stride)


def weights(seed=20):
    rng = np.random.default_rng(seed)
    layers = {'stem': seeded_conv(rng, 3, 16, .35)}
    for name, cin, cout, _ in plan.blocks():
        stage, index = int(name[1]), int(name[3])
        r = np.random.default_rng(np.random.SeedSequence([seed, stage, index]))
        down = cin != cout
        layers[name+'.conv1'] = seeded_conv(r, cin, cout, .30, 2 if down else 1)
        layers[name+'.conv2'] = seeded_conv(r, cout, cout, .15)
        if down:
            layers[name+'.skip'] = Conv(.5*np.eye(cout, cin)[:, :, None, None], None, 2)
    return layers, normalize(rng.normal(size=(10, 64)), .8), rng.uniform(-.0001, .0001, 10)


def ideal_bounds(model):
    """Sample-independent magnitude proof for real |input| <= 1, not HE errors.

    Use the actual binary64 weights. Bound sums of absolute rows by the
    next float above fsum, and round each rational node upwards. The sign of
    c4+c6*u matters: replacing it by a positive magnitude on the upper side
    loses the domain within a few blocks.
    """
    layers, fc, bias = model
    bounds = {}

    def up(x):
        return math.nextafter(float(x), math.inf)

    def linear(w, b, a):
        gain = max(up(math.fsum(abs(row.ravel()))) for row in w)
        return up(Fraction(gain)*Fraction(a) + Fraction(norm(b) if b is not None else 0.))

    def conv(name, a):
        return linear(layers[name].w, layers[name].b, a)

    def act(name, a):
        # For |x| <= a <= .5 the high term is nonpositive and bounded
        # below by -|c4|a^4 >= -c2*a^2. Both signs fit this envelope.
        plan.check(a <= .5 and C[4]+C[6]/4 < 0 and abs(C[4])/4 <= C[2], 'PS envelope domain')
        bounds[name+'.pre'] = a
        z = Fraction(a)
        bounds[name] = up(Fraction(C[0]) + z/2 + Fraction(C[2])*z*z)
        return bounds[name]

    a = act('stem.act', conv('stem', 1.))
    for name, cin, cout, _ in plan.blocks():
        bounds[name+'.boot1'] = conv(name+'.conv1', a)
        b = act(name+'.act1', bounds[name+'.boot1'])
        bounds[name+'.conv2'] = conv(name+'.conv2', b)
        bounds[name+'.skip'] = conv(name+'.skip', a) if cin != cout else a
        bounds[name+'.boot2'] = up(Fraction(bounds[name+'.conv2']) + Fraction(bounds[name+'.skip']))
        a = act(name+'.act2', bounds[name+'.boot2'])
    bounds['pool'] = a
    bounds['logits'] = linear(fc, bias, a)
    plan.check(max(bounds.values()) <= 1., 'ideal envelope')
    return bounds


def image(seed):
    rng = np.random.default_rng(seed)
    base = rng.uniform(-1, 1, (3, 8, 8)).repeat(4, axis=1).repeat(4, axis=2)
    return .75*base + .25*rng.uniform(-1, 1, (3, 32, 32))


def reference(model, x, *, relu=False):
    """Independent CHW reference: no slots, rotations, PS or simulated noise."""
    layers, fc, bias = model
    out = {}

    def activate(name, z):
        out[name+'.pre'] = z
        y = np.maximum(z, 0.) if relu else np.polynomial.polynomial.polyval(z, C)
        out[name] = y
        return y

    x = activate('stem.act', layers['stem'].chw(x))
    for name, cin, cout, _ in plan.blocks():
        a = layers[name+'.conv1'].chw(x)
        out[name+'.boot1'] = a
        b = layers[name+'.conv2'].chw(activate(name+'.act1', a))
        skip = layers[name+'.skip'].chw(x) if cin != cout else x
        out[name+'.conv2'], out[name+'.skip'] = b, skip
        out[name+'.boot2'] = b + skip
        x = activate(name+'.act2', b+skip)
    out['pool'] = x.mean(axis=(1, 2))
    out['logits'] = fc @ out['pool'] + bias
    return out


def polynomial(x, active):
    u = x*x
    y = (C[1]*x + C[2]*u) + (C[4]+C[6]*u)*(u*u)
    y[:active] += C[0]  # masked add_plain, not a reset of noisy padding
    return y


def sine(x):
    return 32*np.sin(2*math.pi*x/32)/(2*math.pi)


@lru_cache(maxsize=1)
def d30():
    # Independent Chebyshev projection by cosine quadrature. Truncate the
    # expansion of exp(i*pi*K*t/4), not a degree-30 interpolation on 31 nodes.
    return np.polynomial.chebyshev.chebinterpolate(
        lambda t: (32/(4*math.pi))**(1/8)*np.exp(.25j*math.pi*17*t), 95)[:31]


def evalmod(x, carry):
    t = (carry + x/32)/17
    return 2*(np.polynomial.chebyshev.chebval(t, d30())**8).imag


def refresh(x, rng, stats):
    # Stress all H32 carries, NOT a secret-dependent distribution. The input
    # already contains accumulated errors. Only its imaginary part is projected.
    r = x.real
    carry = rng.integers(-16, 17, size=r.size)
    curve = sine(r)
    residual = evalmod(r, carry) - curve
    stats['curvature'] = max(stats['curvature'], norm(curve-r))
    stats['d30_residual'] = max(stats['d30_residual'], norm(residual))
    perturb = rng.uniform(-REAL_NOISE, REAL_NOISE, r.size) + 1j*rng.uniform(-IMAG_NOISE, IMAG_NOISE, r.size)
    return curve + residual + perturb


def boundary(x, count):
    plan.check(x.shape == (S,) and norm(x) <= 1., 'ideal domain')
    plan.check(norm(x[count:]) == 0., 'nonzero ideal tail')


def packed(model, x, ref, *, rng=None):
    layers, fc, bias = model
    values = {}
    stats = dict(curvature=0., d30_residual=0., tail=0., imag=0.)

    def trace(name, z):
        n = ref[name].size
        if rng is None:
            boundary(z, n)
        stats['tail'] = max(stats['tail'], norm(z[n:]))
        stats['imag'] = max(stats['imag'], norm(z.imag))
        values[name] = z
        return z

    def act(name, z):
        trace(name+'.pre', z)
        return trace(name, polynomial(z, ref[name].size))

    def boot(name, z):
        trace(name, z)
        return z if rng is None else refresh(z, rng, stats)

    a = np.zeros(S)
    a[:x.size] = x.ravel()
    a = act('stem.act', layers['stem'].slots(a, 32))
    for name, cin, cout, h in plan.blocks():
        size = h*(2 if cin != cout else 1)
        b = layers[name+'.conv1'].slots(a, size)
        b = act(name+'.act1', boot(name+'.boot1', b))
        b = trace(name+'.conv2', layers[name+'.conv2'].slots(b, h))
        skip = layers[name+'.skip'].slots(a, size) if cin != cout else a
        trace(name+'.skip', skip)
        a = act(name+'.act2', boot(name+'.boot2', b+skip))
    for step in (1, 2, 4, 8, 16, 32):
        a = a + np.roll(a, -step)
    pool = np.zeros_like(a)
    pool[:64] = a[0:4096:64]/64
    trace('pool', pool)
    logits = np.zeros_like(a)
    for d in range(-9, 64):
        rows = np.arange(max(0, -d), min(10, 64-d))
        logits[rows] += fc[rows, rows+d]*pool[rows+d]
    logits[:10] += bias
    trace('logits', logits)
    plan.check(values.keys() == ref.keys(), 'layer coverage')
    return values, stats


def errors(z, ref):
    n = ref.size
    return max(norm(z[:n]-ref.ravel()), norm(z[n:]))


def sample(model, seed, noise_seed):
    x = image(seed)
    ref = reference(model, x)
    relu = reference(model, x, relu=True)
    ideal, checks = packed(model, x, ref)
    oracle = max(errors(z, ref[k]) for k, z in ideal.items())
    plan.check(oracle < 1.e-10 and checks['tail'] == 0., 'packed vs CHW')
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, seed]))
    noisy, stats = packed(model, x, ref, rng=rng)
    layers = {}
    for name, z in noisy.items():
        layers[name] = dict(ideal=norm(ideal[name]), simulated=norm(z), relu=norm(relu[name]),
                            vs_poly=errors(z, ref[name]), vs_relu=errors(z, relu[name]),
                            imag=norm(z.imag), tail=norm(z[ref[name].size:]))
        if name == 'logits':
            for label, target in [('poly', ref[name]), ('relu', relu[name])]:
                layers[name]['relative_'+label] = errors(z, target)/norm(target)
    logits = noisy['logits'][:10]
    top = [int(np.argmax(a.real)) for a in (logits, ref['logits'], relu['logits'])]
    return dict(seed=seed, oracle=oracle, ideal_tail=checks['tail'], top1=top, layers=layers, **stats)


def run(samples=3, weight_seed=20, noise_seed=43):
    plan.check(samples > 0, 'positive sample count required')
    model = weights(weight_seed)
    bounds = ideal_bounds(model)
    rows = [sample(model, i, noise_seed) for i in range(samples)]
    layers = {k: {metric: max(row['layers'][k][metric] for row in rows) for metric in values}
              for k, values in rows[0]['layers'].items()}
    for name, values in layers.items():
        values['bound'] = bounds[name]
        plan.check(values['ideal'] <= bounds[name], f'{name}: ideal envelope exceeded')
    peaks = {k: max(row[k] for row in rows)
             for k in ('oracle', 'curvature', 'd30_residual', 'imag', 'tail', 'ideal_tail')}
    for key, suffix in (('pre', ('.pre',)), ('post', ('.act', '.act1', '.act2')), ('entry', ('.boot1', '.boot2'))):
        points = [v for name, v in layers.items() if name.endswith(suffix)]
        plan.check(len(points) == (18 if key == 'entry' else 19), 'boundary count')
        peaks[key] = {metric: max(row[metric] for row in points) for metric in ('ideal', 'simulated', 'bound')}
    for metric in ('vs_poly', 'vs_relu'):
        peaks[metric] = max(v[metric] for v in layers.values())
    tops = [row['top1'] for row in rows]
    return dict(fixture='synthetic untrained', samples=samples, weight_seed=weight_seed, noise_seed=noise_seed,
                peaks=peaks, logits=layers['logits'], top1_sim_poly_relu=tops,
                agree_poly=sum(a == b for a, b, _ in tops), agree_relu=sum(a == c for a, _, c in tops), layers=layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--weight-seed', type=int, default=20)
    parser.add_argument('--noise-seed', type=int, default=43)
    parser.add_argument('--layers', action='store_true', help='include per-boundary maxima')
    parser.add_argument('--edges', action='store_true', help='include all application edges and private scale classes')
    args = parser.parse_args()
    edges = plan.network()
    report = dict(scale=plan.verify(edges), simulation=run(args.samples, args.weight_seed, args.noise_seed))
    if not args.layers:
        del report['simulation']['layers']
    if args.edges:
        report['edges'] = [dict(name=e.name, op=e.op, inputs=e.inputs, q=e.q, level=plan.PREFIX.index(e.q),
                                bits=plan.bits(e.scale), pt_bits=None if e.pt is None else plan.bits(e.pt)) for e in edges]
        report['refresh'] = [(op, q, plan.bits(s), None if p is None else plan.bits(p))
                             for op, q, s, p in plan.refresh_path()]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
