"""Opt-in, registered v3 selectors. No Poseidon or GPU needed to compile a model."""
import json
from math import isfinite
from struct import pack

from hefra.stage2 import SyncHostFunction


def _require(condition, message):
    if not condition:
        raise ValueError(f'Poseidon: {message}')


def _validate(call, target, op, params):
    _require(target.backend == 'cuda' and target.width == 4 and len(target.devices) == 1,
             'expected single-device CUDA and canonical_u32_le')
    n = call.ring_degree
    _require(n in (4096, 8192, 16384, 32768, 65536), 'unsupported ring degree')
    inputs, outputs = call.inputs, call.outputs
    _require(inputs and outputs and type(params) is dict, 'expected ports and static parameters')
    first = inputs[0]
    basis = tuple(first['basis'])
    _require(1 <= len(basis) <= 64 and len(set(basis)) == len(basis) and
             all(2 < q < 2**32 and q % (2*n) == 1 for q in basis), 'unsupported Q')
    for index, port in enumerate((*inputs, *outputs)):
        expected = basis[:-2] if op == 'relin_x2' and index >= len(inputs) else basis
        _require(port['domain'] == 'ntt' and tuple(port['basis']) == expected and port['ctx'] == first['ctx']
                 and isfinite(port['scale']) and port['scale'] > 0, 'incompatible NTT port')
        if op == 'multiply_plain_pair' and len(inputs) == 3 and index == 2:
            _require(port['kind'] == 'rns.pt', 'expected shared plaintext')
        else:
            _require(port['kind'] == 'rns.ct' and port['ncomp'] in (2, 3)
                     and port['keyset'] == first['keyset'], 'expected same-key ciphertexts')
    if op == 'add_pair':
        _require(not params and len(inputs) == 4 and len(outputs) == 2 and
                 inputs[0] == inputs[1] == outputs[0] and inputs[2] == inputs[3] == outputs[1],
                 'expected (a, b, c, d) -> (a+b, c+d) with identical types per pair')
    elif op == 'relin_x2':
        # One division by the rounded product, NOT two sequential divisions.
        _require(not params and len(basis) >= 3 and len(inputs) == len(outputs) == 1 and
                 first['ncomp'] == 3 and outputs[0]['ncomp'] == 2 and
                 outputs[0]['scale'] == first['scale'] / float(basis[-1] * basis[-2]),
                 'expected fused CT3(Q) -> CT2(Q[:-2]) with exact binary64 scale')
    elif op == 'multiply_plain_pair':
        def product(src):
            scale = src['scale'] * inputs[2]['scale']
            return dict(src, scale=scale, scale_bits=int.from_bytes(pack('>d', scale), 'big'))

        _require(not params and len(inputs) == 3 and len(outputs) == 2 and
                 all(out == product(src) for src, out in zip(inputs[:2], outputs)),
                 'expected two CT products with one PT')
    else:
        _require(len(basis) >= 3 and all(p['ncomp'] == 2 for p in inputs), 'expected C2 and HYBRID Q')
        if op == 'rotate':
            _require(len(inputs) == 1 and params.keys() == {'step'}, 'expected one CT and step')
            steps = [params['step']]
        else:
            _require(len(inputs) <= 8 and params.keys() == {'steps'}, 'expected 1..8 CTs and steps')
            steps = params['steps']
        _require(type(steps) in (list, tuple) and steps and len(steps) * len(inputs) <= 256 and
                 all(type(s) is int and 0 < abs(s) < n//2 for s in steps), 'invalid signed rotation steps')
        _require(tuple(outputs) == tuple(src for src in inputs for _ in steps),
                 'expected one same-type output per (source, step) in source-major order')


class _Operation:
    def __init__(self, name):
        self.name = name

    def supports(self, call, target):
        """Check one site's static signature, not deployment or key availability."""
        try:
            _validate(call, target, self.name, call.params)
        except ValueError:
            return False
        return True

    def select(self, call, target):
        _validate(call, target, self.name, call.params)
        return SyncHostFunction.ports(symbol='ext_poseidon_' + self.name)


add_pair = _Operation('add_pair')
multiply_plain_pair = _Operation('multiply_plain_pair')
rotate = _Operation('rotate')
hoisted_batch = _Operation('hoisted_batch')
relin_x2 = _Operation('relin_x2')


def engine_request(requirements, context, *, relin_p=None):
    """Extract the shared input Q and private key profiles to provision.

    Fused relinearization has a separate engine; relin_p can select a different
    private special basis. It must be reviewed alongside the application profile.

    Return None if no Poseidon site was selected. The logical keyset locates the
    client's actual secret polynomial; it is NOT proof of cryptographic identity.
    Only the private key request is deduplicated, never the ordered output ports.
    """
    symbols = {'ext_poseidon_' + op.name: op for op in (add_pair, multiply_plain_pair, rotate, hoisted_batch, relin_x2)}
    sites = [s for s in requirements['external_calls'] if s.get('symbol') in symbols]
    if not sites:
        return None
    _require(requirements['version'] == 1 and requirements['context_id'] == context.context_id
             and requirements['backend'] == 'cuda' and requirements['word_bytes'] == 4
             and len(requirements['devices']) == 1, 'incompatible provisioning request')
    first = sites[0]['inputs'][0]
    q, keyset = tuple(first['basis']), first['keyset']
    steps = {}
    for site in sites:
        _require(site['abi'] == 3 and not site['image_sha256'] and site['context_id'] == context.context_id
                 and site['ring_degree'] == context.N and tuple(site['inputs'][0]['basis']) == q
                 and site['inputs'][0]['keyset'] == keyset, 'expected one registered engine profile')
        op = symbols[site['symbol']]
        params = json.loads(bytes.fromhex(site['params_hex']))
        if op is rotate or op is hoisted_batch:
            for step in ([params['step']] if op is rotate else params['steps']):
                steps.setdefault(step % (context.N // 2), step)
    p = tuple(context.ordered_P) if steps else ()
    _require(q in context.basis_at_level and (not steps or 2 <= len(p) <= 32 and len(p) < len(q)),
             'expected a catalogue Q and an appropriate HYBRID P for rotations')
    result = dict(context_id=context.context_id, keyset=keyset, degree=context.N, q=q, p=p, steps=tuple(steps.values()))
    if any(symbols[s['symbol']] is relin_x2 for s in sites):
        rp = tuple(context.ordered_P if relin_p is None else relin_p)
        _require(2 <= len(rp) <= 32 and len(rp) < len(q) and not set(q).intersection(rp)
                 and len(set(rp)) == len(rp) and all(type(v) is int and 2 < v < 2**32 and
                 v % (2*context.N) == 1 for v in rp), 'invalid private relinearization basis')
        result['relin_p'] = rp  # prepare and the service also check primality
    return result
