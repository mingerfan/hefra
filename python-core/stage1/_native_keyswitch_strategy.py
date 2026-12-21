"""Finite, whole-graph KeySwitch choices, proposed by isolated native passes."""
from dataclasses import dataclass
from math import log2, prod
import re

from ..mlir import ir, passmanager
from ._native_bootstrap_strategy import _PASS
from ._native_c2s import PREFIX
from ._native_data import Stage1Error, feasible, require
from ._native_keyswitch_scheme import variant
from ._native_mlir import attr, unpack

FIXED = 'hefra-ks-fixed'
_PROBLEM = 'hefra.keyswitch_problem'
_CHOICE = 'hefra.keyswitch_choice'


def check_strategy(text, allow_research):
    match = type(text) is str and _PASS.fullmatch(text)
    require(match, 'expected one registered KeySwitch strategy pass with scalar options')
    if match[1] == FIXED:
        require(text == FIXED, 'fixed KeySwitch has no options')
    else:
        require(allow_research is True, 'experimental KeySwitch strategy requires research opt-in')
        if match[1] == 'hefra-ks-uniform':
            fields = text.partition('{')[2].removesuffix('}').split()
            params = dict(field.split('=') for field in fields)
            require(len(fields) == 2 and params.keys() == {'p-count', 'digit-width'} and
                    all(re.fullmatch(r'[1-9][0-9]{0,8}', v) for v in params.values()),
                    'expected hefra-ks-uniform{p-count=N digit-width=W}')
            return int(params['p-count']), int(params['digit-width'])


def candidates(passes, storage, allow_research):
    require(passes is None or type(passes) in (list, tuple) and passes, 'expected an ordered keyswitch_passes list')
    normalized = []
    for text in passes or ():
        uniform = check_strategy(text, allow_research)
        if uniform:
            count, width = uniform
            text = f'hefra-ks-uniform{{p-count={count} digit-width={width}}}'
        normalized.append(text)
    passes = tuple(normalized)
    require(len(set(passes)) == len(passes), 'duplicate KeySwitch strategy')
    if storage is None:
        storage = 'compact' if passes else 'full'
    require(storage in ('full', 'compact'), 'expected full or compact EVK storage')
    require(storage == 'compact' or all(s == FIXED for s in passes),
            'experimental KeySwitch requires compact EVK storage')
    return passes, storage


@dataclass(frozen=True)
class Selection:
    strategy: str
    implementation_sha256: str
    # Parallel to the requests. Width zero denotes the original partition,
    # including non-contiguous and non-uniform rows, with the original P.
    choices: tuple[tuple[int, int], ...]

    def validate(self, fixed, allow_research, *, include_lift=False):
        uniform = check_strategy(self.strategy, allow_research)
        require(type(self.implementation_sha256) is str and re.fullmatch('[0-9a-f]{64}', self.implementation_sha256),
                'invalid KeySwitch implementation fingerprint')
        for pair in self.choices:
            # The pinned entrance is the only exception to fixed-on-ordinary-sites.
            # Replay checks the association with each concrete requirement below.
            require((not uniform or pair == uniform) and (self.strategy != FIXED or pair == (len(fixed.ordered_P), 0)
                    or include_lift and pair == (2, 2)),
                    'KeySwitch strategy and selected scheme disagree')


def _options(fixed, work, pinned):
    """Integer feasibility, not a rounded bit-length or an inferred level."""
    q, p = fixed.storage_Q, fixed.ordered_P
    options = []

    def add(count, width, active, maximum, modulus):
        options.append(dict(p_count=count, digit_width=width, digits=len(active), active_digit_ids=tuple(active),
                            margin_millibits=round(1000*(log2(modulus)-log2(maximum)))))

    active = fixed.active(work)
    add(len(p), 0, active, max(map(prod, active.values())), prod(p))
    if not pinned:
        for width in range(1, len(q)+1):
            rows = tuple(q[i:i+width] for i in range(0, len(q), width))
            active = {i: a for i, row in enumerate(rows) if (a := tuple(v for v in row if v in work))}
            maximum = max(map(prod, active.values()))
            modulus = 1
            for count, prime in enumerate(p, 1):
                modulus *= prime
                if modulus > maximum and not (count == len(p) and rows == fixed.digit_partition):
                    add(count, width, active, maximum, modulus)
    return options


def check_site(strategy, req, pair, fixed):
    default = (len(fixed.ordered_P), 0)
    if req.kind == 'cross':
        require(pair == ((2, 2) if req.source_keyset == 'ks0' else default), 'invalid pinned SSE scheme')
    elif strategy == FIXED or (req.scope or '').startswith(PREFIX):
        require(pair == default, 'KeySwitch strategy and selected scheme disagree')


def _problem(n, fixed, requests, fixed_only, multiplicity=None):
    # Share immutable arrays across repeated levels. A native pass gets no
    # application handles, raw buffers, or writable candidate state.
    rows, choices, cache = [], [], {}
    # Present the cost pass with dynamic work, without changing the static
    # disk table. Every instance has private decomposition coordinates, but
    # its EVK key is shared. These sites have one pinned legal option.
    sources = {}
    base = max((r.source_value_id for r in requests), default=-1)+1
    for r in requests:
        enter = r.kind == 'cross' and r.source_keyset == 'ks0'
        region = (r.scope or '').startswith(PREFIX)
        key = r.working_basis, fixed_only or region or r.contract_id is not None or r.kind == 'cross', enter
        if key not in cache:
            if enter:
                opts = _options(variant(fixed, 2, 2), r.working_basis, True)
                opts[0]['digit_width'] = 2
            else:
                opts = _options(fixed, *key[:2])
            cache[key] = attr(opts), tuple((o['p_count'], o['digit_width']) for o in opts)
        options, pairs = cache[key]
        choices.append(pairs)
        name = f'{r.source_keyset}.cross.{r.destination_keyset}' if r.kind == 'cross' else fixed.bind(r).evk_id
        executions = (multiplicity or {}).get(r.scope, 1) if region else 1
        for instance in range(executions):
            source = r.source_value_id
            if region:
                source = sources.setdefault((r.scope, instance, source), base+len(sources))
            rows.append(ir.DictAttr.get(dict(site_id=attr(len(rows)), source_value_id=attr(source),
                                             kind=attr(r.kind), key=attr(name),
                                             q_count=attr(len(r.working_basis)), options=options)))
    return ir.DictAttr.get(dict(version=attr(1), N=attr(n), sites=ir.ArrayAttr.get(rows))), choices


def _run(text, problem):
    module = ir.Module.create()
    module.operation.attributes[_PROBLEM] = problem
    try:
        passmanager.PassManager.parse(f'builtin.module({text})').run(module.operation)
        module.operation.verify()
    except Exception as exc:
        raise Stage1Error(f'KeySwitch strategy {text} failed: {exc}') from exc
    attrs = module.operation.attributes
    require(not len(module.body.arguments) and not list(module.body.operations) and
            set(attrs) == {_PROBLEM, _CHOICE} and attrs[_PROBLEM] == problem,
            'KeySwitch strategy changed the problem or did not publish a choice')
    answer = attrs[_CHOICE]
    require(isinstance(answer, ir.DictAttr) and len(answer) == 2 and 'version' in answer and 'indices' in answer
            and answer['version'] == attr(1) and isinstance(answer['indices'], ir.ArrayAttr), 'invalid KeySwitch choice')
    indices = unpack(answer['indices'])
    require(all(type(i) is int for i in indices) and attr(indices) == answer['indices'], 'expected i64 KeySwitch choices')
    return indices


def select(n, fixed, requests, passes, implementation, *, multiplicity=None):
    problem, options = _problem(n, fixed, requests, all(p == FIXED for p in passes), multiplicity)
    for text in passes:
        indices = _run(text, problem)
        if not indices:  # The only permitted fallback signal.
            continue
        require(len(indices) == len(problem['sites']), 'invalid KeySwitch strategy option index or count')
        selected, pos = [], 0
        for req, row in zip(requests, options, strict=True):
            count = (multiplicity or {}).get(req.scope, 1)
            i = indices[pos]
            require(0 <= i < len(row) and indices[pos:pos+count] == [i]*count,
                    'invalid KeySwitch strategy option index or count')
            selected.append(row[i])
            pos += count
        require(pos == len(indices), 'invalid KeySwitch strategy option count')
        return Selection(text, implementation, tuple(selected))
    feasible(False, 'no feasible KeySwitch strategy: ' + ', '.join(passes))


def scheme_table(fixed, selection):
    return [dict(scheme_id=variant(fixed, p, w).scheme_id, p_count=p, digit_width=w)
            for p, w in sorted(set(selection.choices))]
