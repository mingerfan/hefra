"""Stable names for the values of a verified Stage 1 RNS program.

Placement files key their ``[placements.<name>]`` entries by these names, and
Stage 2 rejects a name it cannot resolve instead of ignoring it. The names are
a function of the verified ``.s1`` bytecode alone, so the same artifact always
yields the same names. All are TOML bare keys.

- interface inputs: the names recorded in ``interface.input_names`` (e.g. ``x``).
  A recorded name is never given to another input. One that repeats, is not a
  bare key or looks like the names below gets ``arg<i>``, or ``arg<i>_<n>`` if
  that is a recorded name itself;
- the k-th operation of the host function (0-based, in program order):
  ``v<k>`` for its first result and ``v<k>_<r>`` for result ``r > 0``;
- function results: ``out<i>``, an alias of the value returned at position i.
"""
import re

from ..mlir import inspect_type
from ._native_mlir import _block, _host
from ._native_math import require

_GENERATED = re.compile(r'(v[0-9]+(_[0-9]+)?|out[0-9]+)')
_BARE = re.compile(r'[A-Za-z0-9_-]+')


def _port(ty):
    try:
        info = inspect_type(ty) or {}
    except Exception:  # non-RNS helper types (index, tensors of raw data)
        return {'type': str(ty)}
    out = {'type': str(ty), 'kind': info.get('kind')}
    if 'basis' in info:
        out['limbs'] = len(info['basis'])
    for key in ('ncomp', 'domain'):
        if key in info:
            out[key] = info[key]
    return out


def input_aliases(names, count):
    """One distinct placement key per input. First keep every usable recorded name, then fill the gaps."""
    names = list(names) if len(names) == count else [None] * count
    kept = {}
    for i, name in enumerate(names):
        if (isinstance(name, str) and _BARE.fullmatch(name) and not _GENERATED.fullmatch(name)
                and name not in kept.values()):
            kept[i] = name
    taken = set(kept.values())
    for i in range(count):
        if i not in kept:
            name, n = f'arg{i}', 0
            while name in taken:
                n += 1
                name = f'arg{i}_{n}'
            kept[i] = name
            taken.add(name)
    return [kept[i] for i in range(count)]


def value_table(module, manifest):
    """[{name, role, ...}] in program order: inputs, operation results, then output aliases."""
    fn = _host(module)
    block = _block(fn)
    args = list(block.arguments)
    names = input_aliases((manifest.get('interface') or {}).get('input_names') or [], len(args))
    rows, where = [], {}
    for i, (name, arg) in enumerate(zip(names, args, strict=True)):
        rows.append(dict(name=name, role='input', index=i, **_port(arg.type)))
        where[arg] = name
    ops = list(block.operations)
    for k, view in enumerate(ops[:-1]):
        op = view.operation
        for r, result in enumerate(op.results):
            name = f'v{k}' if r == 0 else f'v{k}_{r}'
            rows.append(dict(name=name, role='value', op=op.name, op_index=k, result=r, **_port(result.type)))
            where[result] = name
    ret = ops[-1].operation
    for i, value in enumerate(ret.operands):
        rows.append(dict(name=f'out{i}', role='output', index=i, alias_of=where.get(value), **_port(value.type)))
    require(len({row['name'] for row in rows}) == len(rows), 'duplicate value names')
    return rows


def value_names(module, manifest):
    """{name: row} for placement resolution."""
    return {row['name']: row for row in value_table(module, manifest)}
