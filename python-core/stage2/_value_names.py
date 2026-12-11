"""Stable names for the values of a verified Stage 1 RNS program.

Placement files key their ``[placements.<name>]`` entries by these names, and
Stage 2 rejects a name it cannot resolve instead of ignoring it. The names are
a function of the verified ``.s1`` bytecode alone, so the same artifact always
yields the same names. All are TOML bare keys.

- interface inputs: the names recorded in ``interface.input_names`` (e.g. ``x``);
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


def value_table(module, manifest):
    """[{name, role, ...}] in program order: inputs, operation results, then output aliases."""
    names = list((manifest.get('interface') or {}).get('input_names') or [])
    fn = _host(module)
    block = _block(fn)
    args = list(block.arguments)
    if len(names) != len(args):
        names = [f'arg{i}' for i in range(len(args))]
    rows, where = [], {}
    for i, (name, arg) in enumerate(zip(names, args)):
        # Never fail a compile over a name: an unusable or clashing one falls back to arg<i>.
        if (not isinstance(name, str) or not _BARE.fullmatch(name) or _GENERATED.fullmatch(name)
                or name in where.values()):
            name = f'arg{i}'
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
