"""Batch adapters for the four ordered Stage 2 MLIR passes (no per-op callbacks)."""
from contextlib import contextmanager
from io import BytesIO
from itertools import zip_longest
import os

from .._native.compiler_abi import compiler_backend
from ..mlir import ir, passmanager
from ._native_mlir import _block, _host


@contextmanager
def _temporary(op, key, value):
    attrs = op.attributes
    previous = attrs.get(key)
    attrs[key] = value
    try:
        yield
    finally:
        if previous is None:
            del attrs[key]
        else:
            attrs[key] = previous


def _passes(module, pipeline):
    pm = passmanager.PassManager.parse(f'builtin.module({pipeline})')
    # Verify the entire module once, *after* consuming temporary reports.
    pm.enable_verifier(False)
    pm.run(module.operation)


def _compare(name, expected, actual):
    # Generic assembly includes all SSA edges, ordered operands, attributes,
    # locations, symbols and nested typed bodies (not just dispatch counts).
    def asm(m):
        m.operation.verify()
        return m.operation.get_asm(print_generic_op_form=True, enable_debug_info=True)

    left, right = asm(expected), asm(actual)
    if left != right:
        for i, (a, b) in enumerate(zip_longest(left.splitlines(), right.splitlines()), 1):
            if a != b:
                raise AssertionError(f'{name}: IR differs at line {i}: python={a!r}, native={b!r}')
        raise AssertionError(f'{name}: IR differs')


def _run(module, name, python, native, blocked_pt=frozenset()):
    # F0 keeps its global default until the other tracks are integrated.
    backend = compiler_backend() if 'HEFRA_COMPILER_BACKEND' in os.environ else 'native'
    if backend == 'python':
        return python(module, blocked_pt)
    with module.context:
        if backend == 'shadow':
            # Never pass borrowed values from one graph to another. Round-trip the
            # same snapshot twice, compare, then commit in place to preserve handles
            # to untouched operations in the caller's graph.
            data = BytesIO()
            module.operation.write_bytecode(data)
            reference, candidate = (ir.Module.parse(data.getvalue()) for _ in range(2))
            expected = python(reference, _remap(module, reference, blocked_pt))
            actual = native(candidate, _remap(module, candidate, blocked_pt))
            if expected != actual:
                raise AssertionError(f'{name}: report differs: python={expected!r}, native={actual!r}')
            _compare(name, reference, candidate)
        return native(module, blocked_pt)


def local(module, name, mode, oracle):
    def native(m, _):
        func = _host(m)
        _block(func)  # retain the Python single-host/single-block contract
        options = f'mode={mode} report=true'
        if name == 'hefra-rns-contract-madd':
            options += ' allow-unplaced=true'
        with _temporary(func, 'hefra.c3_counts', ir.UnitAttr.get()):
            _passes(m, f'func.func({name}{{{options}}})')
            counts = tuple(func.attributes['hefra.c3_counts'])
        m.operation.verify()
        return counts

    return _run(module, name, lambda m, _: oracle(m), native)


def ntt_crt(module, ctx, policy, oracle):
    from ._native_fusion import _ALLOWED
    from ._native_kernels import _catalog, _get

    def native(m, _):
        down, scale = policy.ntt_mod_down, policy.ntt_rescale
        if down not in _ALLOWED['ntt_mod_down'] or scale not in _ALLOWED['ntt_rescale']:
            raise ValueError('invalid NTT-CRT policy')
        ids = []
        if ctx is not None:
            ordered = tuple(_catalog(ctx))
            n = len(_get(ctx, 'working_prime_universe'))
            ids = [ir.DenseI64ArrayAttr.get(part) for part in (ordered[:n], ordered[n:])]
        with _temporary(m.operation, 'hefra.c3_catalogue', ir.ArrayAttr.get(ids)):
            _passes(m, f'hefra-flow-outline-ntt-crt{{mod-down={down} rescale={scale} supplied-catalogue=true}}')
        m.operation.verify()

    return _run(module, 'hefra-flow-outline-ntt-crt', lambda m, _: oracle(m, ctx, policy), native)


def _remap(module, clone, blocked):
    """Shadow only: map blocked results and block arguments by stable SSA order."""
    if not blocked:
        return blocked

    def values(m):
        for fn in m.body.operations:
            if fn.operation.name == 'func.func':
                for block in fn.regions[0].blocks:
                    yield from block.arguments
                    for op in block.operations:
                        yield from op.results

    return {b for a, b in zip(values(module), values(clone), strict=True) if a in blocked}


@contextmanager
def _blocked_tables(module, blocked):
    # Pass actual value references, not process addresses or printed SSA names.
    # Only the sparse blocked set crosses Python. The pass removes these uses
    # before analysis, so even a blocked arithmetic value retains its use count.
    if not blocked:
        yield 0
        return
    # Never insert into a different module or a nested executable. Such
    # values cannot be captures of a direct host-block tree.
    groups = {block: [] for fn in module.body.operations if fn.operation.name == 'func.func'
              for block in fn.regions[0].blocks}
    for value in blocked:
        block = value.owner.operation.block if isinstance(value, ir.OpResult) else value.owner
        if block in groups:
            groups[block].append(value)
    inserted = []
    try:
        for block, values in groups.items():
            if not values:
                continue
            with ir.InsertionPoint.at_block_terminator(block):
                ir.Operation.create('builtin.unrealized_conversion_cast', operands=values,
                                    results=[ir.IndexType.get()], attributes={'hefra.c3_blocked_pt': ir.UnitAttr.get()},
                                    loc=ir.Location.unknown())
            inserted.append(block)
        yield sum(map(len, groups.values()))
    except BaseException:
        # Parsing/initialization can fail before the pass runs. Never touch a
        # cached wrapper of an erased table if failure occurred after analysis.
        for block in inserted:
            if len(block.operations) >= 2:
                op = block.operations[-2].operation
                if op.name == 'builtin.unrealized_conversion_cast' and 'hefra.c3_blocked_pt' in op.attributes:
                    op.erase()
        raise


def mac(module, policy, blocked_pt, oracle):
    def native(m, blocked):
        from ._native_mac import _placement
        split = not policy.effective_madd(ranks=1)
        with _temporary(m.operation, 'hefra.c3_counts', ir.UnitAttr.get()), _blocked_tables(m, blocked) as count:
            options = f'width={policy.mac_width} split-tail={str(split).lower()} blocked-count={count} report=true'
            _passes(m, f'hefra-flow-outline-mac{{{options}}}')
            matched, = m.operation.attributes['hefra.c3_counts']
        if matched:
            _placement(m)  # preserve missing/ambiguous placement errors only for nonempty plans
        m.operation.verify()

    return _run(module, 'hefra-flow-outline-mac',
                lambda m, blocked: oracle(m, policy, blocked_pt=blocked), native, blocked_pt)
