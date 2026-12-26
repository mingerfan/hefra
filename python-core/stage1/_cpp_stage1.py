"""Private adapters for the read-only Stage 1 batch phases.

Never retry a failed proof as another backend. The native ABI reserves
UNSUPPORTED for an entire phase that needs an oracle implementation.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import batched
import math
from operator import eq
import os
import struct
from threading import BoundedSemaphore, Lock

from .._native.compile_limits import read_compile_limits
from .._native.compiler_abi import (CompilerNativeError, CompilerStatus, CompilerUnsupportedError,
                                    compiler_backend)
from .._native.inspect_cache import active_scope
from ..cache import ContentStore, canonical_json
from ..mlir import _registration, ir
from ._native_data import PlanningUnsat, Stage1Error, require, scale_bits
from ._raw_store import borrow_literals, file_witness


def backend():
    # The frozen, compiler-wide default is independent of the C1 rollout.
    return compiler_backend() if 'HEFRA_COMPILER_BACKEND' in os.environ else 'native'


def _limits():
    scope = active_scope()
    if scope is None:
        return read_compile_limits()
    if _limits not in scope.pt_refs:
        scope.pt_refs[_limits] = read_compile_limits()
    return scope.pt_refs[_limits]


def run(phase, module, control, sources=()):
    try:
        report, bytecode, requests = _registration._s1_run_v1(phase, module, control, sources, _limits())
    except CompilerUnsupportedError:
        return None
    except CompilerNativeError as exc:
        if exc.status is CompilerStatus.MEMORY_LIMIT:
            raise MemoryError(exc.diagnostic) from exc
        if exc.status is CompilerStatus.DIAGNOSTIC and exc.diagnostic.startswith('UNSAT: '):
            raise PlanningUnsat(exc.diagnostic) from exc
        raise Stage1Error(exc.diagnostic) from exc
    require(bytecode is None and not requests, 'unexpected rewrite from read-only Stage 1 phase')
    return report


def dispatch(mode, native, oracle, same, label):
    """A None report means unsupported. Never retry an error for a result."""
    if mode == 'python':
        return oracle()
    try:
        actual = native()
    except Stage1Error as exc:
        if mode == 'shadow':
            try:
                oracle()
            except Stage1Error as ref:
                # MLIR's Python pass manager also formats locations and the
                # pipeline. Match the underlying verifier diagnostic there.
                prefix = 'native Gate 1B rejected the RNS module: '
                equivalent = (str(exc) == str(ref) or
                              label == 'Gate 1B' and str(exc).startswith(prefix) and
                              str(exc)[len(prefix):] in str(ref))
                require(type(ref) is type(exc) and equivalent,
                        f'{label} shadow diagnostic mismatch: {exc} vs {ref}')
            else:
                raise Stage1Error(f'{label} shadow native-only rejection: {exc}') from exc
        raise
    if actual is None:
        return oracle()
    if mode == 'shadow':
        expected = oracle()
        require(same(actual, expected), f'{label} shadow report mismatch')
    return actual


def _bits(x):
    return None if x is None else struct.unpack('<Q', struct.pack('<d', x))[0]


def _exact(values):
    return all(type(x) is float or type(x) is int and float(x) == x for x in values)


def _recipes(module, recipes):
    from ._native_plan import _field
    selectors = _field(module.operation, 'hefra.recipe_selectors', [])
    fingerprints = _field(module.operation, 'hefra.recipes', [])
    require(len(selectors) == len(fingerprints), 'nonlinear recipe metadata mismatch')
    anchors = []
    for selector, record in zip(selectors, fingerprints, strict=True):
        recipe = recipes.resolve(**selector)
        require(recipe.fingerprint() == record, 'nonlinear anchor recipe fingerprint mismatch')
        values = (*recipe.domain, recipe.approx_error)
        if not _exact(values):
            return None
        anchors.append([*map(_bits, values), recipe.fn == 'hefra.relu@1',
                        f'{recipe.profile} requires real slots within {recipe.domain}'])
    return anchors


def _layout(module, context, profile, custom_calls, bootstrap):
    from ._native_bootstrap_plan import BootstrapBindings
    from ._native_templates import function_layout
    # No Python iteration over the body for ordinary single-function graphs.
    if bootstrap is None and len(module.body.operations) == 1:
        fn = module.body.operations[0].operation
        require(fn.name == 'func.func', 'expected a single defined Stage 1 function')
        require(len(fn.regions[0].blocks) == 1, 'expected one single-block Stage 1 function')
        return fn.regions[0].blocks[0], []
    if type(bootstrap) is not BootstrapBindings:
        return None
    fn, declarations = function_layout(module, custom_calls, bootstrap)
    block = fn.regions[0].blocks[0]
    require(bootstrap.input_digest == bootstrap.origins(block, module=module), 'bootstrap plan input SSA changed')
    if len(declarations) != len(bootstrap.plans):
        return None  # Route A templates use the complete Python registry.
    sites = []
    for plan in bootstrap.plans:
        decl, call = declarations[plan.symbol]
        signature = ir.FunctionType(ir.TypeAttr(decl.attributes['function_type']).value)
        # The registered verifier already proved each real call has exactly
        # this declaration's type. Materialize the frozen body independently.
        require(len(signature.inputs) == len(signature.results) == 1 and
                signature.results[0] == call.result_type(signature.inputs[0], context, profile),
                'bootstrap planned signature mismatch')
        sites.append([plan.symbol, _bits(call.profile.max_abs_input), plan.contract.real_projection])
    return block, sites


def _file_refs(block, sources, hard):
    """Gather only metadata. In hard-only mode avoid opening ordinary weights."""
    refs = {}
    for view in block.operations:
        op = view.operation
        if hard:
            # Only the unit of a possible double rescale needs a witness.
            # All structural and numerical decisions stay in closedPair.
            for name, index in (('fhe.rescale_next', 0), ('fhe.rescale_next', 0),
                                ('fhe.mul_plain', 1), ('fhe.encode', 0)):
                if op.name != name or not isinstance(op.operands[index], ir.OpResult):
                    op = None
                    break
                op = op.operands[index].owner.operation
        if op is None or op.name != 'fhe.const_raw':
            continue
        key = op.attributes['raw_id'].value
        file_witness(sources, key, op.attributes['sha256'].value, 8 * op.attributes['shape'][0], refs)
    return refs


def analyze(module, context, profile, custom_calls, allow_research, recipes, bootstrap, raw_sources, raw_store=None,
            *, hard=False, input_bounds=None, keyswitches=None, range_refinements=()):
    from ._native_analysis import _bounds_for_args
    from ._native_keyswitch_plan import plan_keyswitches
    layout = _layout(module, context, profile, custom_calls, bootstrap)
    if layout is None:
        return None
    block, sites = layout
    anchors = _recipes(module, recipes)
    fields = (profile.bottom_scale, profile.rel_tol, profile.b_min, profile.drift_band,
              profile.E_enc_allow, profile.E_ks, profile.E_rescale, profile.E_max)
    if anchors is None or not _exact(fields) or hard and (anchors or sites):
        return None
    sources = {} if raw_sources is None else raw_sources
    if type(sources) is not dict or not all(type(k) is str for k in sources):
        return None
    inline = {k: v for k, v in sources.items() if type(v) is bytes}
    files = {} if raw_store is None else _file_refs(block, raw_sources, hard)
    changes = None
    if keyswitches is not None:
        require(keyswitches == plan_keyswitches(module, context, custom_calls, bootstrap, profile,
                                                 replay=keyswitches, allow_research=allow_research),
                'Gate 1A: KeySwitch plan or source SSA changed')
        if keyswitches.selection:
            changes = [bool(keyswitches.width(p)) for p in keyswitches.sites
                       if p.requirement.scope is None and p.requirement.contract_id is None]
    args = []
    if not hard:
        inputs = _bounds_for_args(block.arguments, context, profile, {} if input_bounds is None else input_bounds)
        args = [[_bits(b.lo), _bits(b.hi), _bits(b.error)] for b in inputs.values()]
    names = None if raw_sources is None and raw_store is None else [*inline, *files]
    control = dict(profile=list(map(_bits, fields)), args=args, hard=hard,
                   raw=names, sites=sites, anchors=anchors, changes=changes)
    if range_refinements:
        from . import _range_refinement as ranges
        control['ranges'] = ranges.control(block, range_refinements)
    request = b'HFA1' + canonical_json(control)
    data = tuple(inline.values())
    capture = cached = None
    # A borrowed descriptor is not immutable evidence. Re-read and authenticate
    # file literals at the final gate even if their descriptor numbers recur.
    if sites and not hard and raw_store is None and len(inline) == len(sources):
        from . import _gate_reuse
        capture, cached = _gate_reuse.prepare(module, block, context, profile, allow_research, bootstrap, keyswitches,
                                             request, data, input_bounds, custom_calls, recipes)
    if cached is not None:
        # Unlike the public hard-only adapter above, this is a complete HFA1
        # request with freshly replayed sites, anchors, switches and arguments.
        # Keep hardGate and the FP environment checks, skip only the numeric walk.
        request = b'HFA1' + canonical_json(control | {'hard': True})
    if files:
        with borrow_literals(raw_store, files) as borrowed:
            report = run('analyze', module, request, data + tuple(borrowed.values()))
    else:
        report = run('analyze', module, request, data)
    if report is None:
        return None
    if cached is not None:
        require(report == b'HAB1', 'unexpected numerical result at the structural gate')
        report = cached
    require(report.startswith(b'HAB1'), 'invalid native analysis report')
    if hard:
        require(len(report) == 4, 'unexpected numerical result at the structural gate')
        return block
    analysis = _decode(report, block, context.N)
    if capture is not None:
        capture(report)
    return analysis


_BOUND = struct.Struct('<dddI')


def _decode(report, block, n):
    from ._native_analysis import Analysis, Bound
    offset = 4
    bounds = {}
    # These are actual MLIR Value keys, as in the low-level Python API. Only
    # constant coefficients are nonzero; materialize each repeated tuple once.
    coeffs = {}

    def read(v):
        nonlocal offset
        lo, hi, error, length = _BOUND.unpack_from(report, offset)
        offset += _BOUND.size
        c = None
        if length:
            value = int(report[offset:offset+length])
            offset += length
            if value not in coeffs:
                coeffs[value] = (value,) + (0,)*(n-1)
            c = coeffs[value]
        bounds[v] = Bound(None if math.isnan(lo) else lo, hi, error, c)

    for arg in block.arguments:
        read(arg)
    for op in block.operations:
        for v in op.results:
            read(v)
    diagnostic = report[offset:].decode('utf-8') or None
    status = 'Unknown' if diagnostic else 'Verified'
    return Analysis(status, diagnostic, bounds, {}, status)


def same_analysis(a, b):
    if ((a.conclusion, a.diagnostic, a.conditional_conclusion, list(a.pending.items())) !=
            (b.conclusion, b.diagnostic, b.conditional_conclusion, list(b.pending.items())) or
            list(a.bounds) != list(b.bounds)):
        return False
    for x, y in zip(a.bounds.values(), b.bounds.values(), strict=True):
        if (x.coeffs != y.coeffs or (_bits(x.lo), _bits(x.hi), _bits(x.error)) !=
                (_bits(y.lo), _bits(y.hi), _bits(y.error))):
            return False
    return True


def qp_handles(ctx, specs, refs):
    # Same authorized controls as consume_qp_plaintexts. Complete this serial
    # snapshot before submitting any IO; no worker touches MLIR or the manifest.
    from ._native_c2s import _handles
    groups = {s.qp(ctx): [] for s in specs}
    for r in refs:
        basis = tuple(r['port']['basis'])
        if basis not in ctx.basis_at_level:
            require(basis in groups, 'C2S QP PT consumption basis')
            groups[basis].append(r)
    handles = []
    for spec in specs:
        qp = spec.qp(ctx)
        expected = dict(kind='rns.pt', basis=qp, domain='ntt', ctx='ctx0', scale_bits=scale_bits(spec.scales[1]))
        entries = []
        for r in groups[qp]:
            require(canonical_json(r['port']) == canonical_json(expected), 'C2S QP PT consumption port')
            handle = r['pt_id'], r['sha256'], r['byte_len']
            entries.append((*handle, handle))
        handles.extend(_handles(ctx, spec, entries))
    return handles


def verify_qp_store(artifact):
    from ._native_c2s import verify_qp_store as oracle
    mode = backend()
    if mode == 'python' or 'regions' not in artifact.manifest:
        return oracle(artifact)
    dispatch(mode, lambda: _verify_qp_files(artifact), lambda: oracle(artifact) is None, eq, 'QP store')


def _verify_qp_files(artifact):
    from ._native_c2s import checked_layers
    specs = checked_layers(artifact.context, artifact.manifest['regions'])
    handles = qp_handles(artifact.context, specs, artifact.manifest['pt_blobs'])
    store = ContentStore(artifact.root/'pt')
    limits = _limits()
    chunk, workers = limits.stream_budget(len(handles))
    reads = BoundedSemaphore(limits.io_depth)
    inventory = Lock()  # ContentStore lazily snapshots its pack index.

    def check(handle):
        _, expected, size = handle
        digest, total = sha256(), 0
        try:
            with inventory, reads:
                stream = store.validate(expected, size).open('rb', buffering=0)
            with stream:
                buffer = memoryview(bytearray(min(chunk, size)))
                while True:
                    with reads:
                        count = stream.readinto(buffer)
                    if not count:
                        break
                    # One cursor and a private buffer per ordinal. Only the
                    # read is depth-limited; hash before reusing this buffer.
                    digest.update(buffer[:count])
                    total += count
        except (OSError, ValueError) as exc:
            raise Stage1Error(f'cannot read C2S QP PT: {exc}') from exc
        require(total == size and digest.hexdigest() == expected, 'noncanonical C2S QP PT payload')

    if workers <= 1:
        for handle in handles:
            check(handle)
    else:
        # map yields in original order and __exit__ joins even after an error.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='hefra-qp') as pool:
            for window in batched(handles, workers):
                for _ in pool.map(check, window):
                    pass
    return True
