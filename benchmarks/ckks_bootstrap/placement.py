"""Standalone CUDA placement audit and opt-in portable pinned sidecars.

Consumes the same trusted handoff as verify.py. No compiler or CUDA Python
package is required; file mode does not allocate pinned sidecars.
"""
from array import array
from contextlib import contextmanager, ExitStack
import ctypes as ct
from hashlib import sha256
import json
from statistics import median
import struct
from time import perf_counter_ns


def loads(entries, calls, ranks):
    """Count the actual load commands, including reloads, not slot capacity."""
    totals = [dict(loads=0, evk_bytes=0, other_bytes=0, reload_bytes=0) for _ in range(ranks)]
    seen = set()
    for op, args in calls:
        if not op.startswith('param.load_slot'):
            continue
        assert op in ('param.load_slot_async_on', 'param.load_slot_async')
        rank, index = args[:2]
        assert 0 <= rank < ranks and 0 <= index < len(entries)
        entry, total = entries[index], totals[rank]
        spans = entry['rank_spans'][rank] if 'rank_spans' in entry else entry['spans']
        size = sum(int(s['byte_length']) for s in spans)
        assert 0 < size <= int(entry['byte_length'])
        total['loads'] += 1
        total['evk_bytes' if entry['scope'] == 'evk' else 'other_bytes'] += size
        if (rank, index) in seen:
            total['reload_bytes'] += size
        seen.add((rank, index))
    return totals


def schedule(api, image, row):
    assert sha256(image).hexdigest() == row['bundle_sha256']
    offset, count = struct.unpack_from('<QI', image, 16)
    sections = {ident: memoryview(image)[start:start+size] for _, ident, start, size, *_ in
                struct.iter_unpack('<IIQQII32s', image[offset:offset+64*count])}
    meta = json.loads(bytes(sections[2]))
    entries = json.loads(bytes(sections[meta['param_index_id']]))['entries']
    assert len(entries) == len(row['mounts'])
    assert sum(int(e['byte_length']) for e in entries if e['scope'] == 'evk') == row['evk_bytes']
    assert meta['residue_format'] == row['residue_format']
    slots = list(map(int, meta['resources']['slot_bytes']))
    assert slots == row['root_bytes'][3:]
    requested = row.get('placement', {'parameter_residency': 'streaming'})
    for key, actual in (('parameter_budget_bytes', sum(slots)), ('num_slots', len(slots))):
        cap = requested.get(key)
        assert cap is None or type(cap) is int and 0 < actual <= cap
    init = api._m2_calls(sections[meta['vm_code_id']], bytes(sections[meta['imports_id']]), initializer=True)
    infer, records = api._wire_schedule(image, row)
    phases = [loads(entries, calls, row['ranks']) for calls in (init, infer)]
    before, during = [sum(r['loads'] for r in phase) for phase in phases]
    assert before or during
    assert not any(r['reload_bytes'] for r in phases[0])
    actual = 'mixed' if before and during else 'resident' if before else 'streaming'
    mode = requested['parameter_residency']
    assert mode in ('streaming', 'resident', 'auto') and (mode == 'auto' or mode == actual)
    return entries, records, dict(requested_placement=requested, effective_residency=actual,
                                  source_bytes=sum(int(e['byte_length']) for e in entries),
                                  slot_bytes_per_rank=sum(slots), slot_count=len(slots),
                                  planned_init_by_rank=phases[0], planned_infer_by_rank=phases[1])


def check_counts(plan, stats, pinned):
    init, infer = plan['planned_init_by_rank'], plan['planned_infer_by_rank']
    for phase, key in ((init, 'initialization'), (infer, 'steady')):
        size = sum(r['evk_bytes'] + r['other_bytes'] for r in phase)
        assert size == stats[key+'_parameter_bytes'], (plan, stats[key+'_parameter_bytes'])
    n = stats['invocations_completed']
    assert stats['initialization_parameter_loads'] == sum(r['loads'] for r in init)
    assert stats['parameter_loads'] == stats['initialization_parameter_loads'] + n*sum(r['loads'] for r in infer)
    total = stats['initialization_parameter_bytes'] + n*stats['steady_parameter_bytes']
    assert stats['file_bytes_read'] == (0 if pinned else total)
    assert stats['slot_bytes'] == stats['rank_count'] * plan['slot_bytes_per_rank']
    assert not (stats['quarantined'] or stats['current_vram_bytes'] or stats['live_allocations'])


_Callback = ct.CFUNCTYPE(None, ct.c_void_p)


class _Pinned(ct.Structure):
    _fields_ = [('plan_id', ct.c_uint32), ('mount_index', ct.c_uint32), ('data', ct.c_void_p),
                ('byte_length', ct.c_uint64), ('owner', ct.c_void_p), ('retain', _Callback), ('release', _Callback)]


# Never free an allocation (or its callbacks) if a failed drain retained a lease.
_quarantine = []


def _cuda(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f'{fn.__name__}: CUDA error {status}')


@contextmanager
def _primary(api, uuid):
    """Use a visible device matching the first actual deployment rank."""
    driver = ct.CDLL('libcuda.so.1')
    count, dev, raw = ct.c_int(), ct.c_int(), api._Uuid()
    _cuda(driver.cuDeviceGetCount, ct.byref(count))  # _gpus has already called cuInit
    for i in range(count.value):
        _cuda(driver.cuDeviceGet, ct.byref(dev), i)
        _cuda(driver.cuDeviceGetUuid_v2, ct.byref(raw), dev)
        if bytes(raw) == uuid:
            break
    else:
        raise RuntimeError('pinned mount device not visible')
    ctx, popped = ct.c_void_p(), ct.c_void_p()
    with ExitStack() as cleanup:
        _cuda(driver.cuDevicePrimaryCtxRetain, ct.byref(ctx), dev)
        cleanup.callback(_cuda, driver.cuDevicePrimaryCtxRelease_v2, dev)
        _cuda(driver.cuCtxPushCurrent_v2, ctx)
        cleanup.callback(_cuda, driver.cuCtxPopCurrent_v2, ct.byref(popped))
        yield driver
    assert popped.value == ctx.value


@contextmanager
def _sidecars(api, root, row, entries, uuid):
    assert ct.sizeof(_Pinned) == 48 and entries
    pins = (_Pinned * len(entries))()
    held = [0]*len(entries)

    @_Callback
    def retain(owner):
        held[owner-1] += 1

    @_Callback
    def release(owner):
        held[owner-1] -= 1

    # Keep the independent caller reference until after destroy, even on a
    # failed open. A pinned mount covers the entire source, NOT the spans.
    with _primary(api, uuid) as driver:
        buffers = ExitStack()
        try:
            for i, (entry, (rel, _, _)) in enumerate(zip(entries, row['mounts'], strict=True)):
                size = int(entry['byte_length'])
                ptr = ct.c_void_p()
                _cuda(driver.cuMemHostAlloc, ct.byref(ptr), ct.c_size_t(size), 1)  # PORTABLE
                buffers.callback(_cuda, driver.cuMemFreeHost, ptr)
                view = (ct.c_ubyte * size).from_address(ptr.value)
                with api._pack_path(root, rel).open('rb') as f:
                    if f.readinto(view) != size or f.read(1) or sha256(view).hexdigest() != entry['content_id']:
                        raise ValueError(f'wrong pinned payload: {rel}')
                pins[i] = _Pinned(2, i, ptr, size, i+1, retain, release)
            yield pins
        finally:
            if any(held):
                _quarantine.append((pins, buffers, retain, release))
                raise RuntimeError('pinned lease still held after Session destruction')
            buffers.close()


def pinned_session(api, lib, root, row, devices, x, expected, repeat, image, entries, records):
    """M2's file runner assumes file reads == parameter H2D. Here reads must be zero."""
    allow = api.MULTIGPU_BUILTINS if len(devices) > 1 else api.CUDA_ASYNC_BUILTINS
    opts = api._options(root, row, devices, sha256(image).digest(), allow, {})
    for i in range(len(entries)):
        opts.deployments[0].mounts[i].path = None
    open_fn = lib.hefra_session_open_with_pinned
    open_fn.restype = api._Status
    open_fn.argtypes = [api.B, ct.c_size_t, ct.POINTER(api._Options), ct.POINTER(_Pinned), api.U, ct.POINTER(api.H)]
    start = perf_counter_ns()
    with _sidecars(api, root, row, entries, devices[0]) as pins, ExitStack() as cleanup:
        prep_ms = (perf_counter_ns()-start)/1e6
        session = api.H()
        start = perf_counter_ns()
        status = open_fn(api._ptr(image), len(image), ct.byref(opts), pins, len(pins), ct.byref(session))
        open_ms = (perf_counter_ns()-start)/1e6
        if session:
            cleanup.callback(lib.hefra_session_destroy, session)
        api._check(status, 'open pinned')
        stats = _invoke(api, lib, session, row, x, expected, repeat, records)
    stats.update(pin_prepare_ms=prep_ms, initialization_ms=open_ms)
    return stats


def _invoke(api, lib, session, row, x, expected, repeat, records):
    # This pack always has one u64 input and one or more full logical results.
    layout = api._ShardLayout(row['input_limbs'][0], row['N'], row['ranks'])
    vectors = layout.split(x)
    outputs = api._output_layouts(row)
    assert [o.words for o in outputs] == list(map(len, expected))
    if not row.get('output_spans') and all(len(v) != outputs[0].words for v in vectors):
        vectors.append(array('Q', [0])*outputs[0].words)  # legacy download template
    refs, out = (api.H * len(vectors))(), (api.H * len(expected))()
    args = api._Args(ref_args=refs, num_ref_args=len(refs), ref_rets=out, num_ref_rets=len(out))
    _, tag = api._WORD[api.U64]
    initial, execution = api._inspect(lib, session, row, 0)
    previous = initial
    times, walls = [], []
    communication = api._communication_bytes(records, row)
    try:
        for i, v in enumerate(vectors):
            view = api._View()
            refs[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(api.I64(len(v))), ct.byref(view))
            assert refs[i] and view.writable
            api._check_view(view, tag, len(v), 8)
            ct.memmove(view.data, v.buffer_info()[0], view.byte_length)
        for n in range(1, repeat+2):
            api._check(lib.hefra_session_invoke(session, row['export_ordinal'], ct.byref(args)), 'invoke pinned')
            for i, want in enumerate(expected):
                view = api._View()
                assert out[i] and lib.hefra_vm_inspect_host_view(out[i], ct.byref(view))
                api._check_view(view, tag, len(want), 8)
                assert array('Q', ct.string_at(view.data, view.byte_length)) == want, (row['name'], n, i)
                lib.hefra_vm_ref_release(out[i])
                out[i] = None
            after, elapsed = api._inspect(lib, session, row, n)
            times.append((elapsed-execution)/1e6)
            walls.append((after.invocation_wall_ns-previous.invocation_wall_ns)/1e6)
            assert 0 < times[-1] < walls[-1] and after.dispatch_submissions > previous.dispatch_submissions
            delta = {k: getattr(after, k)-getattr(previous, k) for k in api._TRAFFIC}
            assert all(delta[k] == v for k, v in communication.items())
            assert delta['d2h_bytes']-delta['collective_d2h_bytes'] == sum(map(len, expected))*8
            if n == 1:
                traffic = delta
            assert traffic == delta and not after.file_bytes_read
            previous, execution = after, elapsed
    finally:
        for handle in (*out, *refs):
            if handle:
                lib.hefra_vm_ref_release(handle)
    api._check(lib.hefra_session_close(session), 'close pinned')
    closed, final = api._inspect(lib, session, row, repeat+1, closed=True)
    assert (execution, previous.invocation_wall_ns) == (final, closed.invocation_wall_ns)
    stats = {k: getattr(closed, k) for k, _ in closed._fields_}
    stats.update(execution_ns=final, end_to_end_ns=closed.invocation_wall_ns,
                 initialization_parameter_bytes=initial.h2d_bytes, initialization_parameter_loads=initial.parameter_loads,
                 steady_parameter_bytes=traffic['h2d_bytes']-traffic['collective_h2d_bytes']-layout.shard_words*8*layout.ranks,
                 steady_bytes=traffic, communication=api._communication_breakdown(records, row),
                 first_exec_ms=times[0], first_end_to_end_ms=walls[0], steady_samples_ms=times[1:],
                 steady_end_to_end_samples_ms=walls[1:], steady_exec_ms=median(times[1:]),
                 steady_end_to_end_ms=median(walls[1:]), invoke_ms=median(walls[1:]), invoke_samples_ms=walls[1:])
    return stats
