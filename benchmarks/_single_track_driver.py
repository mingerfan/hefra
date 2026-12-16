"""Compile, provision and invoke one leveled B1/B2/B3 segment.

Native imports are deliberately lazy: parsing the plain benchmark CLI does not
bootstrap a compiler, open a DSO, or discover any CUDA devices.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter


DEFAULT_CUDA_TARGET = Path(__file__).resolve().parents[1] / 'targets' / '1x_a800_pcie.toml'
FORMATS = {'single': 'canonical_u64_le', 'dual': 'canonical_u32_le'}
# Independent deployment policies, never inferred from HIM1 imports.
CPU_BUILTINS = ('hal.upload', 'hal.download_like', 'hal.download_results', 'hal.fill', 'hal.copy', 'param.load',
                'hal.dispatch', 'hal.dispatch_c1', 'hal.dispatch_c2', 'hal.dispatch_c3',
                'hal.dispatch_c4', 'hal.dispatch_range')


def add_benchmark_arguments(parser):
    parser.add_argument('--backend', choices=('plain', 'cpu', 'cuda'), default='plain')
    parser.add_argument('--catalog', choices=tuple(FORMATS), default='single')
    parser.add_argument('--target', type=Path, help='hardware TOML (CUDA default: 1x_a800_pcie.toml)')
    parser.add_argument('--runtime-lib', type=Path, default=os.getenv('HEFRA_RUNTIME_LIB'),
                        help='standalone CUDA runtime shared library')
    parser.add_argument('--cache-dir', type=Path, help='reuse trusted local benchmark/compiler artifacts')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--export-dir', type=Path, help='publish an offline-runnable bundle pack')
    mode.add_argument('--verify-exported', type=Path, help='verify an exported pack with the standalone runtime')
    parser.add_argument('--warmup', type=int, default=1, help='untimed invocations before the measured run')
    parser.add_argument('--no-fuse', action='store_true', help='disable NVPTX pointwise kernel fusion')
    parser.add_argument('--cuda-uuids', help='comma-separated full UUIDs in logical rank order')
    parser.add_argument('--seed', type=int, default=0, help='deterministic CKKS test key seed')


@dataclass
class PreparedSegment:
    bundle: Path
    store: Path
    bundle_sha256: bytes
    ids: dict
    mounts: dict
    client: object
    ctx_spec: dict
    evk_records: list
    fmt: str
    input_basis: tuple
    output_basis: tuple
    input_scale: float
    output_scale: float
    ncomp_in: int
    ncomp_out: int
    stats: dict
    meta: dict
    compile_s: float


def _key(*values):
    data = json.dumps(values, sort_keys=True, separators=(',', ':'), allow_nan=False, default=os.fspath)
    return sha256(data.encode()).hexdigest()


@contextmanager
def _cache_entry(path):
    """Publish controls and payloads together; don't expose a partial cache hit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            yield path, True
        else:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                entry = Path(tmp) / 'entry'
                entry.mkdir()
                yield entry, False
                entry.rename(path)


def _stage1(args, cache, name, model, slots, depth, input_bound, model_key):
    from hefra.stage1.native import verify_rns_artifact
    from ._native_dsl_engine import compile_benchmark_stage1

    variant = {k: getattr(args, k, None) for k in ('small', 'shape', 'degree', 'blocks')}
    key = _key('benchmark-stage1-v1', name, slots, depth, args.catalog, input_bound, variant, model_key)
    path = cache / 'stage1' / key
    with _cache_entry(path) as (entry, hit):
        record = entry / 'trace.json'
        if hit:
            artifact = verify_rns_artifact(entry / 'model.s1')
            saved = json.loads(record.read_bytes())
            if saved['root_digest'] != artifact.root_digest:
                raise ValueError('cached trace stats do not match Stage 1 artifact')
            stats = saved['stats']
            stats['rotation_steps'] = set(stats['rotation_steps'])
        else:
            artifact, _, _, stats = compile_benchmark_stage1(model, entry / 'model.s1', name=name,
                                                             slots=slots, depth=depth, catalog=args.catalog,
                                                             input_bound=input_bound)
            serial = dict(stats, rotation_steps=sorted(stats['rotation_steps']))
            record.write_text(json.dumps(dict(root_digest=artifact.root_digest, stats=serial)))
        manifest, ctx = artifact.manifest, artifact.context
        if (manifest['interface']['function'], ctx.N, len(ctx.basis_at_level)-1, ctx.catalog) != (
                name, 2*slots, depth, args.catalog):
            raise ValueError('cached Stage 1 artifact does not match the requested benchmark')
    # Do not keep an MLIR context/module alive while compiling the next B3 segment.
    return path / 'model.s1', artifact.root_digest, ctx, manifest, stats


def _stage2(cache, s1, root_digest, ctx, backend, query, fmt, ids, fuse, options):
    from hefra import mlir
    from hefra.cache import ContentStore
    from hefra.stage2.native import compile_stage2

    if backend == 'cuda':
        # An installed compiler wheel need not have a checkout next to stage2/native.py.
        sdk = options.get('kernel_dir') or os.getenv('HEFRA_CUDA_KERNEL_DIR') or DEFAULT_CUDA_TARGET.parents[1] / 'runtime/cuda'
        options = dict(options, kernel_dir=Path(sdk).resolve())
    # Older CUDA bundles upload whole keys instead of rank-local EVK projections.
    schema = 'benchmark-stage2-cuda-v6' if backend == 'cuda' else 'benchmark-stage2-v1'
    key = _key(schema, root_digest, backend, query.fingerprint if query else None,
               fmt, ids, fuse, options, platform.machine(), os.getenv('HEFRA_PROFILE'),
               backend == 'cuda' and mlir.has_nvptx_codegen())
    path = cache / 'stage2' / key
    with _cache_entry(path) as (entry, hit):
        bundle, store = entry / 'model.hefra', entry / 'params'
        manifest = store / 'manifest.json'
        if not hit:
            compile_stage2(s1, bundle, backend=backend, hw_query=query, residue_format=fmt,
                           evk_content_ids=ids, param_store_dir=store, fuse_pointwise_nvptx=fuse,
                           async_queues=True if backend == 'cuda' else None, cache_dir=cache / 'cubins', **options)
        bundle_digest = sha256(bundle.read_bytes()).digest()
        data = manifest.read_bytes()
        checksums = [bundle_digest.hex(), sha256(data).hexdigest()]
        if hit:
            if json.loads((entry / 'sha256.json').read_bytes()) != checksums:
                raise ValueError('cached Stage 2 bundle or ParamStore manifest digest mismatch')
            params = json.loads(data)
            if params['context_id'] != ctx.context_id:
                raise ValueError('cached ParamStore context mismatch')
            for p in params['parameters']:
                if p['scope'] != 'evk':
                    ContentStore(store / p['scope']).validate(p['key'], p['byte_length'])
        else:
            (entry / 'sha256.json').write_text(json.dumps(checksums))
    return path / bundle.name, path / store.name, bundle_digest


def prepare_segment(args, cache_dir, name, model, slots, depth, *, input_bound=2.0, model_key=None,
                    workers=None, **stage2_options):
    """Prepare ``model(engine, ct) -> ct``; no GPU or input is needed.

    ``cache_dir`` is a caller-owned (possibly temporary) directory, local to
    the compiler build. ``name`` identifies a fixed benchmark fixture. Supply
    a distinct JSON-safe ``model_key`` when varying its graph or weights beyond
    the standard fixture CLI options. ``compile_s`` includes cache lookup on
    hits and excludes independent key provisioning and invocation.
    """
    from hefra.hw import load_query
    from hefra.stage1.native import scale_from_bits
    from hefra.stage2._native_hw import select_target
    from ._ckks_client import CkksClient, context_spec_dict

    start = perf_counter()
    backend, fmt = args.backend, FORMATS[args.catalog]
    if backend not in ('cuda', 'cpu'):
        raise ValueError('prepare_segment requires a cpu or cuda backend')
    cache = Path(cache_dir).resolve()
    target = getattr(args, 'target', None) or (DEFAULT_CUDA_TARGET if backend == 'cuda' else None)
    query = load_query(target) if target is not None else None
    s1, digest, ctx, manifest, stats = _stage1(args, cache, name, model, slots, depth, input_bound, model_key)
    topology = select_target(query, ctx, 4 if args.catalog == 'dual' else 8, backend=backend)
    in_port, = manifest['interface']['inputs']
    out_port, = manifest['interface']['outputs']
    if in_port['kind'] != 'rns.ct' or out_port['kind'] != 'rns.ct':
        raise ValueError('expected one CKKS ciphertext input and output')
    s1_seconds = perf_counter() - start

    # An EVK may appear many times at different active levels. Provision the
    # full immutable key only once, using no target- or segment-specific path.
    records = {e['key_name']: {k: e[k] for k in ('key_name', 'kind', 'galois_elt')} for e in manifest['evks']}
    evks = list(records.values())
    ctx_spec = context_spec_dict(ctx)
    seed = getattr(args, 'seed', 0)
    client = CkksClient(ctx_spec, fmt, seed=seed)
    evk_dir = cache / 'evk' / _key(ctx_spec, fmt, seed)
    ids, mounts = client.provision_evks(evks, evk_dir, workers=workers)

    start = perf_counter()
    bundle, store, pin = _stage2(cache, s1, digest, ctx, backend, query, fmt, ids,
                                not getattr(args, 'no_fuse', False), stage2_options)
    meta = dict(name=name, target=query.normalized['target']['name'] if query else 'cpu', backend=backend,
                ranks=len(topology.devices), transport=topology.transport or 'none', catalog=args.catalog)
    return PreparedSegment(bundle=bundle, store=store, bundle_sha256=pin, ids=ids, mounts=mounts,
                           client=client, ctx_spec=ctx_spec, evk_records=evks, fmt=fmt,
                           input_basis=tuple(in_port['basis']), output_basis=tuple(out_port['basis']),
                           input_scale=scale_from_bits(in_port['scale_bits']),
                           output_scale=scale_from_bits(out_port['scale_bits']), ncomp_in=in_port['ncomp'],
                           ncomp_out=out_port['ncomp'], stats=stats, meta=meta,
                           compile_s=s1_seconds + (perf_counter() - start))


def _profile_segments(args, models, samples):
    """Opt in only for `hefra profile`. Explicit --invoke bypasses this policy."""
    if not os.getenv('_HEFRA_TRACE_MEASURED'):
        return None
    output = Path(os.environ['HEFRA_TRACE_FILE']).parent
    wanted = os.getenv('_HEFRA_TRACE_SEGMENT')
    captures = [(sample, i, name) for sample in range(len(samples))
                for i, (name, _) in enumerate(models) if wanted is None or name == wanted]
    if not captures:
        raise ValueError(f'unknown segment {wanted!r}; expected one of: ' + ', '.join(n for n, _ in models))
    # Use numeric filenames, never a model-supplied name. Publish the complete
    # expected set so a failed or missing segment cannot look like a full run.
    paths = {}
    plan = []
    for k, (sample, i, name) in enumerate(captures, 1):
        path = output / ('trace.pftrace' if len(captures) == 1 else f'trace-{k:04d}.pftrace')
        paths[sample, i] = path
        plan.append(dict(sample=sample, segment=name, invoke=(sample * len(models) + i + 1) * (args.warmup + 1)))
    (output / 'segments.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    return paths


@contextmanager
def _measured_call(paths, sample, index):
    if paths is None:
        yield None
        return
    # The driver is serial. Leave warmups and non-selected segments untouched
    # computationally; switch recording only outside native calls.
    original = os.environ.pop('HEFRA_TRACE_FILE')
    try:
        if len(paths) > 1:
            os.environ['HEFRA_TRACE_SERIES'] = '1'
        yield paths.get((sample, index))
    finally:
        os.environ.pop('HEFRA_TRACE_SERIES', None)
        os.environ['HEFRA_TRACE_FILE'] = original


def invoke_segment(args, segment, flat_input, *, trace_path=None):
    """Run warmups, then return only the last invocation's words and counters."""
    from hefra.stage2._native_runtime import (CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, run_cpu_bundle,
                                              run_cuda_bundle, run_multigpu_bundle)

    n = segment.ctx_spec['N']
    if len(flat_input) != n * segment.ncomp_in * len(segment.input_basis):
        raise ValueError('ciphertext size does not match the compiled input port')
    if args.backend != segment.meta['backend']:
        raise ValueError('requested backend does not match the compiled segment')
    warmup = getattr(args, 'warmup', 1)
    if type(warmup) is not int or warmup < 0:
        raise ValueError('warmup must be a nonnegative integer')
    count = n * segment.ncomp_out * len(segment.output_basis)
    options = dict(bundle_sha256=segment.bundle_sha256, param_store_dir=segment.store, mounts=segment.mounts,
                   residue_format=segment.fmt)
    cpu = args.backend == 'cpu'
    if cpu:
        run = run_cpu_bundle
        options.update(allowlist=CPU_BUILTINS, output_words=None if count == len(flat_input) else count)
    else:
        multi = segment.meta['ranks'] > 1
        run = run_multigpu_bundle if multi else run_cuda_bundle
        uuids = getattr(args, 'cuda_uuids', None)
        options.update(allowlist=MULTIGPU_BUILTINS if multi else CUDA_ASYNC_BUILTINS,
                       cuda_uuids=None if uuids is None else tuple(s.strip() for s in uuids.split(',')),
                       runtime_lib=getattr(args, 'runtime_lib', None), output_words=count,
                       ncomp_in=segment.ncomp_in, ncomp_out=segment.ncomp_out, poly_degree=n)

    for iteration in range(warmup + 1):
        if iteration == warmup and trace_path is not None:
            os.environ['HEFRA_TRACE_FILE'] = str(trace_path)
        # The runtime helpers open/invoke/close; invocation_wall_ns does not
        # include session construction, host encryption, decryption or warmup.
        result = run(segment.bundle, flat_input, **options)
        words, info = result[0], result[-1]  # CPU also returns an optional host result
        if info.live_allocations or info.validation_bytes_read:
            raise RuntimeError('runtime leaked allocations or read parameter bytes during validation')
    return words, info, segment.compile_s, segment.meta


def format_metrics(info, compile_s, meta):
    fields = ('reserved_vram_bytes', 'h2d_bytes', 'd2h_bytes', 'collective_p2p_bytes',
              'collective_d2h_bytes', 'collective_h2d_bytes')
    return ' '.join([*(f'{k}={meta[k]}' for k in ('target', 'ranks', 'transport', 'catalog')),
                     f'compile_s={compile_s:.3f}', f'steady_exec_ms={info.execution_ns / 1e6:.3f}',
                     f'end_to_end_ms={info.end_to_end_ns / 1e6:.3f}',
                     *(f'{k}={getattr(info, k)}' for k in fields)])


VERIFIER = DEFAULT_CUDA_TARGET.parents[1] / 'tests' / 'test_m2_multigpu_golden.py'


def benchmark_mode(parser, args):
    """Handle deployment before constructing the (potentially large) model."""
    if args.verify_exported:
        if not args.runtime_lib:
            parser.error('--verify-exported requires --runtime-lib or HEFRA_RUNTIME_LIB')
        cmd = [sys.executable, '-IS', str(VERIFIER), '--verify-exported', str(args.verify_exported),
               '--runtime-lib', str(args.runtime_lib)]
        if args.cache_dir:
            cmd.extend(['--evk-cache-dir', str(args.cache_dir)])
        return subprocess.run(cmd, env=dict(os.environ, PATH='')).returncode
    if os.getenv('_HEFRA_TRACE_MEASURED') and (args.export_dir or args.backend == 'plain'):
        parser.error('Runtime profiling needs --backend cpu or --backend cuda, not plain simulation or export only')
    if args.export_dir:
        if args.backend == 'cpu':
            parser.error('--export-dir publishes standalone CUDA packs; select --backend cuda')
        args.backend = 'cuda'
    if args.warmup < 0:
        parser.error('--warmup must be nonnegative')
    return None


def empty_export_dir(path):
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f'use an empty output directory: {root}')
    return root


def _link_or_copy(source, dest):
    """Publish immutable compiler payloads without multiplying disk use across targets."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except FileExistsError:
        # Shared content-addressed files within this originally-empty pack.
        if source.stat().st_size != dest.stat().st_size:
            raise ValueError(f'inconsistent published size: {dest}')
    except OSError as exc:
        import errno
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, dest)


def _digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def publish_wire(root, bundle, store, mount_paths, fmt, *, regenerate=False, case_dir=None):
    """Publish the HVM1 and an independent ParamStore catalog, not executable contracts.

    In regenerate mode the full EVK files stay on the compiler host; their
    logical mount names still bind the *same* PARAM_INDEX ordinals and hashes.
    """
    from hefra.stage2 import inspect_bundle, _native_runtime as rt

    image = bundle.read_bytes()
    report = inspect_bundle(bundle)
    plan = report['plans']['2']
    meta, entries = plan['metadata'], plan['param_index']['entries']
    res = meta['resources']
    assert res['device_kind'] == 'cuda' and meta['residue_format'] == fmt
    code_section = next(r for r in report['toc'] if r['id'] == meta['vm_code_id'])
    off = code_section['offset']
    assert image[off:off+5] == b'HVM1\x02' and image[off+5] in (0, 1)
    index = meta['param_index_id']
    assert index == 9 and (store / 'manifest.json').is_file()
    data, ordinals = rt._catalog(rt._library(), store, image, entries, index, fmt)
    dest = case_dir or bundle.parent
    catalog = dest / 'catalog.hfr'
    if case_dir:
        dest.mkdir(parents=True, exist_ok=False)
        _link_or_copy(bundle, dest / 'model.hefra')
        bundle = dest / 'model.hefra'
        _link_or_copy(store / 'manifest.json', dest / 'params' / 'manifest.json')
    catalog.write_bytes(data)
    mounts = []
    for e, ordinal in zip(entries, ordinals, strict=True):
        scope, key = identity = e['scope'], e['content_id']
        source = Path(mount_paths.get(identity, store / scope / (key + '.bin')))
        if source.stat().st_size != int(e['byte_length']):
            raise ValueError(f'wrong parameter size: {source}')
        if scope == 'evk' and regenerate:
            rel = Path('evk') / (key + '.bin')  # provision_evks already verified the digest
        else:
            if _digest(source) != key:
                raise ValueError(f'wrong parameter digest: {source}')
            if source.is_relative_to(root):
                rel = source.relative_to(root)
            else:
                rel = Path('params') / scope / (key + '.bin')
                _link_or_copy(source, root / rel)
        mounts.append([str(rel), ordinal, rt.wire.binding_format(e, fmt)])
    roots = [int(res[k]) for k in ('arena_bytes', 'workspace_bytes', 'persistent_bytes')]
    return dict(bundle=str(bundle.relative_to(root)), bundle_sha256=sha256(image).hexdigest(),
                catalog=str(catalog.relative_to(root)), mounts=mounts, export_ordinal=1-image[off+5],
                root_bytes=roots + list(map(int, res['slot_bytes'])), logical_ranks=res.get('logical_ranks', [0]),
                ranks=len(res.get('logical_ranks', [0])), output_spans=res.get('output_spans', []),
                transport={None: 0, 'host_staged': 1, 'p2p': 2}[res.get('transport')], target_sm=res['target_sm'])


def finish_pack(root, manifest):
    # A standalone verifier has no repository-relative or Python ABI dependencies.
    shutil.copyfile(VERIFIER, root / VERIFIER.name)
    if any(row['suite'] in ('b1', 'b2', 'b3') for row in manifest['cases']):
        shutil.copyfile(Path(__file__).with_name('_ckks_client.py'), root / '_ckks_client.py')
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def _export_benchmark(root, cases, suite, prepared, samples, seed):
    label = '-'.join((suite, prepared[0].meta['target'], prepared[0].meta['catalog']))
    segments = []
    for s in prepared:
        regen = s.ctx_spec['N'] >= 4096
        dest = root / label / s.meta['name']
        wire = publish_wire(root, s.bundle, s.store, s.mounts, s.fmt, regenerate=regen, case_dir=dest)
        keys = []
        for e in s.evk_records:
            key = s.ids[e['key_name']]
            keys.append(dict(e, expected_sha256=key, byte_length=Path(s.mounts['evk', key]).stat().st_size))
        segments.append(dict(wire, name=s.meta['name'], catalog_name=s.meta['catalog'], target=s.meta['target'],
                             ctx_spec=s.ctx_spec, residue_format=s.fmt, evk_seed=seed, evk_records=keys,
                             evk_mode='regenerate' if regen else 'bundled', input_basis=s.input_basis,
                             input_scale=s.input_scale, output_basis=s.output_basis, output_scale=s.output_scale,
                             compile_s=s.compile_s))
    for i, (x, expected, top1) in enumerate(samples):
        row = dict(name=label if len(samples) == 1 else f'{label}-{i}', suite=suite, input=x.tolist(),
                   segments=[dict(s, expected_slots=ref.tolist()) for s, ref in zip(segments, expected, strict=True)])
        if top1 is not None:
            row['exact_top1'] = int(top1)
        cases.append(row)


def run_compiled(args, suite, slots, models, samples, publish=None):
    """One input/output per leveled model. P02 refresh never enters a traced graph.

    samples are (packed_input, packed_boundary_references, exact_ReLU_class_or_None).
    Only independent references are exported, never decrypted benchmark answers.
    """
    import numpy as np

    trace_paths = _profile_segments(args, models, samples) if publish is None and not args.export_dir else None
    with ExitStack() as stack:
        cache = args.cache_dir or stack.enter_context(tempfile.TemporaryDirectory(prefix='hefra-bench-'))
        if args.export_dir:
            root = empty_export_dir(args.export_dir)
            if Path(cache).resolve().is_relative_to(root):
                raise ValueError('keep the compiler cache outside the export directory')
            publish = (root, [])
        prepared = []
        for name, fn in models:
            s = prepare_segment(args, cache, name, fn, slots, fn.depth)
            stack.callback(s.client.close)
            if s.stats['rotation_steps'] != fn.required_rotations() or fn.depth > 16:
                raise ValueError(f'{name}: rotation/depth contract mismatch')
            prepared.append(s)
        if publish is not None:
            root, cases = publish
            _export_benchmark(root, cases, suite, prepared, samples, args.seed)
            if args.export_dir:
                finish_pack(root, dict(version=1, cases=cases))
            return 0

        traffic_keys = ('h2d_bytes', 'd2h_bytes', 'collective_p2p_bytes', 'collective_d2h_bytes', 'collective_h2d_bytes')
        traffic = dict.fromkeys(traffic_keys, 0)
        peak = poly_agreement = exact_agreement = 0
        worst = elapsed = end_to_end = 0.
        for j, (slots_in, refs, exact_top1) in enumerate(samples):
            for i, (s, ref) in enumerate(zip(prepared, refs, strict=True)):
                # Initial encryption, or host refresh from the ACTUAL previous segment output.
                ct = s.client.encrypt(slots_in, s.input_basis, s.input_scale, nonce=j*len(prepared)+i)
                with _measured_call(trace_paths, j, i) as path:
                    out, info, compile_s, meta = invoke_segment(args, s, ct, trace_path=path)
                slots_in = np.asarray(s.client.decrypt(out, s.output_basis, s.output_scale, ncomp=s.ncomp_out))
                error = float(np.max(np.abs(slots_in - ref)))  # also checks imaginary error and padding
                if not np.isfinite(error):
                    raise ValueError(f'{meta["name"]}: nonfinite CKKS error')
                worst = max(worst, error)
                elapsed += info.execution_ns / 1e6
                end_to_end += info.end_to_end_ns / 1e6
                peak = max(peak, info.reserved_vram_bytes)
                for k in traffic:
                    traffic[k] += getattr(info, k)
                print(f"{meta['name']} N={2*slots} backend={args.backend} rotations={s.stats['rotation_count']} "
                      f"rotation_keys={len(s.stats['rotation_steps'])} plaintexts={s.stats['plaintext_count']} "
                      f"max_abs_error={error:.3e} {format_metrics(info, compile_s, meta)}", flush=True)
            if exact_top1 is not None:
                top = int(np.argmax(slots_in[:10].real))
                poly_top = int(np.argmax(ref[:10]))
                poly_agreement += int(top == poly_top)
                exact_agreement += int(top == exact_top1)
                print(f'sample={j} polynomial_top1={poly_top} ckks_top1={top} exact_relu_top1={exact_top1}')
        if suite == 'b3':
            n = len(samples)
            totals = ' '.join(f'{k}={v/n:.0f}' for k, v in traffic.items())
            print(f'B3 aggregate: steady_exec_ms={elapsed/n:.3f} end_to_end_ms={end_to_end/n:.3f} '
                  f'reserved_vram_bytes={peak} {totals} '
                  f'max_abs_error={worst:.3e} poly_top1_agreement={poly_agreement}/{n} '
                  f'exact_relu_top1_agreement={exact_agreement}/{n}')
        return int(not (worst < 1e-7 and (suite != 'b3' or poly_agreement == len(samples))))
