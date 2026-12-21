"""Offline AOT commands. The legacy build-and-run launcher lives in __main__."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import layers
from ._native.loader import is_packaged_install
from .hw import load_query
from .stage2 import inspect_bundle


# Fixed primes near the scale ladder, all 1 mod 2**17. Never generate a
# catalog from user input or silently turn off Stage 1's security check.
_PRIMES = {
    "single": (1099510054913, 1099507695617, 1099506515969, 1099504549889, 1099503894529,
               1099503370241, 1099502714881, 1099500617729, 1099499569153, 1099499175937, 1099498258433),
    "dual": (536608769, 536215553, 533463041, 532283393, 531628033, 529924097, 529268737,
             528351233, 526123009, 525729793, 524943361, 524812289, 521011201),
}


SOURCE_ROOT = Path(__file__).resolve().parents[1]


def _repo_root():
    if not is_packaged_install() and (SOURCE_ROOT / "pyproject.toml").is_file():
        return SOURCE_ROOT
    return None


def _output_path(source, *, stage1, root):
    source = Path(source).resolve()
    filename = source.stem + (".s1" if stage1 else ".hefra")
    if root is None:
        return Path.cwd() / filename
    artifacts = root / "build" / "artifacts"
    if not stage1 and source.is_relative_to(artifacts):
        return source.with_name(filename)
    if source.is_relative_to(root):
        parts = source.relative_to(root).parts
        if len(parts) >= 3 and parts[0] in layers.layer_directories():
            return artifacts.joinpath(*parts[:2], filename)
    return artifacts / "adhoc" / source.stem / filename


def _cache_path(root):
    if root is not None:
        return root / "build" / "cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    if not base.is_absolute():  # XDG specifies that relative overrides are ignored.
        base = Path.home() / ".cache"
    return base / "hefra"


def _catalog(model, requested):
    from .stage1 import CryptoContext, PrimeCatalog, Profile
    from .stage1._native_data import _SECURITY_BITS

    context = model.metadata.get("context")
    if context is not None:
        if not isinstance(context, (CryptoContext, PrimeCatalog)):
            raise ValueError("context= must be a Stage 1 CryptoContext or PrimeCatalog")
        candidates = context.candidates if isinstance(context, PrimeCatalog) else (context,)
        kinds = {c.catalog for c in candidates}
        if len(kinds) != 1 or (requested is not None and kinds != {requested}):
            raise ValueError("--catalog does not match the source's Stage 1 context")
        kind, = kinds
    else:
        kind = requested or "single"
        if model.logN not in (10, 11, 12, 13, 14, 15, 16):
            raise ValueError("no default catalog for this logN; provide context= in @dsl.fhe_func")
        n = 1 << model.logN
        step = 2 if kind == "dual" else 1
        primes = _PRIMES[kind]
        p, modulus, q = primes[-1:], primes[-1], []
        for prime in primes[:-1]:
            if modulus * prime > 1 << _SECURITY_BITS[n]:
                break
            q.append(prime)
            modulus *= prime
        # Keep bottom headroom where it doesn't cost a two-square graph.
        bottom = 2 if kind == "dual" or len(q) >= 4 else 1
        size = bottom + (len(q) - bottom) // step * step
        if size < bottom:
            raise ValueError(f"no secure default {kind} catalog for logN={model.logN}; provide context=")
        q = tuple(q[:size])
        context = CryptoContext(n, q, p, tuple(q[:i] for i in range(bottom, size + 1, step)),
                                tuple(q[i:i+2] for i in range(0, size, 2)), catalog=kind)
    profile = model.metadata.get("profile", Profile(bottom_scale=float(2**(58 if kind == "dual" else 40))))
    if not isinstance(profile, Profile):
        raise ValueError("profile= must be a Stage 1 Profile")
    return context, profile


def _compile_source(source, out, cache, catalog):
    if source.suffix != ".py" or not source.is_file():
        raise ValueError(f"--stage1-only requires a Python source file: {source}")
    from .dsl import FheFunction
    from .stage1 import compile_stage1

    out.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if cache.stat().st_dev != out.parent.stat().st_dev:
        # Stage 1 publishes by hard-linking immutable cache blobs. Still allow
        # output to another volume without falling back to copying the cache.
        cache = None
    old_path = sys.path
    try:
        sys.path = [str(source.parent), *old_path]
        with chdir(source.parent):
            namespace = runpy.run_path(str(source), run_name="__hefra_compile__")
            models = {v for v in namespace.values() if isinstance(v, FheFunction)
                      and v.fn.__globals__.get("__name__") == namespace["__name__"]}
            if len(models) != 1:
                raise ValueError("source must define exactly one @dsl.fhe_func")
            model, = models
            context, profile = _catalog(model, catalog)
            compile_stage1(model, out, context=context, profile=profile, cache_dir=cache)
    finally:
        sys.path = old_path


def _default_store(out, cache):
    # A native PARAM_INDEX catalog is per bundle. Unrelated outputs must not
    # overwrite each other's manifest.json in a shared cache directory.
    return cache / 'params' / sha256(os.fsencode(out.resolve())).hexdigest()


def _compile_bundle(source, out, cache, args):
    if len(args.plan) != 1:
        raise ValueError('select one CPU Plan or one CUDA Plan per bundle')
    target, = args.plan
    if target == Path('cpu'):
        if args.profile or args.placement or args.collective_domain is not None:
            raise ValueError('--profile, --placement and --collective-domain require a target TOML')
        query = None
    else:
        # Pass the complete topology to the native planner. Never pick a host
        # device from a requested GPU/multi-device topology as a fallback.
        query = load_query(target, profile_path=args.profile, placement_path=args.placement)
    if not source.is_dir():
        raise ValueError(f'expected a Stage 1 artifact directory: {source}')
    if out.resolve().is_relative_to(source):
        raise ValueError('bundle output must be outside the Stage 1 artifact')
    ids = json.loads(args.evk_content_ids.read_bytes()) if args.evk_content_ids else None
    if ids is not None and not isinstance(ids, dict):
        raise ValueError('--evk-content-ids requires a JSON object')
    route = args.encode_route or 'auto'
    if route in ('coeff_gpu', 'online_gpu') and (query is None or not any(d.backend == 'cuda' for d in query.devices())):
        raise ValueError(f'{route} requires a GPU backend')
    route = {'offline_rns': 'pt', 'coeff_gpu': 'coeff', 'online_gpu': 'raw'}.get(route, route)
    from .stage2 import compile_stage2
    from .stage2._native_fusion import parse_fusion_args

    fusions = parse_fusion_args(args.stage2_fusion)
    out.parent.mkdir(parents=True, exist_ok=True)
    store = args.param_store or _default_store(out, cache)
    with TemporaryDirectory(dir=out.parent, prefix='.stage2-') as tmp:
        options = {} if args.residue_format is None else {'residue_format': args.residue_format}
        if fusions is not None:
            options['stage2_fusions'] = fusions
        if args.cache_dir is not None:
            options['cache_dir'] = cache
        if args.stage1_sha256 is not None:
            options['expected_stage1_sha256'] = args.stage1_sha256
        bundle = compile_stage2(source, Path(tmp) / 'program.hefra', hw_query=query, encode_route=route,
                                param_store_dir=store, evk_content_ids=ids, num_slots=args.num_slots,
                                slot_bytes=args.slot_bytes, collective_domain=args.collective_domain,
                                parameter_residency=args.parameter_residency or 'streaming',
                                parameter_budget_bytes=args.parameter_budget_bytes, **options)
        bundle.replace(out)
    if args.param_store is None:
        print(f'ParamStore: {store}', file=sys.stderr)


def _run(args):
    # Never derive the allowed imports or trusted digest from a bundle we're
    # about to dlopen. Flat input words and deployment policy come from the caller.
    if args.params is None:
        raise ValueError('native execution requires --params with trusted deployment policy and inputs')
    request = json.loads(args.params.read_bytes())
    required = {'inputs', 'allowlist', 'bundle_sha256', 'residue_format'}
    if not isinstance(request, dict) or not required <= request.keys():
        raise ValueError('--params requires inputs, allowlist, bundle_sha256 and residue_format')
    if args.plan not in (None, 'cpu', 'cuda', '2'):
        raise ValueError(f'unknown Plan: {args.plan}')
    from .stage2._native_runtime import run_cpu_bundle, run_cuda_bundle

    if not isinstance(request['inputs'], list) or not all(isinstance(x, list) for x in request['inputs']):
        raise ValueError('inputs must be an array of flat word vectors')
    if not isinstance(request['allowlist'], list) or not all(isinstance(x, str) for x in request['allowlist']):
        raise ValueError('allowlist must be an array of approved import names')
    uuid = args.cuda_uuid if args.cuda_uuid is not None else request.get('cuda_uuid')
    uuids = request.get('cuda_uuids') if args.cuda_uuids is None else [
        value for token in args.cuda_uuids for value in token.split(',')]
    if uuids is not None and (not isinstance(uuids, list) or not 1 <= len(uuids) <= 64
                              or not all(isinstance(x, str) for x in uuids)):
        raise ValueError('cuda_uuids must be a list of 1..64 full CUDA UUID strings in logical rank order')
    if uuid is not None and uuids is not None:
        raise ValueError('select either cuda_uuid or cuda_uuids, not both')
    runtime_lib = args.runtime_lib if args.runtime_lib is not None else request.get('runtime_lib')
    if args.plan == 'cpu' and (uuid is not None or uuids is not None):
        raise ValueError('cannot select CUDA UUID with --plan cpu')
    if args.plan == 'cpu' and runtime_lib is not None:
        raise ValueError('runtime_lib requires a CUDA deployment')
    gpu = args.plan == 'cuda' or uuid is not None or uuids is not None or runtime_lib is not None
    runner = run_cuda_bundle if gpu else run_cpu_bundle
    shape = {k: request[k] for k in ('poly_degree', 'ncomp_in', 'ncomp_out') if k in request}
    if shape and not gpu:
        raise ValueError('shard geometry requires a CUDA deployment')
    options = dict(cuda_uuid=uuid, cuda_uuids=uuids, runtime_lib=runtime_lib, **shape) if gpu else {}
    summary = request.get('summary')
    result = runner(
        args.bundle, *request['inputs'], bundle_sha256=bytes.fromhex(request['bundle_sha256']),
        residue_format=request['residue_format'], allowlist=tuple(request['allowlist']),
        param_store_dir=request.get('param_store_dir'), output_words=request.get('output_words'),
        summary=summary, allow_research=args.allow_research, **options)
    # CPU retains a None summary slot; CUDA returns just (words, stats) without summary.
    print(json.dumps(result[:1] if summary is None else result[:2], allow_nan=False))


def _inspect(path, as_json):
    report = inspect_bundle(path)
    if as_json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(f"{report['magic']} v1.0: {report['file_bytes']} bytes, {report['toc_count']} TOC entries")
    for entry in report["toc"]:
        print(f"  {entry['id']:3}  {entry['kind']:12}  {entry['length']} bytes")
    for name, plan in report["plans"].items():
        meta = plan["metadata"]
        print(f"Plan {name}: {meta['residue_format']}, {meta['numerical_status']}, {plan['vm_format']}")
        if 'dispatch_format' in plan:
            print(f"  {plan['dispatch_format']} v{plan['dispatch_version']}: {plan['dispatch_sites']} dispatch sites, "
                  f"{plan['dispatch_descriptors']} descriptors, {plan['dispatch_bytes']} bytes")
        print(f"  logical_ranks: {plan['logical_ranks']}, transport: {plan['transport'] or 'none'}")
        if plan['collective_format']:
            print(f"  {plan['collective_format']}: {plan['collective_groups']} collective groups")
        print(f"  resources: {json.dumps(meta['resources'])}")


def main(argv):
    parser = argparse.ArgumentParser(prog="hefra", description="Offline MLIR compilation and native CPU or single-/multi-GPU execution.")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_ = commands.add_parser("compile", help="Compile a Python model or a verified Stage 1 artifact")
    compile_.add_argument("input", type=Path)
    mode = compile_.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage1-only", action="store_true", help="Trace trusted Python; raw paths are source-relative")
    mode.add_argument("--plan", "--target", type=Path, action="append", metavar="TARGET",
                      help="Target TOML (CPU, single GPU, or CUDA collective domain), or 'cpu' for the baseline CPU")
    compile_.add_argument("-o", type=Path, dest="output")
    compile_.add_argument("--catalog", choices=("single", "dual"))
    compile_.add_argument("--profile", type=Path)
    compile_.add_argument("--placement", type=Path)
    compile_.add_argument("--collective-domain", help="Select the ordered CUDA collective domain from the target TOML")
    compile_.add_argument("--encode-route", "--plain-encode",
                          choices=('auto', 'pt', 'coeff', 'raw', 'offline_rns', 'coeff_gpu', 'online_gpu'))
    compile_.add_argument("--residue-format", choices=('canonical_u64_le', 'canonical_u32_le'))
    compile_.add_argument("--num-slots", type=int, help="Maximum number of physical parameter slots")
    compile_.add_argument("--slot-bytes", type=int, help="Maximum byte capacity per physical slot")
    compile_.add_argument("--parameter-residency", choices=('streaming', 'resident', 'auto'),
                          help="CUDA parameter loading: inference (default), Session open, or budgeted placement")
    compile_.add_argument("--parameter-budget-bytes", type=int, help="Maximum total parameter slot bytes per GPU")
    compile_.add_argument("--stage2-fusion", action="append", metavar="NAME=MODE",
                          help="Enable or override a Stage 2 bit-exact fusion pass (repeatable)")
    compile_.add_argument("--param-store", type=Path, help="Directory for this bundle's immutable parameter mounts")
    compile_.add_argument("--evk-content-ids", type=Path, help="JSON mapping logical EVK names to provisioned SHA-256s")
    compile_.add_argument("--inspect", action="store_true", help="Inspect the emitted Stage 2 bundle")
    compile_.add_argument("--cache-dir", type=Path, help="Trusted local cache (including native CUDA coefficient packs)")
    compile_.add_argument("--stage1-sha256", help="Require this independently approved Stage 1 root and verify payloads")
    inspect = commands.add_parser("inspect", help="Check and display a bundle's TOC and Plans")
    inspect.add_argument("bundle", type=Path)
    inspect.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="Invoke a trusted native CPU or CUDA bundle")
    run.add_argument("bundle", type=Path)
    run.add_argument("--allow-research", action="store_true", help="Allow research kernels in this trusted bundle")
    run.add_argument("--plan", metavar="NAME", help="Select the single Plan ('cpu', 'cuda', or ID 2)")
    pins = run.add_mutually_exclusive_group()
    pins.add_argument("--cuda-uuid", help="Pin one full NVIDIA GPU UUID")
    pins.add_argument("--cuda-uuids", nargs='+', metavar='UUID', help="Full GPU UUIDs in logical rank order, "
                      "space- or comma-separated (default: visible exact-SM matches in driver order)")
    run.add_argument("--runtime-lib", type=Path, help="Trusted standalone CUDA runtime (default: HEFRA_RUNTIME_LIB)")
    run.add_argument("--params", type=Path, help="Trusted JSON: inputs (flat word vectors), bundle_sha256 (hex), "
                     "residue_format, allowlist; optionally param_store_dir, output_words, summary, runtime_lib, "
                     "cuda_uuid or cuda_uuids, poly_degree, ncomp_in, ncomp_out")
    args = parser.parse_args(argv)
    try:
        if args.command == "compile":
            if args.stage1_only and any((args.profile, args.placement, args.collective_domain is not None,
                                         args.encode_route, args.param_store,
                                         args.residue_format, args.inspect, args.evk_content_ids,
                                         args.num_slots is not None, args.slot_bytes is not None,
                                         args.parameter_residency, args.parameter_budget_bytes is not None,
                                         args.stage2_fusion, args.stage1_sha256 is not None)):
                compile_.error("Stage 2 options require --plan/--target")
            if args.plan and args.catalog is not None:
                compile_.error("--catalog requires --stage1-only")
            root = _repo_root()
            source = args.input.resolve()
            out = args.output or _output_path(source, stage1=args.stage1_only, root=root)
            cache = args.cache_dir or _cache_path(root)
            if args.stage1_only:
                _compile_source(source, out.resolve(), cache.resolve(), args.catalog)
            else:
                _compile_bundle(source, out, cache, args)
                if args.inspect:
                    _inspect(out, False)
            print(out)
        elif args.command == "inspect":
            _inspect(args.bundle, args.json)
        else:
            _run(args)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, SyntaxError, OverflowError,
            KeyError, subprocess.CalledProcessError) as exc:
        print(f"hefra {args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
