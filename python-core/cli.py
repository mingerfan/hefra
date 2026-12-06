"""Offline AOT commands. The legacy build-and-run launcher lives in __main__."""
import argparse
from contextlib import chdir
import json
import os
from pathlib import Path
import runpy
import sys

from . import build, layers
from .dsl import FheFunction
from .stage1 import CryptoContext, PrimeCatalog, Profile, compile_stage1, scale_bits
from .stage1.evaluator import Ciphertext, Plaintext, Poly
from .stage1.passes import _SECURITY_BITS
from .stage2.bundle_emit import inspect_bundle
from .stage2.encode_plan import ROUTES
from .stage2.pipeline import compile_stage1_to_bundle, run_bundle


# Fixed primes near the scale ladder, all 1 mod 2**17. Never generate a
# catalog from user input or silently turn off Stage 1's security check.
_PRIMES = {
    "single": (1099510054913, 1099507695617, 1099506515969, 1099504549889, 1099503894529,
               1099503370241, 1099502714881, 1099500617729, 1099499569153, 1099499175937, 1099498258433),
    "dual": (536608769, 536215553, 533463041, 532283393, 531628033, 529924097, 529268737,
             528351233, 526123009, 525729793, 524943361, 524812289, 521011201),
}


def _repo_root():
    if not build.is_packaged_install() and (build.ROOT / "pyproject.toml").is_file():
        return build.ROOT.resolve()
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


def _result(value):
    if isinstance(value, (Ciphertext, Plaintext, Poly)):
        record = dict(context_id=value.ctx.context_id, basis=value.basis, domain=value.domain)
        if isinstance(value, (Ciphertext, Plaintext)):
            record["scale_bits"] = scale_bits(value.scale)
        if isinstance(value, Ciphertext):
            record.update(keyset=value.keyset, components=[p.limbs for p in value.components])
        else:
            record["limbs"] = value.limbs
        return record
    return value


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
        print(f"Plan {name}: {meta['residue_format']}, {meta.get('transport', 'unknown transport')}, {meta['numeric_conclusion']}")
        for label, value in (("H2D bytes", plan["h2d_bytes"]), ("peak VRAM", plan["peak_vram"]),
                             ("library workspace", {d: m.get('library_workspace', 0) for d, m in meta['memory'].items()}),
                             ("encoding routes", plan["encoding_routes"]),
                             ("EVKs", list(plan['evk_requirements'])),
                             ("imports", [i['symbol'] for i in plan['imports']])):
            print(f"  {label}: {json.dumps(value)}")


def main(argv):
    parser = argparse.ArgumentParser(prog="hefra", description="Offline AOT compilation and CPU reference execution.")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_ = commands.add_parser("compile", help="Compile a Python model or a verified Stage 1 artifact")
    compile_.add_argument("input", type=Path)
    mode = compile_.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage1-only", action="store_true", help="Trace trusted Python; raw paths are source-relative")
    mode.add_argument("--plan", type=Path, action="append", metavar="TARGET", help="Target TOML (repeat for a fat bundle)")
    compile_.add_argument("-o", type=Path, dest="output")
    compile_.add_argument("--catalog", choices=("single", "dual"))
    compile_.add_argument("--profile", type=Path)
    compile_.add_argument("--placement", type=Path)
    compile_.add_argument("--plain-encode", choices=(*ROUTES, "auto"))
    compile_.add_argument("--cache-dir", type=Path)
    inspect = commands.add_parser("inspect", help="Check and display a bundle's TOC and Plans")
    inspect.add_argument("bundle", type=Path)
    inspect.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="Run Stage 1 via the CPU reference evaluator (no native dispatch)")
    run.add_argument("bundle", type=Path)
    run.add_argument("--plan", metavar="NAME", help="Select a Plan (default: first in the bundle)")
    run.add_argument("--params", type=Path, help="Reference input/EVK JSON; defaults to the sibling .s1 artifact")
    args = parser.parse_args(argv)
    try:
        if args.command == "compile":
            if args.stage1_only and any(v is not None for v in (args.profile, args.placement, args.plain_encode)):
                compile_.error("--profile, --placement and --plain-encode require --plan")
            if args.plan and args.catalog is not None:
                compile_.error("--catalog requires --stage1-only")
            root = _repo_root()
            source = args.input.resolve()
            out = args.output or _output_path(source, stage1=args.stage1_only, root=root)
            cache = args.cache_dir or _cache_path(root)
            if args.stage1_only:
                _compile_source(source, out.resolve(), cache.resolve(), args.catalog)
            else:
                compile_stage1_to_bundle(source, args.plan, out_path=out, cache_dir=cache,
                                         profile_path=args.profile, placement_path=args.placement,
                                         plain_encode=args.plain_encode or "auto")
            print(out)
        elif args.command == "inspect":
            _inspect(args.bundle, args.json)
        else:
            outputs = run_bundle(args.bundle, plan_name=args.plan, params_path=args.params)
            print(json.dumps([_result(v) for v in outputs], allow_nan=False))
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, SyntaxError, OverflowError) as exc:
        print(f"hefra {args.command}: {exc}", file=sys.stderr)
        return 1
    return 0
