"""B4.6.5: explicit Re(x) refresh for Q43/P11 and P12. Never a complex identity."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._single_track_driver import empty_export_dir
from benchmarks.ckks_bootstrap import q34, run, wide


def compile_graph(root, scheme, k, *, automatic=False):
    from hefra.bench import ckks_bootstrap
    from hefra.dsl import fhe_func, fhe
    from hefra.stage1 import compile_stage1, verify_rns_artifact
    ckks_bootstrap.register_passes()
    ty = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale={q34.SCALE:.17e}:f64>'

    @fhe_func(logN=16, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        return fhe.bootstrap(x, target_level=None if automatic else 21, real_projection=True)

    a = compile_stage1(graph, root, context=wide.context(scheme),
                       bootstrap_passes=[f'bench-ckks-bootstrap-s2c-real{{k={k}}}'], allow_research=True)
    return verify_rns_artifact(a.root, allow_research=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schemes', choices=('q43p11', 'q43p12'), nargs='+', default=['q43p11'])
    parser.add_argument('--k', type=int, choices=(12, 17), nargs='+', default=[17],
                        help='K17/D30 spans the H32 carry bound; K12/D22 is a tail-sensitive comparison')
    parser.add_argument('--automatic', action='store_true')
    parser.add_argument('--pattern', choices=('real', 'mixed', 'imaginary', 'corners', 'zeros'), default='real')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--slot-seed', type=int, default=41)
    parser.add_argument('--nonce', type=int, default=43)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report-json', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', nargs='+', type=Path, default=[])
    run.placement_args(parser)
    args = parser.parse_args()
    placement = run.placement_options(parser, args)
    if not __debug__ or bool(args.export_dir) != bool(args.targets):
        parser.error('enable assertions and supply --export-dir together with --targets')
    for seq in (args.schemes, args.k, [t.stem for t in args.targets]):
        if len(set(seq)) != len(seq):
            parser.error('duplicate experiment')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    rows, exports = [], []
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache_dir.resolve() if args.cache_dir else Path(tmp)
        if root and cache.is_relative_to(root):
            parser.error('keep compiler cache outside export')
        for scheme in args.schemes:
            for k in args.k:
                with tempfile.TemporaryDirectory(dir=tmp) as work:
                    start = perf_counter()
                    a = compile_graph(Path(work)/'graph.s1', scheme, k, automatic=args.automatic)
                    pair, bundles = q34.paired_execution(Path(work), cache, a, perf_counter()-start, 32, args.seed,
                                                         args.slot_seed, args.nonce, root, args.targets, placement,
                                                         args.pattern, real_k=k)
                rows.extend(pair)
                exports.extend(bundles)
    if args.report_json:
        args.report_json.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    if root:
        run.publish(root, exports)


if __name__ == '__main__':
    main()
