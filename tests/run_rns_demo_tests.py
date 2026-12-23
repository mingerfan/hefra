"""Explicitly authorized, in-process pytest driver for the private demo profile.

From the checkout, use hefra --extra-ext benchmarks/rns_fusion_demo followed
by this script, --allow-research --out NEW_DIR -q -rs and the test path.
Without --pins the matrix leaves unapproved observations for independent
review and FAILS at execution (NOT_RUN). Run a fresh build with --pins FILE
outside NEW_DIR; never approve the build under test from its own observations.
The approval JSON has keys approved_roots and approved_cpu, matching the
independently reviewed roots and cpu maps (including parameter file hashes).
Use separate approvals and output directories for each matrix. --baseline
points at a prior no-core-change run for artifact byte comparisons.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


class Evidence:
    def __init__(self, options):
        self.options = options
        self.skips = []

    def pytest_configure(self, config):
        config.rns_demo = self.options

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skips.append(report.nodeid)
        if report.when != 'call' and report.passed:
            return
        record = dict(test=report.nodeid, phase=report.when, result=report.outcome)
        if not report.passed:
            record['reason'] = str(report.longrepr)
        with (self.options.out / 'tests.jsonl').open('a') as stream:
            print(json.dumps(record), file=stream)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--allow-research', action='store_true', required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pins', type=Path)
    parser.add_argument('--baseline', type=Path)
    args, rest = parser.parse_known_args(argv)
    if not rest or not __debug__ or os.environ.get('HEFRA_TEST_NATIVE') != '1':
        parser.error('supply pytest paths, HEFRA_TEST_NATIVE=1 and an interpreter without -O')
    if os.environ.get('HEFRA_COMPILER_BACKEND') != 'native':
        parser.error('set HEFRA_COMPILER_BACKEND=native')
    if args.pins is not None:
        args.pins = args.pins.resolve(strict=True)
    if args.baseline is not None:
        args.baseline = args.baseline.resolve(strict=True)
    if args.out is None:
        args.out = Path(tempfile.mkdtemp(prefix='rns-demo-'))
    else:
        args.out = args.out.resolve()
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f'RNS demo evidence: {args.out}', flush=True)

    import pytest
    from hefra.bench.rns_fusion_demo import register_passes
    register_passes()
    evidence = Evidence(args)
    status = pytest.main(rest, plugins=[evidence])
    if evidence.skips:
        print('NOT_RUN:', *evidence.skips, file=sys.stderr)
        return status or 1
    return status


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
