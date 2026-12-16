"""Launch one Hefra workload in a child process, then report its Runtime traces."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import webbrowser

from .. import __version__
from ..layers import layer_by_dir
from .loader import installed_bundle_root, is_packaged_install, status
from .manifest import read_bundle_manifest_raw
from .profile_outputs import process, render, write_json


_REPORT_ROOT = Path('build/profiler')


def _parser():
    p = argparse.ArgumentParser(
        prog='hefra profile', allow_abbrev=False,
        usage='%(prog)s [options] DIRECTORY|SCRIPT [args...]\n       %(prog)s [options] -- COMMAND [args...]\n'
              '       %(prog)s view TRACE|DIRECTORY | list TARGET | doctor',
        description='Profile Hefra Runtime invocations. Place launcher flags BEFORE the target. '
                    'Directories run their run.py via the normal Hefra extension launcher.')
    p.add_argument('-o', '--output', type=Path,
                   help=f'new or empty result directory (default: {_REPORT_ROOT}/<target>/<time>)')
    p.add_argument('--mode', choices=('auto', 'runtime', 'full'), default='auto',
                   help='auto: CUPTI for CUDA, host only for CPU; runtime: host only; full: request CUPTI')
    p.add_argument('--device', choices=('cpu', 'cuda'), help='backend hint for programs without --backend/--plan')
    p.add_argument('--sm', type=int, help='CUDA architecture for a source build (otherwise infer from target or driver)')
    p.add_argument('--runtime-lib', type=Path, help='trusted prebuilt standalone Runtime, passed via HEFRA_RUNTIME_LIB')
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--invoke', type=int, help='absolute invocation, including warmups (1-based)')
    choice.add_argument('--segment', help='only measured executions of this native benchmark segment')
    p.add_argument('--events', type=int, help='Runtime event buffer capacity per capture (1..8388608)')
    p.add_argument('--trace-only', action='store_true', help='skip HTML generation')
    p.add_argument('--processor', help='optional local Perfetto trace_processor_shell instead of built-in reader')
    p.add_argument('--open', action='store_true', help='open local HTML in a browser')
    for option in ('--dialects', '--passes', '--extensions', '--extra-ext'):
        p.add_argument(option, action='append' if option == '--extra-ext' else 'store',
                       help='forward to the Hefra script launcher')
    p.add_argument('command', nargs=argparse.REMAINDER)
    return p


def _hint(argv, option):
    """Read a known deployment hint without consuming or rewriting any target args."""
    value = None
    for i, arg in enumerate(argv):
        if arg == '--':
            break
        if arg.startswith(option + '='):
            value = arg.split('=', 1)[1]
        elif arg == option and i + 1 < len(argv):
            value = argv[i+1]
    return value


def _script(path):
    path = Path(path).expanduser()
    if path.is_dir():
        path /= 'run.py'
    if not path.is_file():
        raise ValueError(f'no script at {path}; use -- COMMAND for an external program')
    # Keep the lexical path: the regular launcher checks symlinked layer roots.
    return path.absolute()


def _key(script):
    if script.parent.parent.name in layer_by_dir():
        return Path(script.parent.parent.name, script.parent.name)
    name = script.parent.name if script.name == 'run.py' and script.parent.name else script.stem
    return Path('scripts', name if name not in ('.', '..') else script.name)


def _destination(output, key):
    if output is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%fZ')
        output = _REPORT_ROOT / key / stamp
    output = output.expanduser().absolute()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'use a new or empty output directory, not {output}')
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    # An empty directory may already exist. Refuse concurrent owners too.
    (output / 'metadata.json').touch(exist_ok=False)
    return output


def _command(args):
    external = args.command[0] == '--'
    flags = []
    for opt in ('dialects', 'passes', 'extensions'):
        if value := getattr(args, opt):
            flags += ['--' + opt, value]
    for ext in args.extra_ext or ():
        flags += ['--extra-ext', ext]
    rest = args.command[1:]
    if external:
        if flags or not rest:
            raise ValueError('expected -- COMMAND [args...] without Hefra build flags')
        name = Path(rest[0]).name
        if name in ('', '.', '..'):
            raise ValueError('invalid command name')
        return rest, Path('commands', name)
    script = _script(args.command[0])
    return [sys.executable, '-m', 'hefra', *flags, str(script), *rest], _key(script)


def _bundled_profiler():
    root = installed_bundle_root()
    return root is not None and read_bundle_manifest_raw(root)['runtime_profiler']


def _configure(args):
    """Set only child variables. Never replace an application's explicitly selected DSO."""
    env = os.environ.copy()
    argv = args.command[1:]
    backend = _hint(argv, '--backend') or _hint(argv, '--plan')
    target_lib = _hint(argv, '--runtime-lib')
    if target_lib and args.runtime_lib and Path(target_lib).resolve() != args.runtime_lib.resolve():
        raise ValueError('conflicting --runtime-lib paths; specify the Runtime only once')
    runtime = args.runtime_lib or target_lib or env.get('HEFRA_RUNTIME_LIB')
    if args.device and backend in ('cuda', 'cpu') and args.device != backend:
        raise ValueError('--device conflicts with the target backend')
    if args.device or backend in ('cuda', 'cpu'):
        cuda = (args.device or backend) == 'cuda'
    else:
        cuda = bool(runtime or args.sm or args.mode == 'full' or any(
            _hint(argv, key) for key in ('--cuda-uuid', '--cuda-uuids', '--verify-exported')))
    if not cuda and (args.sm or args.mode == 'full'):
        raise ValueError('CPU targets support --mode runtime, not --sm or --mode full')
    gpu = cuda and args.mode != 'runtime'
    for key in ('HEFRA_TRACE_SERIES', 'HEFRA_TRACE_INVOKE', '_HEFRA_TRACE_SEGMENT', '_HEFRA_TRACE_MEASURED',
                'HEFRA_TRACE_FILE', 'HEFRA_TRACE_EVENTS'):
        env.pop(key, None)
    if cuda:
        if not runtime:
            if is_packaged_install():
                raise ValueError('installed Hefra needs a prebuilt CUDA Runtime: supply --runtime-lib or HEFRA_RUNTIME_LIB')
            from .._build.profile_runtime import build_runtime
            runtime, toolkit = build_runtime(_hint(argv, '--target'), args.sm, gpu)
            # CUPTI is dlopened; on older toolkits it is outside the normal
            # libcudart path. Add existing SDK paths to this child only.
            paths = [toolkit / 'lib64', toolkit / 'extras/CUPTI/lib64']
            libs = [str(p) for p in paths if p.is_dir()]
            if libs:
                env['LD_LIBRARY_PATH'] = ':'.join([*libs, *([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else [])])
        path = Path(runtime).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f'not a Runtime library: {path}')
        env['HEFRA_RUNTIME_LIB'] = str(path)
        status(f'Standalone CUDA Runtime: {path}')
    else:
        if args.runtime_lib:
            raise ValueError('CPU Python targets use the bundled host registry, not --runtime-lib')
        if args.command[0] != '--' and is_packaged_install() and not _bundled_profiler():
            raise ValueError('this wheel has no bundled CPU recorder; use a profiling-enabled wheel or an editable '
                             'checkout. For standalone deployments use -- COMMAND with an instrumented Runtime.')
        env['HEFRA_ENABLE_PROFILER'] = '1'
    env['HEFRA_TRACE_GPU'] = '1' if gpu else '0'
    if args.events is not None:
        env['HEFRA_TRACE_EVENTS'] = str(args.events)
    if args.invoke is not None:
        env['HEFRA_TRACE_INVOKE'] = str(args.invoke)
    else:
        if _hint(argv, '--verify-exported'):
            # Single-session M2 and legacy verifiers warm up once. The current
            # B1–B3 verifier sets individual capture paths for its segments.
            env['HEFRA_TRACE_INVOKE'] = '2'
        env['_HEFRA_TRACE_MEASURED'] = '1'
        if args.segment:
            env['_HEFRA_TRACE_SEGMENT'] = args.segment
    return env, cuda, gpu


def _run(args):
    command, key = _command(args)
    env, cuda, gpu = _configure(args)
    directory = _destination(args.output, key)
    status(f'Profile directory: {directory}')
    env['HEFRA_TRACE_FILE'] = str(directory / 'trace.pftrace')
    # Do not persist the command line, environment or input data in a shareable report.
    meta = dict(version=__version__, target=key.as_posix(), device='cuda' if cuda else 'cpu',
                mode='full' if gpu else 'runtime', invoke=args.invoke, segment=args.segment,
                started_utc=datetime.now(timezone.utc).isoformat(), complete=False)
    write_json(directory / 'metadata.json', meta)
    code = subprocess.run(command, env=env).returncode
    meta['exit_code'] = code
    write_json(directory / 'metadata.json', meta)
    if code:
        status(f'Program exited with {code}; any traces were kept in {directory}')
        return 128 - code if code < 0 else code
    ok = process(directory, 'Hefra · ' + key.name, args.processor, metadata=meta, trace_only=args.trace_only)
    meta['complete'] = ok
    write_json(directory / 'metadata.json', meta)
    if args.open:
        webbrowser.open((directory / 'index.html').as_uri())
    return 0 if ok else 1


def _history(target):
    root = _REPORT_ROOT / _key(_script(target))
    paths = sorted(root.glob('*/summary.json'), reverse=True)
    if not paths:
        raise ValueError(f'no reports under {root}')
    return [p.parent for p in paths]


def _view(argv):
    parser = argparse.ArgumentParser(prog='hefra profile view')
    parser.add_argument('target', type=Path, help='trace, profile directory, or native target (latest result)')
    parser.add_argument('-o', '--output', type=Path, help='HTML path for a single trace')
    parser.add_argument('--processor')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args(argv)
    path = args.target.expanduser().absolute()
    if path.suffix == '.py' or (path / 'run.py').is_file():
        path = _history(path)[0].absolute()
    if path.is_dir():
        if args.output:
            parser.error('use -o only with a single .pftrace file')
        output = path / 'index.html'
        meta = path / 'metadata.json'
        info = json.loads(meta.read_text(encoding='utf-8')) if meta.is_file() else {}
        if not isinstance(info, dict):
            raise ValueError('invalid profile metadata')
        target = info.get('target')
        title = Path(target).name if isinstance(target, str) else path.name
        ok = process(path, 'Hefra · ' + title, args.processor, metadata=info)
    else:
        output = args.output.absolute() if args.output else path.with_suffix('.html')
        ok = not render(path, output, 'Hefra · ' + path.stem, args.processor)['problems']
        status(f'Report: {output}')
    if args.open:
        webbrowser.open(output.as_uri())
    return 0 if ok else 1


def _doctor():
    packaged = is_packaged_install()
    print('Hefra:', __version__, 'wheel' if packaged else 'editable checkout')
    print('Report: built-in offline reader; optional Perfetto:', shutil.which('trace_processor_shell') or 'not on PATH')
    print('CPU recorder:', ('bundled' if _bundled_profiler() else 'not in this wheel') if packaged else 'automatic build')
    print('CUDA Runtime:', os.getenv('HEFRA_RUNTIME_LIB') or ('supply --runtime-lib' if packaged else 'automatic build'))
    if not packaged:
        for tool in ('cmake', 'nvcc'):
            print(f'{tool}:', shutil.which(tool) or 'not on PATH')
    for lib in ('libcuda.so.1', 'libcupti.so.13', 'libcupti.so.12', 'libcupti.so'):
        try:
            ctypes.CDLL(lib)
        except OSError:
            print(lib + ': not found')
        else:
            print(lib + ': loadable')
    return 0


def main(argv):
    parser = _parser()
    try:
        if argv[:1] == ['view']:
            return _view(argv[1:])
        if argv == ['doctor']:
            return _doctor()
        if argv[:1] == ['list']:
            if len(argv) != 2:
                parser.error('expected list TARGET')
            for path in _history(argv[1]):
                print(path)
            return 0
        args = parser.parse_args(argv)
        if not args.command:
            parser.error('provide a directory, a script, or -- COMMAND')
        if args.invoke is not None and not 1 <= args.invoke < 2**32:
            parser.error('--invoke must be a positive uint32')
        if args.segment is not None and not args.segment.strip():
            parser.error('--segment must be a nonempty name')
        if args.events is not None and not 1 <= args.events <= 8388608:
            parser.error('--events must be in 1..8388608')
        if args.sm is not None and not 10 <= args.sm <= 999:
            parser.error('--sm must be numeric, e.g. --sm 80')
        if args.open and args.trace_only:
            parser.error('--open cannot be combined with --trace-only')
        return _run(args)
    except (OSError, ValueError, RuntimeError, csv.Error, subprocess.CalledProcessError) as error:
        status(f'Profile failed: {error}')
        return 1
