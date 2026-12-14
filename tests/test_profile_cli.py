"""The launcher is usable offline; native integration is opt-in via HEFRA_TRACE_TEST_BUILD."""

from contextlib import chdir, redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from hefra import __main__ as launcher
from hefra._native import profile_cli as cli
from hefra._build.profile_runtime import target_sms


ROOT = Path(__file__).resolve().parents[1]


class ProfileCliTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(mock.patch.dict(os.environ, {'HEFRA_RUNTIME_LIB': '', 'CUDA_VISIBLE_DEVICES': 'GPU-test',
                                                       'HEFRA_TRACE_FILE': 'parent.pftrace', 'HEFRA_TRACE_SERIES': '1'}))
        self.script = self.root / 'benchmarks' / 'custom' / 'run.py'
        self.script.parent.mkdir(parents=True)
        self.script.touch()

    def test_directory_or_script_reuses_hefra_and_preserves_args(self):
        for path in [self.script.parent, self.script]:
            args = cli._parser().parse_args(['--mode', 'runtime', '--extra-ext', 'examples/cse_demo',
                                             str(path), '--mode', 'private', '-o', 'arg with space', '--backend=cpu'])
            command, key = cli._command(args)
            self.assertEqual(command, [sys.executable, '-m', 'hefra', '--extra-ext', 'examples/cse_demo',
                                       str(self.script), '--mode', 'private', '-o', 'arg with space', '--backend=cpu'])
            self.assertEqual(key, Path('benchmarks/custom'))
            env, cuda, gpu = cli._configure(args)
            self.assertFalse(cuda or gpu)
            self.assertEqual(env['HEFRA_ENABLE_PROFILER'], '1')
            self.assertEqual(env['_HEFRA_TRACE_MEASURED'], '1')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-test')
            self.assertNotIn('HEFRA_TRACE_SERIES', env)
            self.assertEqual(os.environ['HEFRA_TRACE_FILE'], 'parent.pftrace')

    def test_cuda_autobuild_external_and_wheel(self):
        lib = self.root / 'libhefra_runtime.so'
        lib.touch()
        argv = ['--', 'python', '-IS', 'check.py', '--verify-exported', 'pack', '--target', 'mesh.toml']
        args = cli._parser().parse_args(argv)
        self.assertEqual(cli._command(args)[0], argv[1:])
        with mock.patch('hefra._build.profile_runtime.build_runtime', return_value=(lib, self.root)) as build:
            env, cuda, gpu = cli._configure(args)
            self.assertTrue(cuda and gpu)
            self.assertEqual(env['HEFRA_RUNTIME_LIB'], str(lib))
            self.assertEqual(env['HEFRA_TRACE_INVOKE'], '2')
            build.assert_called_once_with('mesh.toml', None, True)
            with mock.patch.object(cli, 'is_packaged_install', return_value=True):
                with self.assertRaisesRegex(ValueError, 'prebuilt'):
                    cli._configure(args)
                args = cli._parser().parse_args(['--mode', 'runtime', '--runtime-lib', str(lib), '--invoke', '7', *argv])
                env, cuda, gpu = cli._configure(args)
                self.assertTrue(cuda and not gpu)
                self.assertEqual(env['HEFRA_TRACE_INVOKE'], '7')
                self.assertNotIn('_HEFRA_TRACE_MEASURED', env)
                build.assert_called_once()
        self.assertEqual(target_sms(str(ROOT / 'targets/2x_v100_pcie.toml')), [70])

    def test_wheel_cpu_capability_only_applies_to_bundled_runtime(self):
        with mock.patch.object(cli, 'is_packaged_install', return_value=True), \
                mock.patch.object(cli, '_bundled_profiler', return_value=False):
            with self.assertRaisesRegex(ValueError, 'no bundled CPU recorder'):
                cli._configure(cli._parser().parse_args([str(self.script)]))
            env, cuda, gpu = cli._configure(cli._parser().parse_args(['--', 'standalone']))
            self.assertFalse(cuda or gpu)
            self.assertEqual(env['HEFRA_TRACE_GPU'], '0')

    def test_exported_plan_in_isolated_python(self):
        verifier = ROOT / 'tests/test_m2_multigpu_golden.py'
        code = '''
import os, runpy, sys
from pathlib import Path
profile = runpy.run_path(sys.argv[1])['_profile_exported']
row = {'segments': [{'name':'stem'}, {'name':'head'}]}
with profile(row, repeat=3, phase_timing=True) as paths:
    assert paths == {1: Path('trace.pftrace')}
    assert 'HEFRA_TRACE_INVOKE' not in os.environ and 'HEFRA_TRACE_FILE' not in os.environ
    assert os.environ['HEFRA_TRACE_SERIES'] == '1'
assert os.environ['HEFRA_TRACE_INVOKE'] == '2' and os.environ['HEFRA_TRACE_FILE'] == 'trace.pftrace'
assert 'HEFRA_TRACE_SERIES' not in os.environ and 'hefra' not in sys.modules
'''
        env = dict(os.environ, _HEFRA_TRACE_MEASURED='1', _HEFRA_TRACE_SEGMENT='head',
                   HEFRA_TRACE_FILE='trace.pftrace', HEFRA_TRACE_INVOKE='2', PATH='')
        env.pop('HEFRA_TRACE_SERIES')
        subprocess.run([sys.executable, '-IS', '-c', code, str(verifier)], env=env, check=True)
        self.assertEqual(json.loads(Path('segments.json').read_bytes()), [dict(sample=0, segment='head', invoke=10)])

    def test_default_report_directory_and_history(self):
        out = cli._destination(None, cli._key(self.script))
        self.assertEqual(out.parent, self.root / 'build/profiler/benchmarks/custom')
        (out / 'summary.json').write_text('{}')
        self.assertEqual(cli._history(self.script.parent), [out.relative_to(self.root)])
        self.assertEqual(cli._destination(Path('custom-output'), cli._key(self.script)), self.root / 'custom-output')

    def test_no_trace_child_failure_and_stale_output(self):
        out = self.root / 'capture'
        args = ['profile', '-o', str(out), '--', sys.executable, '-c']
        self.assertEqual(launcher.main([*args, 'pass']), 1)
        self.assertIn('no trace', self.err.getvalue())
        self.assertFalse((out / 'index.html').exists())
        (out / 'trace.pftrace').write_bytes(b'previous run')
        self.assertEqual(launcher.main([*args, 'raise SystemExit(7)']), 1)
        self.assertEqual((out / 'trace.pftrace').read_bytes(), b'previous run')
        self.assertEqual(launcher.main(['profile', '--', sys.executable, '-c', 'raise SystemExit(7)']), 7)
        for flags in (['--invoke', '0'], ['--events', '8388609'], ['--invoke', '2', '--segment', 'head']):
            with self.assertRaises(SystemExit):
                cli.main([*flags, str(self.script)])

    def test_measured_plan_preserves_boundaries(self):
        from benchmarks._single_track_driver import _measured_call, _profile_segments
        args = mock.Mock(warmup=2)
        models = [('stem', None), ('head', None)]
        with mock.patch.dict(os.environ, {'_HEFRA_TRACE_MEASURED': '1', '_HEFRA_TRACE_SEGMENT': 'head',
                                          'HEFRA_TRACE_FILE': str(self.root / 'trace.pftrace')}):
            os.environ.pop('HEFRA_TRACE_SERIES', None)
            paths = _profile_segments(args, models, [1, 2])
            self.assertEqual(list(paths), [(0, 1), (1, 1)])
            self.assertEqual([r['invoke'] for r in json.loads((self.root / 'segments.json').read_text())], [6, 12])
            with _measured_call(paths, 0, 0) as trace:
                self.assertIsNone(trace)
                self.assertNotIn('HEFRA_TRACE_FILE', os.environ)
            with self.assertRaisesRegex(RuntimeError, 'aborted'):
                with _measured_call(paths, 1, 1) as trace:
                    self.assertEqual(trace.name, 'trace-0002.pftrace')
                    self.assertEqual(os.environ['HEFRA_TRACE_SERIES'], '1')
                    raise RuntimeError('aborted')
            self.assertNotIn('HEFRA_TRACE_SERIES', os.environ)
            self.assertEqual(os.environ['HEFRA_TRACE_FILE'], str(self.root / 'trace.pftrace'))

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_TEST_BUILD'), 'requires standalone CTest')
    def test_real_external_cpu_trace_view_and_failures(self):
        build = ROOT / os.environ['HEFRA_TRACE_TEST_BUILD']
        cmd = ['--', str(build / 'test_session_cpu'), str(build / 'libtest_session_cpu_image.so')]
        self.assertEqual(cli.main(['--trace-only', '-o', 'demo', *cmd]), 0, self.err.getvalue())
        self.assertFalse(Path('demo/index.html').exists())
        self.assertTrue(json.loads(Path('demo/summary.json').read_text())['complete'])
        self.assertEqual(cli.main(['view', 'demo']), 0)
        self.assertIn('执行时间线', Path('demo/index.html').read_text())
        self.assertEqual(cli.main(['--invoke', '99999', *cmd]), 1)
        for name in ('failure', 'overflow'):
            self.assertEqual(cli.main(['view', str(build / f'{name}.pftrace'), '-o', f'{name}.html']), 1)
            self.assertTrue(Path(name + '.html').is_file())

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_TEST_BUILD'), 'requires standalone CTest')
    def test_session_phase_timing_matches_second_inspection_delta(self):
        from hefra._native.profile_trace import read_trace

        build = ROOT / os.environ['HEFRA_TRACE_TEST_BUILD']
        trace = self.root / 'trace.pftrace'
        env = dict(os.environ, HEFRA_TRACE_FILE=str(trace), HEFRA_TRACE_INVOKE='2', HEFRA_TRACE_GPU='0',
                   HEFRA_TRACE_SERIES='0', HEFRA_TRACE_EVENTS='8192')
        output = subprocess.check_output([build / 'test_session_multi_gpu', build / 'libtest_multi_cpu_image.so',
                                          '--profile-phases'], env=env)
        execution, wall = map(int, output.split())
        self.assertEqual(cli.main(['view', '.']), 0, self.err.getvalue())
        capture, = json.loads(Path('summary.json').read_text())['captures']
        p = capture['phases']
        self.assertEqual((p['execution']['ns'], p['invoke']['ns']), (execution, wall))
        self.assertEqual(p['download']['ns'], wall - execution)
        self.assertLessEqual(p['vm_initialization']['ns'], p['initialization']['ns'])
        self.assertLess(p['initialization']['ranges'][0][1], p['invoke']['ranges'][0][0])
        events = [e for lane in read_trace(trace)['lanes'] for e in lane['events']]
        inputs = [e for e in events if e['name'] == 'CPU copy / Input']
        self.assertEqual(len(inputs), 3)
        self.assertEqual(p['upload']['ranges'], [[p['invoke']['ranges'][0][0], max(e['t'] + e['d'] for e in inputs)]])
        self.assertEqual(sum(e['name'] == 'Download' for e in events), 15)
        self.assertEqual(p['compute']['ns'] + p['upload']['ns'], execution)

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_TEST_BUILD'), 'requires standalone CTest')
    def test_history_selection_integrity_and_output_safety(self):
        build = ROOT / os.environ['HEFRA_TRACE_TEST_BUILD']
        out = cli._destination(None, cli._key(self.script))
        trace = out / 'trace.pftrace'
        shutil.copyfile(build / 'workers.pftrace', trace)
        original = trace.read_bytes()
        meta = out / 'metadata.json'
        meta.write_text(json.dumps(dict(mode='full', exit_code=0)))
        self.assertEqual(cli.main(['view', str(out)]), 1)
        self.assertIn('requested GPU capture unavailable', self.err.getvalue())
        self.assertEqual(cli._history(self.script.parent), [out.relative_to(self.root)])
        meta.write_text(json.dumps(dict(mode='runtime', exit_code=3)))
        self.assertEqual(cli.main(['view', str(self.script)]), 1)
        self.assertFalse(json.loads((out / 'summary.json').read_bytes())['complete'])
        meta.write_text(json.dumps(dict(mode='runtime', exit_code=0)))
        self.assertEqual(cli.main(['view', str(self.script.parent)]), 0)
        self.assertEqual(cli.main(['view', str(trace), '-o', str(trace)]), 1)
        Path('alias.html').symlink_to(trace)
        self.assertEqual(cli.main(['view', str(trace), '-o', 'alias.html']), 1)
        self.assertEqual(trace.read_bytes(), original)

    def test_segment_bandwidth_pools_bytes_and_device_time(self):
        from hefra._native import profile_outputs

        def capture(i):
            args = dict(invocation=str(i), status='0', runtime_dropped='0', gpu_dropped='0', gpu_unattributed='0')
            return dict(file='trace', span=100, incomplete=0, waterlines=[], lanes=[
                dict(name='00 Session', events=[dict(name='Invoke', t=0, d=100, args=args)]),
                dict(name='30 GPU 0 / S1', events=[dict(name='H2D', t=0, d=10*i, args=dict(kind='copy', bytes='120'))])])

        Path('segments.json').write_text(json.dumps([dict(segment='part', sample=i-1, invoke=i) for i in (1, 2)]))
        for i in (1, 2):
            Path(f'trace-{i:04d}.pftrace').write_bytes(b'trace')
        with mock.patch.object(profile_outputs, '_read', side_effect=[capture(1), capture(2)]):
            self.assertTrue(profile_outputs.process(Path('.'), 'test', metadata={}))
        summary = json.loads(Path('summary.json').read_text())
        self.assertEqual([r['bandwidth_by_size'][0]['avg_gb_s'] for r in summary['captures']], [12, 6])
        row, = summary['bandwidth_by_size']
        self.assertEqual((row['count'], row['total_bytes'], row['duration_ns'], row['avg_gb_s']), (2, 240, 30, 8))
        self.assertIn('8 GB/s', Path('index.html').read_text())

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_TEST_BUILD'), 'requires standalone CTest')
    def test_segment_index_and_missing_trace(self):
        build = ROOT / os.environ['HEFRA_TRACE_TEST_BUILD']
        manifest = [dict(segment=name, sample=0, invoke=2 * i) for i, name in enumerate(['<stem>', 'head'], 1)]
        Path('segments.json').write_text(json.dumps(manifest))
        shutil.copyfile(build / 'series-1.pftrace', 'trace-0001.pftrace')
        self.assertEqual(cli.main(['view', '.']), 1)
        self.assertFalse(Path('index.html').exists())
        shutil.copyfile(build / 'series-2.pftrace', 'trace-0002.pftrace')
        self.assertEqual(cli.main(['view', '.']), 0)
        index = Path('index.html').read_text()
        self.assertIn('&lt;stem&gt;', index)
        self.assertIn('href="trace-0002.html"', index)
        self.assertEqual(len(json.loads(Path('summary.json').read_text())['captures']), 2)
        Path('metadata.json').write_text(json.dumps(dict(segment='head')))
        self.assertEqual(cli.main(['view', '.']), 1)
        self.assertIn('expected segment', self.err.getvalue())
