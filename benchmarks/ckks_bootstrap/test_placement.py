"""CPU-only tests for the standalone parameter and traffic audit."""
from contextlib import nullcontext, redirect_stderr
import ctypes as ct
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import placement, run


class PlacementTests(unittest.TestCase):
    def test_cli_rejects_ignored_or_invalid_limits(self):
        out = ['--targets', 'gpu.toml', '--export-dir', 'unused']
        for argv in (['--parameter-residency', 'resident'], ['--num-slots', '1'],
                     [*out, '--parameter-budget-bytes', '0'], [*out, '--num-slots', '-1']):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run.main(argv)

    def test_original_rank_spans_and_reloads(self):
        def span(n):
            return {'byte_length': str(n)}
        evk = dict(scope='evk', byte_length='256', rank_spans=[[span(16), span(32)], []])
        raw = dict(scope='raw', byte_length='32', spans=[span(32)])
        calls = [('param.load_slot_async', pair) for pair in ((0, 0), (0, 1), (1, 1), (0, 0))]
        self.assertEqual(placement.loads([evk, raw], calls, 2), [
            dict(loads=3, evk_bytes=96, other_bytes=32, reload_bytes=48),
            dict(loads=1, evk_bytes=0, other_bytes=32, reload_bytes=0)])
        with self.assertRaises(AssertionError):
            placement.loads([evk], [('param.load_slot_async', (1, 0))], 2)

    def test_effective_auto_and_rejected_budget(self):
        # Small HFR directory with the shared M2 bytecode decoder stubbed.
        class API:
            @staticmethod
            def _m2_calls(code, imports, initializer):
                assert initializer
                return [('param.load_slot_async_on', (0, 0))]

            @staticmethod
            def _wire_schedule(image, row):
                return [], []

        meta = dict(resources=dict(slot_bytes=['16']), param_index_id=9, vm_code_id=3, imports_id=4,
                    residue_format='canonical_u64_le')
        entry = dict(scope='evk', byte_length='64', spans=[dict(byte_length='16')])
        sections = {2: json.dumps(meta).encode(), 3: b'', 4: b'', 9: json.dumps(dict(entries=[entry])).encode()}
        image = bytearray(32+64*len(sections))
        struct.pack_into('<QI', image, 16, 32, len(sections))
        for i, (ident, contents) in enumerate(sections.items()):
            struct.pack_into('<IIQQ', image, 32+64*i, ident, ident, len(image), len(contents))
            image.extend(contents)
        row = dict(ranks=1, root_bytes=[1, 1, 1, 16], evk_bytes=64, mounts=[['k', 0, 0]],
                   bundle_sha256=sha256(image).hexdigest(), residue_format=meta['residue_format'],
                   placement=dict(parameter_residency='auto', parameter_budget_bytes=16))
        self.assertEqual(placement.schedule(API, image, row)[2]['effective_residency'], 'resident')
        for change in (dict(parameter_residency='streaming'), dict(parameter_budget_bytes=15), dict(num_slots=0)):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                placement.schedule(API, image, row | {'placement': row['placement'] | change})

    def test_pinned_traffic_is_not_file_io(self):
        plan = dict(slot_bytes_per_rank=96,
                    planned_init_by_rank=[dict(loads=1, evk_bytes=64, other_bytes=0)],
                    planned_infer_by_rank=[dict(loads=3, evk_bytes=0, other_bytes=96)])
        stats = dict(initialization_parameter_bytes=64, steady_parameter_bytes=96, invocations_completed=4,
                     initialization_parameter_loads=1, parameter_loads=13, file_bytes_read=0,
                     rank_count=1, slot_bytes=96, quarantined=0, current_vram_bytes=0, live_allocations=0)
        placement.check_counts(plan, stats, True)
        placement.check_counts(plan, stats | dict(file_bytes_read=448), False)
        for key in ('file_bytes_read', 'initialization_parameter_bytes', 'steady_parameter_bytes',
                    'initialization_parameter_loads', 'parameter_loads', 'current_vram_bytes'):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                placement.check_counts(plan, stats | {key: stats[key]+1}, True)

    def test_sidecar_checks_full_source_and_frees_on_error(self):
        class Driver:
            def __init__(self):
                self.live = {}
                self.limit = 2

            def cuMemHostAlloc(self, ptr, size, flags):
                assert flags == 1
                if len(self.live) >= self.limit:
                    return 2  # CUDA_ERROR_OUT_OF_MEMORY
                buf = ct.create_string_buffer(size.value)
                self.live[ct.addressof(buf)] = buf
                ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = ct.addressof(buf)
                return 0

            def cuMemFreeHost(self, ptr):
                del self.live[ptr.value]
                return 0

        class API:
            _pack_path = Path.joinpath

        driver = Driver()
        with TemporaryDirectory() as folder, patch.object(placement, '_primary', return_value=nullcontext(driver)):
            root = Path(folder)
            row = dict(mounts=[['a', 1, 0], ['b', 0, 0]])
            entry = dict(byte_length='6', content_id=sha256(b'abcdef').hexdigest(), spans=[dict(byte_length='2')])
            (root/'a').write_bytes(b'abcdef')
            for data in (b'abcde', b'abcdeg', b'abcdefg'):
                (root/'b').write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'wrong pinned payload'):
                    with placement._sidecars(API, root, row, [entry]*2, b''):
                        self.fail('invalid pinned mount accepted')
                self.assertFalse(driver.live)
            (root/'b').write_bytes(b'abcdef')
            with placement._sidecars(API, root, row, [entry]*2, b'') as pins:
                for i, pin in enumerate(pins):
                    self.assertEqual((pin.mount_index, pin.byte_length), (i, 6))
                    pin.retain(pin.owner)
                    pin.release(pin.owner)
            self.assertFalse(driver.live)
            driver.limit = 1
            with self.assertRaisesRegex(RuntimeError, 'cuMemHostAlloc: CUDA error 2'):
                with placement._sidecars(API, root, row, [entry]*2, b''):
                    self.fail('second allocation should fail, not fall back to files')
            self.assertFalse(driver.live)
            driver.limit = 2
            with patch.object(placement, '_quarantine', []) as quarantine:
                with self.assertRaisesRegex(RuntimeError, 'pinned lease still held'):
                    with placement._sidecars(API, root, row, [entry]*2, b'') as pins:
                        pins[0].retain(pins[0].owner)  # simulate an undrained Session
                self.assertEqual(len(driver.live), 2)
                (pins, buffers, _, _), = quarantine
                pins[0].release(pins[0].owner)
                buffers.close()
            self.assertFalse(driver.live)
