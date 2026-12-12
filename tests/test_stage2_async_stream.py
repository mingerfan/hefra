"""Verify physical CUDA Stream schedules without nvcc, a CUDA driver or hardware."""
import os
from types import SimpleNamespace
import unittest


def target(queues=3):
    return SimpleNamespace(backend='cuda', device='gpuA', devices=('gpuA',),
                           limits=SimpleNamespace(queues=queues, shared_mem_per_block=4096))


def params(count, size=64):
    return [dict(scope='raw', key=f'slab_{i}', byte_length=size) for i in range(count)]


def launch(name, *bindings, shared=0, constants=()):
    from hefra.stage2._native_cuda_kernels import Launch
    return ('launch', 0, Launch(0, name, (4, 2, 1), (64, 1, 1), shared, bindings, (0,) * len(bindings),
                                (4,) * len(bindings), constants))


def contents(region_op):
    return [v.operation for v in region_op.regions[0].blocks[0].operations]


def get_ops(ops, name):
    return [v for v in ops if v.name == 'stream.' + name]


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'requires native MLIR')
class AsyncStreamTest(unittest.TestCase):
    def setUp(self):
        from hefra.mlir import create_context, ir
        from hefra.stage2._native_async_stream import scheduled_stream
        self.ir, self.schedule = ir, scheduled_stream
        self.enterContext(create_context())
        self.enterContext(ir.Location.unknown())

    def checked_ops(self, mod):
        host, = mod.body.operations
        self.assertEqual(host.operation.name, 'func.func')
        self.assertEqual(str(host.operation.attributes['function_type']), '(!stream.timepoint) -> ()')
        self.upload, = host.regions[0].blocks[0].arguments
        self.assertTrue(mod.operation.verify())
        self.assertTrue(self.ir.Module.parse(str(mod)).operation.verify())
        return contents(host)

    def test_first_and_last_actual_read(self):
        from hefra.mlir import inspect_attr
        a = launch('A', (2, 1, 0, 64))
        b = launch('B', (3, 1, 0, 64))
        c = launch('C', (2, 1, 0, 64))
        init = launch('initialize', (0xffffffff, 1, 0, 16))
        mod, sites, init_order = self.schedule([[a], [b], [a], [c]], [init], [{10: 0}, {11: 1}, {10: 0}, {12: 0}],
                                               target(), params(13), [128, 64])
        self.assertEqual(sites, [(True, init[2], 0, 0)] + [(False, cmd[2], 0, 0) for cmd in (a, b, a, c)])
        self.assertEqual(init_order, [('hal.dispatch_range_async', 0, 1, 0, 1)])
        ops = self.checked_ops(mod)
        start, = get_ops(ops, 'timepoint_immediate')
        a_load, b_load, c_load = get_ops(ops, 'param_load')
        compute = get_ops(ops, 'cmd_execute')
        attrs = [op.attributes for op in compute]
        self.assertEqual([(int(t['hefra.first']), int(t['hefra.count']), list(t['hefra.read_slots'])) for t in attrs],
                         [(1, 1, [0]), (2, 2, [0, 1]), (4, 1, [0])])
        self.assertEqual([[op.attributes['entry_point'].value for op in contents(ex)] for ex in compute],
                         [['A'], ['B', 'A'], ['C']])
        for ex in compute:
            self.assertEqual(inspect_attr(ex.attributes['affinity']),
                             dict(kind='flow.device_affinity', device='gpuA', queues=[0]))
        for p, load in zip((10, 11, 12), (a_load, b_load, c_load), strict=True):
            self.assertEqual(inspect_attr(load.attributes['copy_affinity']),
                             dict(kind='flow.device_affinity', device='gpuA', queues=[1]))
            self.assertEqual((int(load.attributes['hefra.param']), load.attributes['key'].value), (p, f'slab_{p}'))
            self.assertEqual([int(x) for x in load.attributes['spans'][0]], [0, 64, 0])
        self.assertEqual([load.operands[1] for load in (a_load, b_load, c_load)],
                         [start.result, start.result, compute[1].result])
        self.assertLess(ops.index(compute[0]), ops.index(b_load))
        self.assertEqual(set(compute[0].operands[0].owner.operands), {self.upload, a_load.result})
        for i, load in ((1, b_load), (2, c_load)):
            join = compute[i].operands[0].owner
            self.assertEqual(join.name, 'stream.timepoint_join')
            self.assertEqual(set(join.operands), {compute[i-1].result, load.result})
        self.assertEqual(ops[-2].name, 'stream.timepoint_await')
        self.assertEqual(ops[-2].operands[0], compute[-1].result)
        self.assertEqual(ops[-1].name, 'func.return')

    def test_replacement_issued_before_unrelated_compute(self):
        calls = [launch(name, (2 + s, 1, 0, 16)) for name, s in [('A', 0), ('B', 1), ('D', 2), ('C', 0)]]
        mod, _, _ = self.schedule([[c] for c in calls], [], [{0: 0}, {1: 1}, {2: 2}, {3: 0}],
                                  target(), params(4), [64]*3)
        ops = self.checked_ops(mod)
        load_c, = [op for op in get_ops(ops, 'param_load') if int(op.attributes['hefra.param']) == 3]
        a, b, d, c = get_ops(ops, 'cmd_execute')
        self.assertEqual(load_c.operands[1], a.result)
        self.assertLess(ops.index(load_c), ops.index(b))
        self.assertEqual(set(c.operands[0].owner.operands), {d.result, load_c.result})

    def test_packed_subviews_and_captures(self):
        from hefra.mlir import inspect_attr
        # Two shards of one slab, plus a second slab. The third entry in the
        # logical mapping is NOT a reader, and repeating the launch is not a
        # reason to make new views, captures, constants, batches, or loads.
        cmd = launch('packed', (2, 1, 8, 16), (2, 1, 32, 4), (3, 1, 0, 8), (0xffffffff, 1, 4, 16),
                     shared=32, constants=(2**64 - 1,))
        mod, _, init = self.schedule([[cmd, cmd]], [], [{0: 0, 1: 2, 2: 1}], target(), params(3), [64]*3, copy_queue=2)
        self.assertEqual(init, [])
        ops = self.checked_ops(mod)
        loads = get_ops(ops, 'param_load')
        self.assertEqual([int(v.attributes['hefra.param']) for v in loads], [0, 2])
        for op in loads:
            self.assertEqual(inspect_attr(op.attributes['copy_affinity'])['queues'], [2])
        ex, = get_ops(ops, 'cmd_execute')
        self.assertEqual(list(ex.attributes['hefra.read_slots']), [0, 1])
        self.assertEqual(set(ex.operands[0].owner.operands), {self.upload, *(v.result for v in loads)})
        roots = get_ops(ops, 'resource_alloc')
        self.assertEqual([(int(v.attributes['alloc_id']), int(v.attributes['length'])) for v in roots],
                         [(2, 64), (3, 64), (4, 64), (0xffffffff, 20)])
        views = get_ops(ops, 'resource_subview')
        self.assertEqual([(int(v.attributes['alloc_id']), int(v.attributes['checked_abs_offset']),
                           int(v.attributes['length'])) for v in views], [(2, 8, 16), (2, 32, 4), (3, 0, 8),
                                                                         (0xffffffff, 4, 16)])
        captures = list(ex.operands)[1:]
        self.assertEqual(len(set(captures)), len(captures))
        block = ex.regions[0].blocks[0]
        external = dict(zip(block.arguments, captures, strict=True))
        for inst in contents(ex):
            args = [external[v] for v in inst.operands]
            self.assertEqual([int(v.owner.attributes['value']) for v in args[:7]], [4, 2, 1, 64, 1, 1, 32])
            self.assertEqual(args[7:11], [v.result for v in views])
            self.assertEqual(int(args[-1].owner.attributes['value']), -1)

    def test_no_parameter_read(self):
        cmd = launch('K', (0, 1, 0, 32), (1, 1, 0, 8), (0xffffffff, 1, 0, 16))
        mod, sites, init = self.schedule([[cmd], [], [cmd]], [], [{}, {}, {}], target(), [], [])
        self.assertEqual(sites, [(False, cmd[2], 0, 0)] * 2)
        self.assertEqual(init, [])
        ops = self.checked_ops(mod)
        self.assertEqual(get_ops(ops, 'param_load'), [])
        ex, = get_ops(ops, 'cmd_execute')
        self.assertEqual(len(contents(ex)), 2)
        self.assertEqual(list(ex.attributes['hefra.read_slots']), [])
        self.assertEqual(ex.operands[0], self.upload)

    def test_link_to_immutable_bundle_tables(self):
        from hefra.stage2._native_async_hal import lower_schedule
        from hefra.stage2.native import _link_async_schedule
        cmd = launch('K', (2, 1, 0, 16))
        catalog = params(1)
        mod, sites, _ = self.schedule([[cmd]], [], [{0: 0}], target(), catalog, [64])
        # Change only the IR, NOT the original launch/queue settings.
        ops = self.checked_ops(mod)
        load, = get_ops(ops, 'param_load')
        load.attributes['copy_affinity'] = self.ir.Attribute.parse('#flow.device_affinity<@gpuA,[2]>')
        ex, = get_ops(ops, 'cmd_execute')
        ex.attributes['affinity'] = self.ir.Attribute.parse('#flow.device_affinity<@gpuA,[1]>')
        hal, commands, queues = lower_schedule(mod, queue_count=3)
        self.assertEqual(next(c[4] for c in commands if c[0] == 'param.load_slot_async_on'), 2)
        self.assertEqual(_link_async_schedule(hal, sites, catalog, queues)[0][3], 1)
        for rec in (dict(key='X'), dict(scope='coeff'), dict(byte_length=24)):
            with self.subTest(rec=rec), self.assertRaisesRegex(ValueError, 'parameter table'):
                _link_async_schedule(hal, sites, [dict(catalog[0], **rec)], queues)
        other = launch('K', (3, 1, 0, 16))[2]
        with self.assertRaisesRegex(ValueError, 'read set'):
            _link_async_schedule(hal, [(False, other, 0, 0)], catalog, queues)

    def test_copy_queue_fallback(self):
        from hefra.mlir import inspect_attr
        cmd = launch('K', (2, 1, 0, 64))
        for queues, override in ((1, None), (3, 0)):
            mod, _, _ = self.schedule([[cmd]], [], [{0: 0}], target(queues), params(1), [64], copy_queue=override)
            load, = get_ops(self.checked_ops(mod), 'param_load')
            self.assertEqual(inspect_attr(load.attributes['copy_affinity'])['queues'], [0])

    def test_reject_invalid_inputs(self):
        for cmds, diag in (([('fill', 0, 1, 0, 16, 0)], 'unsupported.*fill'),
                           ([('collective', 0)], 'unsupported.*collective'),
                           ([('launch', 1, launch('K')[2])], 'rank 0'),
                           ([launch('K', shared=8192)], 'shared memory'),
                           ([launch('K', (2, 1, 0, 64))], 'missing CUDA parameter mapping')):
            with self.subTest(diag=diag), self.assertRaisesRegex(ValueError, diag):
                self.schedule([cmds], [], [{}], target(), [], [])
        with self.assertRaisesRegex(ValueError, 'queue'):
            self.schedule([], [], [], target(2), [], [], copy_queue=2)
