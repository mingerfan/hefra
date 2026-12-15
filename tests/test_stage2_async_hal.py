"""Pure compiler tests for physical Stream -> HAL -> HVM1 fence lowering."""
import os
import unittest

from hefra.stage2._native_wire import FENCE_SLOTS


def alloc(slot):
    return (f'%s{slot} = stream.resource_alloc {{owner_device=@g, alloc_id={slot + 2}:i64, '
            'checked_abs_offset=0:i64,length=16:i64} : !slot')


def load(name, param, slot, wait='start'):
    return (f'%{name} = stream.param_load(%s{slot}, %{wait}) {{scope="pt", key="p{param}", '
            f'spans=[[0,16,0]], hefra.param={param}:i32, copy_affinity=#copy}} : !slot')


def execute(name, first, wait, slots, *, queue='#compute'):
    # One dispatch per slot. Deduplicate the captures as in physical batches.
    refs = sorted(set(slots))
    args = ', '.join(['%n', '%z', *(f'%s{s}' for s in refs)])
    types = ', '.join(['index', 'index', *['!slot'] * len(refs)])
    local = ', '.join(['%n_:index', '%z_:index', *(f'%r{s}:!slot' for s in refs)])
    cmds = []
    for s in slots:
        cmds.append('stream.cmd_dispatch @k grid[%n_,%n_,%n_] block[%n_,%n_,%n_] smem(%z_) '
                    f'bindings(%r{s} : !slot) constants() {{binding_access=array<i8:0>}}')
    reads = ':' + ','.join(map(str, refs)) if refs else ''
    return (f'%{name} = stream.cmd_execute on({queue}) await(%{wait}) with({args} : {types}) {{\n'
            f'^bb0({local}):\n' + '\n'.join(cmds) + f'\n}} {{hefra.first={first}:i32, '
            f'hefra.count={len(slots)}:i32, hefra.read_slots=array<i32{reads}>}}')


def program(*ops, output):
    return ('#copy = #flow.device_affinity<@g,[2]>\n#compute = #flow.device_affinity<@g,[1]>\n'
            '!slot = !stream.resource<slot>\nmodule { func.func @infer(%upload: !stream.timepoint) {\n'
            '%start = stream.timepoint_immediate\n%n = arith.constant 1:index\n%z = arith.constant 0:index\n' +
            '\n'.join(ops) + f'\nstream.timepoint_await %{output}\nreturn\n}} }}')


def example(copy_wait='start'):
    return program(alloc(0), alloc(1), load('a', 4, 0), '%ready = stream.timepoint_join(%upload, %a)',
                   execute('A', 3, 'ready', [0]),
                   load('b', 5, 1, copy_wait), '%j = stream.timepoint_join(%A, %b)',
                   execute('BA', 4, 'j', [1, 0]), load('c', 6, 0, 'BA'),
                   execute('C', 6, 'c', [0]), output='C')


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'requires native MLIR')
class AsyncHALTest(unittest.TestCase):
    def setUp(self):
        from hefra.mlir import create_context, ir
        from hefra.stage2._native_async_hal import lower_schedule
        self.ir, self.lower = ir, lower_schedule
        self.enterContext(create_context())
        self.enterContext(ir.Location.unknown())

    def compile(self, text, queues=3):
        return self.lower(self.ir.Module.parse(text), queue_count=queues)

    def test_serial_vs_overlap_and_boundary_fences(self):
        for copy_wait in ('start', 'A'):
            with self.subTest(copy_wait=copy_wait):
                hal, commands, sites = self.compile(example(copy_wait))
                self.assertTrue(hal.operation.verify())
                self.assertTrue(self.ir.Module.parse(str(hal)).operation.verify())
                self.assertNotIn('hal.fence_await', str(hal))
                self.assertEqual(sites, {i: 1 for i in range(3, 7)})
                # Replay integer registers, snapshotting both inputs before a
                # signal. Compare actual transitive dependencies, not allocation
                # heuristics (in-place joins/submits are legal).
                clocks = {0: set(), 1: {'upload'}}
                edges = {}
                for kind, *args in commands:
                    if kind == 'hal.fence_join':
                        dst, lhs, rhs = args
                        clocks[dst] = clocks[lhs] | clocks[rhs]
                        continue
                    if kind == 'param.load_slot_async_on':
                        rank, p, s, q, wait, signal = args
                        self.assertEqual((rank, s, q), (0, (p - 4) % 2, 2))
                        event = f'load{p}'
                    else:
                        self.assertEqual(kind, 'hal.dispatch_range_async')
                        first, count, wait, signal = args
                        self.assertEqual(count, 2 if first == 4 else 1)
                        event = f'compute{first}'
                    edges[event] = clocks[wait]
                    self.assertTrue(0 < signal < FENCE_SLOTS)
                    clocks[signal] = clocks[wait] | {event}
                self.assertEqual(edges['load4'], set())
                self.assertEqual(edges['compute3'], {'upload', 'load4'})
                self.assertEqual(edges['load5'], set() if copy_wait == 'start' else {'upload', 'load4', 'compute3'})
                self.assertEqual(edges['compute4'], {'upload', 'load4', 'compute3', 'load5'})
                self.assertEqual(edges['load6'], edges['compute4'] | {'compute4'})
                self.assertEqual(clocks[1], set(edges) | {'upload'})

    def test_resolver_reads_the_lowered_hal(self):
        from hefra.stage2._native_async_hal import _resolve
        hal, _, _ = self.compile(example())
        ops = [v.operation for v in hal.body.operations[0].regions[0].blocks[0].operations]
        la, lb, lc = [v for v in ops if v.name == 'hal.device_queue_param_load']
        a, ba, c = [v for v in ops if v.name == 'hal.device_queue_execute']
        self.assertEqual(lb.operands[2], la.operands[2])
        self.assertEqual(list(ba.operands[1].owner.operands), [a.result, lb.result])
        self.assertEqual(lc.operands[2], ba.result)
        self.assertEqual(c.operands[1], lc.result)
        self.assertEqual(ops[-1].operands[0], c.result)
        lb.attributes['queue'] = ba.attributes['queue'] = self.ir.IntegerAttr.get(self.ir.IntegerType.get_signless(32), 0)
        commands, sites = _resolve(hal)
        self.assertEqual(sites, {3: 1, 4: 0, 5: 0, 6: 1})
        self.assertEqual([cmd[4] for cmd in commands if cmd[0] == 'param.load_slot_async_on'], [2, 0, 2])

    def test_initializer_slot_cannot_be_overwritten(self):
        from hefra.stage2._native_async_hal import _resolve
        hal, _, _ = self.compile(example())
        with self.assertRaisesRegex(ValueError, 'overwrite of an initialized parameter slot'):
            _resolve(hal, initialized={(0, 0): 4})

    def test_reject_missing_edges_or_unfaithful_ranges(self):
        text = example()
        for old, new, error in (
                ('await(%ready)', 'await(%a)', 'uploads'),
                ('%s0, %BA', '%s0, %A', 'last reader'),
                ('await(%c)', 'await(%BA)', 'wait for slot load'),
                ('await(%j)', 'await(%b)', 'previous compute submission'),
                ('await %C', 'await %BA', 'terminal await'),
                ('array<i32:0,1>', 'array<i32:0>', 'actual dispatch slot reads'),
                ('hefra.first=4', 'hefra.first=5', 'noncontiguous'),
                ('hefra.count=2', 'hefra.count=1', 'dispatch count'),
                ('@g,[2]', '@g,[1,2]', 'singleton'),
                ('@g,[2]', '@different,[2]', 'single device')):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.compile(text.replace(old, new))
        with self.assertRaisesRegex(ValueError, 'queue index'):
            self.compile(text, queues=2)

    def test_compute_without_loads(self):
        # A plain arena binding (rather than an immutable slot) needs only
        # the host upload dependency; no join or host synchronization.
        text = program(alloc(0), execute('done', 0, 'upload', [0]), output='done')
        text = text.replace('resource<slot>', 'resource<transient>').replace('alloc_id=2', 'alloc_id=0')
        text = text.replace('hefra.read_slots=array<i32:0>', 'hefra.read_slots=array<i32>')
        _, commands, sites = self.compile(text)
        self.assertEqual(commands, [('hal.dispatch_range_async', 0, 1, 1, 1)])
        self.assertEqual(sites, {0: 1})

    def test_reject_unordered_writes_even_without_a_reader(self):
        text = program(alloc(0), load('a', 0, 0), load('b', 1, 0), execute('B', 0, 'b', [0]), output='B')
        with self.assertRaisesRegex(ValueError, 'previous load'):
            self.compile(text)
        text = program(alloc(0), alloc(1), load('a', 0, 0), load('b', 1, 1),
                       '%ready = stream.timepoint_join(%upload, %b)', execute('B', 0, 'ready', [1]), output='B')
        with self.assertRaisesRegex(ValueError, 'outstanding parameter loads'):
            self.compile(text)

    def test_long_chain_reuses_fences_but_preserves_a_live_fork(self):
        # Retain the first compute across many reuses. Loading the free slot
        # is allowed to depend on d0 alone, NOT the most recent compute.
        ops = [alloc(0), alloc(1), load('a', 0, 0), '%ready = stream.timepoint_join(%upload, %a)',
               execute('d0', 0, 'ready', [0])]
        for i in range(1, FENCE_SLOTS + 1):
            ops.append(execute(f'd{i}', i, f'd{i - 1}', [0]))
        ops += [load('b', 1, 1, 'd0'), f'%both = stream.timepoint_join(%d{FENCE_SLOTS}, %b)',
                execute('done', FENCE_SLOTS + 1, 'both', [1])]
        _, commands, _ = self.compile(program(*ops, output='done'))
        dispatch = [c for c in commands if c[0] == 'hal.dispatch_range_async']
        b, = [c for c in commands if c[:3] == ('param.load_slot_async_on', 0, 1)]
        self.assertEqual(b[-2], dispatch[0][-1])
        self.assertNotIn(b[-2], [c[-1] for c in dispatch[1:-1]])
        self.assertEqual(dispatch[-1][-1], 1)

    def test_bank_rejects_only_simultaneously_live_fences(self):
        # Before the first compute, upload fence 1 must stay live too. An
        # n-ary join can reuse its input once that HAL SSA value's use ends.
        def wide(n):
            slots = range(n)
            ops = [alloc(s) for s in slots] + [load(f'p{s}', s, s) for s in slots]
            ops += ['%join = stream.timepoint_join(%upload,' + ','.join(f'%p{s}' for s in slots) + ')',
                    execute('done', 0, 'join', slots)]
            return program(*ops, output='done')
        _, commands, _ = self.compile(wide(FENCE_SLOTS - 2))
        signals = [c[-1] for c in commands if c[0] == 'param.load_slot_async_on']
        self.assertCountEqual(signals, range(2, FENCE_SLOTS))
        self.assertEqual(commands[-1][-1], 1)
        with self.assertRaisesRegex(ValueError, '512-entry VM fence bank: 511 signals still live'):
            self.compile(wide(FENCE_SLOTS - 1))
