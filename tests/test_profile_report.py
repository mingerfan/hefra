"""Offline report invariants and optional round trip of the CPU CTest traces."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "profile_report", Path(__file__).resolve().parents[1] / "scripts/profile_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReportTest(unittest.TestCase):
    def test_cross_device_union_and_physical_copies_only(self):
        def event(start, end, kind):
            return {"t": start, "d": end - start, "args": {"kind": kind, "bytes": "4194304"}}

        copy = event(5, 10, "copy")
        data = {"lanes": [
            {"name": "40 Transfers Comm", "events": [copy]},
            {"name": "30 GPU 0 / S2", "events": [event(0, 6, "kernel"), event(9, 11, "kernel")]},
            {"name": "30 GPU 1 / S3", "events": [event(4, 7, "kernel")]},
            {"name": "30 GPU 1 / S4", "events": [copy]},
        ]}
        report.summarize(data)
        self.assertEqual(data["counts"], {"kernel": 3, "copy": 1})
        self.assertEqual(data["bytes"], "4194304")
        self.assertEqual(data["overlap"], [[5, 7], [9, 10]])
        self.assertEqual(data["sameDevice"], [[5, 7]])
        self.assertEqual(data["crossOnly"], [[9, 10]])
        self.assertEqual(data["perGpu"][0], {"kernelNs": 8, "copyNs": 0, "overlap": []})

    @staticmethod
    def bandwidth_data():
        lanes = []

        def lane(name, *entries):
            events = []
            for title, t, d, args in entries:
                events.append(dict(id=100*len(lanes)+len(events), name=title, t=t, d=d, args=args, sources=[]))
            lanes.append(dict(name=name, depth=0, events=events))

        lane('00 Session', ('Invoke', 10, 100, {}))
        lane('30 GPU 0 / S1', ('P2P 0->1', 10, 10, dict(kind='copy', bytes='100')),
             ('D2D', 20, 10, dict(kind='copy', bytes='100')),
             ('D2H', 30, 20, dict(kind='copy', bytes='100', purpose='PointToPoint')),
             ('H2D', 50, 5, dict(kind='copy', bytes='100', purpose='PointToPoint')),
             ('H2D', 55, 10, dict(kind='copy', bytes='200')),
             ('H2D', 65, 0, dict(kind='copy', bytes='100')),
             ('H2D', 70, 1, dict(kind='copy')),
             ('H2D', 75, 2, dict(kind='copy', bytes='0')),
             ('H2D', 105, 10, dict(kind='copy', bytes='100')))
        lane('30 GPU 1 / S2', ('P2P 1->0', 10, 30, dict(kind='copy', bytes='100')),
             ('scatter', 45, 20, dict(kind='kernel', remote_bytes='100')))
        lane('40 Transfers Comm', ('P2P', 10, 2, dict(transport='P2P', bytes='100')))
        lane('26 CUDA API Comm', ('cuMemcpy', 10, 1, dict(kind='api', bytes='100')))
        return dict(title='rates', file='run', span=115, incomplete=0, waterlines=[], lanes=lanes)

    def test_device_bandwidth_uses_physical_sizes_and_summed_durations(self):
        data = self.bandwidth_data()
        report.summarize(data)
        copies = data['lanes'][1]['events']
        self.assertEqual(copies[0]['bandwidth_gb_s'], 10)
        self.assertEqual([e['bandwidth_gb_s'] for e in copies[5:8]], [None] * 3)
        self.assertEqual(copies[8]['bandwidth_gb_s'], 10)  # visible, but crosses Invoke end
        for lane in data['lanes'][3:]:
            self.assertNotIn('bandwidth_gb_s', lane['events'][0])
        rows = {(r['direction'], r['size_bytes']): r for r in data['bandwidth_by_size']}
        self.assertEqual({k: r['avg_gb_s'] for k, r in rows.items()}, {
            ('H2D', 100): 20, ('H2D', 200): 20, ('D2H', 100): 5, ('D2D', 100): 10, ('P2P', 100): 5})
        # Simultaneous copies, not an arithmetic mean of rates or a time union.
        p2p = rows['P2P', 100]
        self.assertEqual((p2p['count'], p2p['duration_ns'], p2p['total_bytes']), (2, 40, 200))
        data['lanes'] = data['lanes'][3:]
        report.summarize(data)
        self.assertEqual(data['bandwidth_by_size'], [])

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_CHROMIUM'), 'requires a headless Chromium executable')
    def test_browser_bandwidth_details_and_path_filter(self):
        self.run_browser(self.bandwidth_data(), '''<script>
        function check(ok,msg) { if (!ok) throw Error(msg); }
        try {
          const rows=$('bwRows').rows;
          check(rows.length===5 && rows[3].cells[6].textContent==='5.00 GB/s','pooled rate');
          check($('bwNote').textContent.includes('跳过 3 次'),'invalid samples');
          rows[3].cells[2].querySelector('button').click();
          check(rows[4].querySelectorAll('.sample').length===2,'expanded copies');
          rows[4].querySelector('.sample button').click();
          check(selected.id===200 && $('breakdown').textContent.includes('3.33 GB/s'),'select slowest');
          tooltip({clientX:10,clientY:10},selected);
          check(tip.textContent.includes('GPU 1 → GPU 0 · 有效带宽 3.33 GB/s'),'event tooltip');
          bwPath.value='GPU 0 → GPU 1';bwPath.onchange();
          check(rows.length===1 && rows[0].cells[6].textContent==='10.00 GB/s','directed path');
          bwPath.value='';custom(15,55);
          check(rows.length===3 && !$('bwSummary').textContent.includes('P2P'),'no partial copies');
          custom(16,19);check(!rows.length && $('bwScroll').hidden,'no valid samples');
          document.body.textContent='navigation-ok';
        } catch(error) { document.body.textContent=String(error); }
        </script>''')

    def test_scatter_peer_operands_are_not_memcpy_or_counted_per_activity(self):
        launch = {'purpose': 'ReduceScatterMod', 'remote_sources': 'R0,R2', 'dst': 'R1', 'remote_bytes': '8192'}
        transfer = {'purpose': 'PointToPoint', 'transport': 'P2P', 'bytes': '512', 'transfer_id': '7'}

        def event(args, kind=None):
            return {'args': dict(args, kind=kind), 't': 2, 'd': 7}

        data = {'lanes': [
            {'name': '25 Launch Comm', 'events': [event(launch)]},
            {'name': '26 CUDA API Comm', 'events': [event(launch, 'api'), event(transfer, 'api')]},
            {'name': '40 Transfers Comm', 'events': [event(transfer)]},
        ]}
        report.summarize(data)
        self.assertEqual((data['peerOperands'], data['p2pSubmitted'], data['bytes']), ('8192', '512', '0'))
        data['lanes'].append({'name': '30 GPU 1 / S9', 'events': [event(launch, 'kernel'), event(transfer, 'copy')]})
        report.summarize(data)
        self.assertEqual((data['peerOperands'], data['p2pSubmitted'], data['bytes']), ('8192', '512', '512'))
        self.assertEqual(data['counts'], {'kernel': 1, 'copy': 1})

    def test_overlap_partition_and_reads(self):
        def lane(gpu, stream, kind, start, end):
            return {"name": f"30 GPU {gpu} / S{stream}", "events": [
                {"args": {"kind": kind}, "t": start, "d": end - start},
            ]}

        data = {"lanes": [
            lane(0, 1, "kernel", 0, 10), lane(0, 2, "copy", 3, 7),
            lane(1, 3, "kernel", 5, 8), lane(1, 4, "copy", 1, 9),
            {"name": "03 Parameter reads", "events": [
                {"name": "pread", "t": 3, "d": 8}, {"name": "other", "t": 1, "d": 1},
            ]},
        ]}
        report.summarize(data)
        self.assertEqual(data["overlap"], [[1, 9]])
        # The interval [5,7) is concurrent on BOTH devices. Count it once.
        self.assertEqual(data["sameDevice"], [[3, 8]])
        self.assertEqual(data["crossOnly"], [[1, 3], [8, 9]])
        self.assertEqual(data["readNs"], 8)
        self.assertEqual(data["readCompute"], [[3, 10]])
        # Parallel staging readers share the call ID but may outlive its VM
        # import. Track lanes overlap: coverage is a union, not thread time.
        data['lanes'].append({'name': '03 Parameter reads', 'events': [
            {'name': 'pread', 't': 1, 'd': 8, 'args': {'background': '1'}},
        ]})
        report.summarize(data)
        self.assertEqual(data['readNs'], 10)
        self.assertEqual(data['readCompute'], [[1, 10]])

    def test_parallelism_distinct_gpus_half_open_boundaries_and_bubbles(self):
        def event(a, b, kind):
            return dict(t=a, d=b-a, args=dict(kind=kind, bytes='5'))

        invoke = dict(name='Invoke', t=10, d=100, args={'rank_2_ordinal': '2', 'rank_1_ordinal': '1',
                                                      'rank_0_ordinal': '0'})
        data = {'lanes': [
            {'name': '00 Session', 'events': [invoke]},
            {'name': '30 GPU 0 / S1', 'events': [event(0, 30, 'kernel'), event(70, 80, 'kernel')]},
            {'name': '30 GPU 0 / S2', 'events': [event(20, 40, 'kernel'), event(45, 65, 'copy')]},
            {'name': '30 GPU 1 / S1', 'events': [event(30, 50, 'kernel'), event(80, 120, 'copy')]},
            {'name': '21 Take Comm', 'events': [dict(t=30, name='Take', args={'ready_to_take_ns': '10'}),
                                                 dict(t=40, name='Take', args={'ready_to_take_ns': '10'})]},
        ]}
        report.summarize(data)
        p = data['parallelism']
        self.assertEqual((p['peak_compute_gpus'], p['peak_kernels'], p['peak_ready_heads']), (2, 2, 1))
        self.assertEqual((p['average_compute_gpus'], p['compute_balance']), (0.6, 0.5))
        self.assertEqual((p['concurrent_kernel_ns'], p['all_idle_ns']), (20, 5))
        self.assertEqual(p['per_gpu'][0], dict(kernel_ns=40, idle_ns=40, bubbles=2, longest_bubble_ns=5))
        self.assertEqual(p['per_gpu'][2], dict(kernel_ns=0, idle_ns=100, bubbles=0, longest_bubble_ns=0))
        self.assertIn([20, 30, 1, 2, 1, 1], data['levels'])
        self.assertIn([30, 40, 2, 2, 2, 1], data['levels'])
        self.assertEqual(sum(b-a for a, b, *_ in data['levels']), 100)
        invoke['args']['gpu_dropped'] = '1'
        report.summarize(data)
        self.assertIsNone(data['parallelism'])
        self.assertEqual(data['levels'], [])

    @staticmethod
    def phase_data():
        lanes = {}
        sid = 0

        def add(lane, name, start, end, **args):
            nonlocal sid
            events = lanes.setdefault(lane, dict(name=lane, depth=0, events=[]))['events']
            events.append(dict(id=sid, name=name, t=start, d=end-start, args=args, sources=[]))
            sid += 1

        add('00 Session', 'Invoke', 100, 200, phase_version='1', download_ns='15', input_calls='2')
        add('05 Phases', 'Session open', 0, 20)
        add('05 Phases', 'Input upload', 100, 130, calls='2', source='copy')
        add('05 Phases', 'Download', 170, 180)
        add('05 Phases', 'Download', 190, 195)
        add('01 VM', 'hal.upload_rank', 101, 103, call='1')
        add('01 VM', 'hal.upload_rank', 103, 105, call='2')
        add('01 VM', 'hal.rns_upload.0', 140, 144, call='3')
        add('01 VM', 'hal.download_results', 150, 181, call='4')
        add('02 Host waits', 'Await', 151, 170, call='4')
        add('30 GPU 0 / S1', 'H2D', 110, 120, kind='copy', purpose='Input', call='1', bytes='12')
        add('30 GPU 0 / S1', 'H2D', 125, 130, kind='copy', purpose='Input', call='2', bytes='15')
        add('30 GPU 0 / S1', 'H2D', 140, 144, kind='copy', purpose='Input', call='3', bytes='8')
        add('30 GPU 0 / S1', 'D2H', 172, 175, kind='copy', purpose='Output', call='4', bytes='4')
        add('30 GPU 1 / S1', 'work', 115, 170, kind='kernel')
        return dict(title='phases', file='run', span=200, incomplete=0, waterlines=[], lanes=list(lanes.values()))

    def test_phase_masks_preserve_await_and_cleanup(self):
        data = self.phase_data()
        report.summarize(data)
        p = data['phases']
        self.assertEqual(p['initialization']['ns'], 20)
        self.assertEqual(p['invoke']['ns'], 100)  # excludes initialization and the warmup gap
        self.assertEqual(p['upload']['kernel_overlap_ns'], 15)
        self.assertEqual(p['download']['result_ready_ns'], [170, 190])
        self.assertEqual(p['execution']['ranges'], [[100, 170], [180, 190], [195, 200]])
        self.assertEqual(p['execution']['ns'] + p['download']['ns'], p['invoke']['ns'])
        self.assertEqual(p['compute']['ns'], 55)
        self.assertEqual(data['parallelism']['average_compute_gpus'], .55)
        data['lanes'][1]['events'][1]['args']['source'] = 'completion'
        report.summarize(data)
        self.assertEqual(data['phases']['compute']['source'], 'completion')
        args = data['lanes'][0]['events'][0]['args']
        args['input_calls'] = '3'  # missing one tail, don't imply input readiness
        report.summarize(data)
        self.assertNotIn('upload', data['phases'])
        self.assertNotIn('compute', data['phases'])
        args['download_ns'] = '16'
        with self.assertRaisesRegex(ValueError, 'inconsistent Runtime download'):
            report.summarize(data)
        args['runtime_dropped'] = '1'
        report.summarize(data)
        self.assertEqual(set(data['phases']), {'invoke', 'initialization'})

    def test_legacy_io_observations_exclude_callback_and_wait(self):
        data = self.phase_data()
        del data['lanes'][1]
        data['lanes'][0]['events'][0]['args'].clear()
        report.summarize(data)
        p = data['phases']
        self.assertNotIn('initialization', p)
        self.assertEqual(p['upload']['ranges'], [[110, 120], [125, 130]])
        self.assertEqual(p['download']['ranges'], [[172, 175]])
        self.assertNotIn('result_ready_ns', p['download'])
        self.assertEqual(p['execution']['ns'], 97)
        self.assertEqual(p['compute']['ns'], 82)
        for key in ('upload', 'download', 'execution', 'compute'):
            self.assertEqual(p[key]['source'], 'legacy_copy')
        data['lanes'] = data['lanes'][:3]  # VM import and waits alone cannot time I/O
        report.summarize(data)
        self.assertEqual(set(data['phases']), {'invoke'})

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_CHROMIUM'), 'requires a headless Chromium executable')
    def test_browser_phase_and_window_accounting(self):
        self.run_browser(self.phase_data(), '''<script>
        function check(ok,msg) { if (!ok) throw Error(msg); }
        try {
          check(start===100 && windowNs===100,'initial view');
          phaseButtons.get('initialization').click();
          check(!hasDeviceTime && !scopedLevels.length && !peakRun && start===0,'no GPU data during init');
          phaseButtons.get('execution').click();
          check(total(mask)===85 && total(scopedLevels)===85 && total(clip(data.copy))===19,'execution');
          check(rankedGaps[0].d===10,'exclude gap crossing download boundary');
          phaseButtons.get('compute').click();
          check(total(mask)===55 && total(clip(data.kernel))===40 && total(ranges)===4,'compute');
          view(115,15);$('useWindow').click();
          check(total(mask)===15 && total(clip(data.copy))===10 && total(ranges)===10,'custom');
          check(rankedGaps.length===1 && rankedGaps[0].d===5,'custom gaps');
          check(byteCard.title==='15 B' && byteCard.textContent.includes('1 条跨界'),'partial bytes');
          check(overlapCard.textContent.includes('100.00%'),'clipped denominator');
          view(130,10);check(total(mask)===15 && !peakRun,'fixed snapshot');
          $('editWindow').click();$('fromNs').value=170;$('toNs').value=188;$('bounds').requestSubmit();
          check(start===170 && windowNs===18 && total(scopedLevels)===18 && !peakRun,'manual input');
          check(total(clip(data.kernel))===0 && byteCard.title==='4 B','half open');
          custom(42,160);check($('boundsError').textContent && total(mask)===18,'reject warmup');
          document.body.textContent='navigation-ok';
        } catch(error) { document.body.textContent=String(error); }
        </script>''')

    def test_transfer_only_and_host_only(self):
        data = {'span': 40, 'lanes': [{'name': '30 GPU 3 / S1', 'events': [
            dict(t=10, d=20, args={'kind': 'copy', 'bytes': '42'})]}]}
        report.summarize(data)
        p = data['parallelism']
        self.assertIsNone(p['compute_balance'])
        self.assertIsNone(p['peak_ready_heads'])
        self.assertEqual((p['peak_kernels'], p['all_idle_ns'], p['per_gpu'][3]['bubbles']), (0, 20, 0))
        data['lanes'].clear()
        report.summarize(data)
        self.assertIsNone(data['parallelism'])

    @unittest.skipUnless(os.getenv('HEFRA_TRACE_CHROMIUM'), 'requires a headless Chromium executable')
    def test_browser_blockers_concurrency_and_gap_navigation(self):
        lanes = {}

        def add(lane, sid, name, t, d, job, sources=(), **args):
            events = lanes.setdefault(lane, dict(name=lane, depth=0, events=[]))['events']
            events.append(dict(id=sid, name=name, t=t, d=d, args=dict(job=str(job), **args), sources=sources))

        # A direct producer on a different GPU waits on an earlier ticket. Its
        # observed activity outlasts both Publish and the consumer's own API.
        add('10 Direct R1', 1, 'Input', 1, 9, 1, width='1')
        add('20 Q1 tickets', 2, 'Publish', 10, 0, 1, [1], queue='1', epoch='8')
        add('10 Direct R1', 3, 'Dispatch', 20, 70, 2, [2], width='1')
        add('20 Q1 tickets', 4, 'Publish', 90, 0, 2, [3], queue='1', epoch='9')
        add('30 GPU 1 / S1', 5, 'source', 95, 80, 2, kind='kernel')
        add('21 Take Q0', 6, 'Take', 60, 0, 3, queue='0')
        add('30 GPU 0 / S1', 7, 'previous', 80, 80, 3, kind='kernel')
        add('20 Q0 tickets', 8, 'Issue', 50, 0, 4, queue='0', epoch='2')
        add('21 Take Q0', 9, 'Take', 100, 0, 4, [8, 4], queue='0', fifo_ns='10',
            wait_publish_ns='30', ready_to_take_ns='10')
        add('10 Submit R0', 10, 'Dispatch', 101, 35, 4, [9], width='1')
        add('24 Stream waits R0', 11, 'StreamWaitEvent', 104, 2, 4, src_queue='1', src_epoch='9', dst_queue='0')
        add('26 CUDA API R0', 12, 'cuLaunchKernel', 110, 20, 4, origin='42')
        add('20 Q0 tickets', 13, 'Publish', 135, 0, 4, [10], queue='0', epoch='2')
        add('30 GPU 0 / S1', 14, 'consumer', 200, 20, 4, [12], kind='kernel', origin='42')
        add('30 GPU 0 / S2', 15, 'H2D', 140, 30, 5, kind='copy', bytes='8')
        data = dict(title='test', file='test', span=240, incomplete=0, waterlines=[], lanes=list(lanes.values()))
        self.run_browser(data, '''<script>
        function check(ok, msg) { if (!ok) throw Error(msg); }
        try {
          $('longWait').click();
          const n=schedule.get('4'), api=events.get(12), deps=waitEvidence(n,selected);
          check(selected.id===14 && selected.previous.id===7 && deps[0].id===5,'source / stream');
          const parts=()=>delayParts(n,selected,selectedGap,api,deps).map(s=>s.d).join();
          check(parts()==='10,30,10,10,20,30,15,25','partition: '+parts());
          check($('why').textContent.includes('等前驱发布') && $('why').textContent.includes('未解释间隙'),'labels');
          api.d=100; check(parts()==='10,30,10,10,90','API ends after GPU start');api.d=20;
          schedule.get('2').tickets.push(events.get(2));
          check(!waitEvidence(n,selected).length,'ambiguous multi-ticket tail');
          $('chain').click();check($('ancestors').innerText.includes('第 2 层') && $('ancestors').innerText.includes('同 FIFO 前项'),'ancestry');
          $('ancestors').querySelector('button').click();check(selected.id===4,'last publisher');
          $('historyBack').click();check(selected.id===14,'history');
          $('bubble').click();check(selectedGap.a===170 && selectedGap.b===200 && parts()==='5,25','device union');
          view(95,65);check($('windowStats').textContent.includes('平均 2.00'),'window');
          $('devicesOnly').click();check(rows.every(r=>!r.lane || r.lane.device),'device view');
          $('busyPeak').click();check(peakRun && peakRun[1]>peakRun[0],'peak');
          document.body.textContent='navigation-ok';
        } catch (error) { document.body.textContent=String(error); }
        </script>''')

    @unittest.skipUnless(os.getenv("HEFRA_TRACE_CHROMIUM"), "requires a headless Chromium executable")
    def test_browser_navigation(self):
        # Exercise the actual HTML handlers without a server, CUDA, or an npm dependency.
        data = {"title": "test", "file": "test", "span": 1000000, "incomplete": 0, "waterlines": [],
                "lanes": [{"name": "01 VM", "depth": 0, "events": [
                    {"id": 1, "name": "param.load_slot_async", "args": {"call": "13"},
                     "t": 420000, "d": 50000, "sources": []},
                ]}, {"name": "20 Q1 tickets", "depth": 0, "events": [
                    {"id": 2, "name": "Issue", "args": {"call": "13", "job": "17"},
                     "t": 460000, "d": 0, "sources": [1]},
                ]}, {"name": "03 Parameter reads", "depth": 0, "events": [
                    {"id": 3, "name": "pread", "args": {"call": "13", "background": "1", "bytes": "32"},
                     "t": 450000, "d": 90000, "sources": []},
                ]}]}
        checks = '''<script>
        function check(ok, msg) { if (!ok) throw Error(msg); }
        function wheel(node, args) {
          return node.dispatchEvent(new WheelEvent('wheel', {cancelable:true, bubbles:true, ...args}));
        }
        try {
          target.value='Call 13'; $('jump').requestSubmit();
          check(selected.id===1 && $('breakdown').textContent.includes('1 次 Issue'), 'call');
          check($('breakdown').textContent.includes('后台 pread'), 'background read association');
          const costs=$('loadCosts').textContent;
          check(costs.includes('后台 pread 累计') && costs.includes('其余调用时间'), 'background is not VM time');
          const x0=start, w0=windowNs;
          check(wheel(tracks,{deltaY:70}) && start===x0, 'vertical wheel swallowed');
          check(!wheel(tracks,{shiftKey:true,deltaY:70}) && start>x0, 'shift deltaY');
          const x1=start;
          check(!wheel(axis,{shiftKey:true,deltaX:-70}) && start===x0, 'shift deltaX');
          check(!wheel(tracks,{deltaX:70,deltaY:1}) && start===x1, 'trackpad');
          check(windowNs===w0 && selected.id===1, 'lost zoom or selection');
          wheel(tracks,{ctrlKey:true,deltaY:-100});
          check(windowNs<w0, 'ctrl zoom');
          target.value='17'; $('jump').requestSubmit();
          check(selected.id===2, 'job');
          tracks.dispatchEvent(new KeyboardEvent('keydown',{key:'End',bubbles:true}));
          check(start+windowNs===span, 'end');
          document.body.textContent='navigation-ok';
        } catch (error) { document.body.textContent=String(error); }
        </script>'''
        self.run_browser(data, checks)

    def test_columnar_pack_round_trip_and_segment_nav(self):
        data = self.bandwidth_data()
        report.summarize(data)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "packed.html"
            nav = {"index": "index.html", "pos": "2 / 7", "prev": "trace-0001.html", "next": "trace-0003.html"}
            report.write_html(data, out, "Hefra · Packed", segment_nav=nav)
            raw_html = out.read_text(encoding="utf-8")
            self.assertIn("Google Sans Flex", raw_html)
            self.assertIn("Material Symbols Rounded", raw_html)
            payload = raw_html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
            packed = json.loads(payload)
            self.assertEqual(packed["_v"], 1)
            self.assertEqual(packed["segment_nav"], nav)
            self.assertTrue(all("cols" in lane and "events" not in lane for lane in packed["lanes"]))
            # Original Python dict must not be destructively mutated by write_html.
            self.assertTrue(all("events" in lane for lane in data["lanes"]))
            if os.getenv("HEFRA_TRACE_CHROMIUM"):
                checked = Path(temp) / "packed_check.html"
                checks = '''<script>
                try {
                  function check(ok, msg) { if (!ok) throw Error(msg); }
                  check(!('cols' in data.lanes[0]) && data.lanes[1].events.length === 9, 'unpacked lanes');
                  check($('bwRows').rows.length === 5 && $('bwRows').rows[3].cells[6].textContent === '5.00 GB/s', 'bw');
                  check(!$('segNav').hidden && $('segNav').textContent.includes('2 / 7'), 'segment nav');
                  const h0 = $('scroller').clientHeight;
                  $('foldStats').click();
                  check(document.body.classList.contains('compactStats') && $('scroller').clientHeight >= h0, 'fold');
                  $('density').click();
                  check(denseRows && rowH <= 18, 'dense rows');
                  document.body.textContent = 'navigation-ok';
                } catch (e) { document.body.textContent = String(e); }
                </script>'''
                checked.write_text(raw_html.replace("</html>", checks + "</html>"), encoding="utf-8")
                result = subprocess.run(
                    [os.environ["HEFRA_TRACE_CHROMIUM"], "--headless", "--disable-gpu",
                     f"--user-data-dir={temp}/profile", "--dump-dom", checked.as_uri()],
                    check=True, capture_output=True, text=True, timeout=25,
                )
                self.assertRegex(result.stdout[-500:], r'<body[^>]*>navigation-ok\s*</body>')

    def run_browser(self, data, checks):
        report.summarize(data)
        with tempfile.TemporaryDirectory() as temp:
            html = report.HTML.replace("__TRACE__", json.dumps(data)).replace("</html>", checks + "</html>")
            path = Path(temp) / "browser.html"
            path.write_text(html, encoding="utf-8")
            result = subprocess.run([os.environ["HEFRA_TRACE_CHROMIUM"], "--headless", "--disable-gpu",
                                     f"--user-data-dir={temp}/profile", "--dump-dom", path.as_uri()],
                                    check=True, capture_output=True, text=True, timeout=25)
            self.assertRegex(result.stdout[-500:], r'<body[^>]*>navigation-ok\s*</body>')

    @unittest.skipUnless(os.getenv("HEFRA_TRACE_TEST_BUILD"), "requires standalone CTest traces and Perfetto")
    def test_worker_round_trip(self):
        build = Path(os.environ["HEFRA_TRACE_TEST_BUILD"])
        processor = os.getenv("HEFRA_TRACE_PROCESSOR", "trace_processor_shell")

        def read(mode):
            data = report.read_trace(build / f"{mode}.pftrace", processor)
            self.assertEqual(data["incomplete"], 0)
            return {e["id"]: e for lane in data["lanes"] for e in lane["events"]}

        events = read("workers")
        for dst in events.values():
            for src in dst["sources"]:
                self.assertLessEqual(events[src]["t"], dst["t"])
        for phase, previous in [("Complete", "Publish"), ("Release", "Complete")]:
            tickets = [e for e in events.values() if e["name"] == phase]
            self.assertEqual(len(tickets), 9)
            for e in tickets:
                src, = e["sources"]
                self.assertEqual(events[src]["name"], previous)
                for k in ("queue", "epoch", "job"):
                    self.assertEqual(events[src]["args"][k], e["args"][k])
        takes = [e for e in events.values() if e["name"] == "Take"]
        self.assertEqual(len(takes), 6)
        self.assertTrue(any(int(e["args"]["wait_publish_ns"]) for e in takes))
        self.assertEqual(sum(events[i]["name"] == "Publish" for e in takes for i in e["sources"]), 5)
        self.assertIn("Cancelled", {e["name"] for e in read("failure").values()})
        invoke, = [e for e in read("overflow").values() if e["name"] == "Invoke"]
        self.assertGreater(int(invoke["args"]["runtime_dropped"]), 0)
