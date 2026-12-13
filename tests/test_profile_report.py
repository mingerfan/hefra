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
                ]}]}
        report.summarize(data)
        checks = '''<script>
        function check(ok, msg) { if (!ok) throw Error(msg); }
        function wheel(node, args) {
          return node.dispatchEvent(new WheelEvent('wheel', {cancelable:true, bubbles:true, ...args}));
        }
        try {
          target.value='Call 13'; $('jump').requestSubmit();
          check(selected.id===1 && $('breakdown').textContent.includes('1 次 Issue'), 'call');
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
        with tempfile.TemporaryDirectory() as temp:
            html = report.HTML.replace("__TRACE__", json.dumps(data)).replace("</html>", checks + "</html>")
            path = Path(temp) / "browser.html"
            path.write_text(html, encoding="utf-8")
            result = subprocess.run([os.environ["HEFRA_TRACE_CHROMIUM"], "--headless", "--disable-gpu",
                                     f"--user-data-dir={temp}/profile", "--dump-dom", path.as_uri()],
                                    check=True, capture_output=True, text=True, timeout=25)
            self.assertRegex(result.stdout[-500:], r"<body>navigation-ok\s*</body>")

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
