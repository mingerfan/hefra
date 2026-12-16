"""Wire-format fixtures for the offline reader; no native build or Perfetto needed."""

from pathlib import Path
import tempfile
import unittest

from hefra._native.profile_trace import read_trace


def varint(n):
    n %= 2**64
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + varint(n >> 7)


def number(field, n):
    return varint(field << 3) + varint(n)


def blob(field, data):
    return varint(field << 3 | 2) + varint(len(data)) + data


def packet(data):
    return blob(1, data + number(10, 1))


def descriptor(uuid, name, counter=False):
    data = number(1, uuid) + blob(2, name.encode()) + (blob(8, b"") if counter else b"")
    return packet(blob(60, data))


def event(ts, uuid, kind, name=None, payload=b""):
    data = (blob(23, name.encode()) if name is not None else b"") + payload
    return packet(number(8, ts) + blob(11, data + number(9, kind) + number(11, uuid)))


def flow(field, value):
    return varint(field << 3 | 1) + value.to_bytes(8, "little")


HEADER = packet(number(87, 1) + number(13, 1))
TRACKS = HEADER + descriptor(1, "00 Session") + descriptor(2, "02 Host waits")
BEGIN = event(10, 1, 1, "Invoke")
END = event(20, 1, 2)


class ProfileTraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name) / "run.pftrace"

    def read(self, data):
        self.trace.write_bytes(data)
        return read_trace(self.trace)

    def test_relative_ns_arguments_flows_and_signed_counters(self):
        t = 2**60 + 7
        args = (blob(4, blob(10, b"status") + number(4, 4))
                + blob(4, blob(10, b"runtime_dropped") + number(4, 1))
                + blob(4, blob(10, b"epoch") + number(3, 2**64 - 1))
                + blob(4, blob(10, b"rank") + number(4, -(2**63)))
                + blob(4, blob(10, b"error") + blob(6, '"例"\n'.encode())))
        data = (TRACKS + descriptor(3, "50 FIFO Q1", True) + descriptor(4, "52 Free events", True)
                + descriptor(5, "53 Submitted bytes", True) + descriptor(6, "99 Other")
                + event(t - 1, 6, 3, "ignored")
                + event(t, 1, 1, "Invoke", args + flow(47, 2**63 + 1))
                + event(t + 1, 2, 3, "Start", flow(47, 2))
                + event(t + 1, 2, 3, "Finish", flow(48, 2) + flow(48, 2**63 + 1))
                + event(t + 1, 4, 4, payload=number(30, 7))
                + event(t + 2, 3, 4, payload=number(30, -3))
                + event(t + 3, 3, 4, payload=number(30, 2))
                + event(t + 4, 5, 4, payload=number(30, 100)) + event(t + 5, 1, 2))
        self.assertEqual(self.read(data), {
            "file": "run.pftrace", "span": 5, "incomplete": 0,
            "waterlines": [["50 FIFO Q1", -3, 2], ["52 Free events", 7, 7]],
            "lanes": [
                {"name": "00 Session", "depth": 0, "events": [{
                    "id": 1, "t": 0, "d": 5, "name": "Invoke", "sources": [],
                    "args": {"status": "4", "runtime_dropped": "1", "epoch": str(2**64 - 1),
                             "rank": str(-(2**63)), "error": '"例"\n'},
                }]},
                {"name": "02 Host waits", "depth": 0, "events": [
                    {"id": 2, "t": 1, "d": 0, "name": "Start", "args": {}, "sources": []},
                ]},
                {"name": "02 Host waits", "depth": 1, "events": [
                    {"id": 3, "t": 1, "d": 0, "name": "Finish", "args": {}, "sources": [2, 1]},
                ]},
            ],
        })

    def test_crossing_lanes_nesting_and_natural_order(self):
        data = (TRACKS + descriptor(3, "02 Host waits") + descriptor(4, "30 GPU 0 / S10")
                + descriptor(5, "30 GPU 0 / S2") + BEGIN
                + event(11, 2, 1, "outer") + event(12, 2, 1, "inner")
                + event(13, 3, 1, "crossing") + event(14, 2, 2) + event(15, 2, 2)
                + event(16, 3, 2) + event(17, 4, 3, "a") + event(18, 5, 3, "b") + END)
        lanes = self.read(data)["lanes"]
        self.assertEqual([(lane["depth"], e["name"], e["d"]) for lane in lanes for e in lane["events"]],
                         [(0, "Invoke", 10), (0, "outer", 4), (1, "inner", 2),
                          (0, "crossing", 3), (0, "b", 0), (0, "a", 0)])

    def test_queue_waterlines_use_numeric_order(self):
        data = (TRACKS + descriptor(3, "50 FIFO Q10", True) + descriptor(4, "50 FIFO Q2", True)
                + BEGIN + event(11, 3, 4, payload=number(30, 7))
                + event(12, 4, 4, payload=number(30, 3)) + END)
        self.assertEqual(self.read(data)["waterlines"], [["50 FIFO Q2", 3, 3], ["50 FIFO Q10", 7, 7]])

    def test_truncation_at_every_byte_including_packet_boundaries(self):
        data = TRACKS + BEGIN + event(11, 2, 3, "wait") + END
        for cut in range(len(data)):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                self.read(data[:cut])

    def test_reject_malformed_or_unsupported_traces(self):
        with self.assertRaises(ValueError):
            read_trace(self.trace)
        for data in [
            b"not a trace", b"\x0a" + b"\xff" * 9 + b"\x02", b"\x0a" + varint(2**64 - 1),
            TRACKS + BEGIN + END + b"\x00", TRACKS + BEGIN + END[:-1] + b"\x02",
            TRACKS + descriptor(2, "duplicate") + BEGIN + END,
            TRACKS + event(10, 2, 1, "Invoke") + event(20, 2, 2),
            TRACKS + event(10, 1, 1, "other") + END, TRACKS + BEGIN + BEGIN + END + END,
            TRACKS + BEGIN + event(11, 2, 1, "unfinished") + END,
            TRACKS + BEGIN + event(10 + 2**53, 1, 2),
            *(TRACKS + BEGIN + bad + END for bad in [
                event(9, 2, 3, "earlier"), event(11, 2, 2), event(11, 3, 3, "unknown track"),
                event(11, 2, 9), event(11, 2, 4, payload=number(30, 0)),
                event(11, 2, 3, "unsupported", number(100, 0)),
                event(11, 2, 3, "bad annotation", blob(4, blob(10, b"x") + b"\x20\x80")),
                event(11, 2, 3, "no source", flow(48, 1)), event(11, 2, 3, "no target", flow(47, 1)),
            ]),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.read(data)
