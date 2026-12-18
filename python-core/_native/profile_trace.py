"""Read the ordered, single-sequence wire format in runtime/profiler/perfetto.cpp.

This is deliberately not a general Perfetto importer. In particular, there is
no interning, incremental timestamp state, or merging of clocks/sequences.
"""

from pathlib import Path
import re


_BEGIN, _END, _INSTANT, _SAMPLE = 1, 2, 3, 4
_SLICES = re.compile(r"(?:0[0-6]|1[0-2]|2[0-6]|30|40) ")


class _Message:
    """Consume exactly the writer's fields, in order, within this message."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.tag = self._varint() if data else -1

    def _varint(self) -> int:
        value = 0
        for shift in range(0, 64, 7):
            if self.pos == len(self.data):
                raise ValueError("truncated varint in Hefra trace")
            b = self.data[self.pos]
            self.pos += 1
            value |= (b & 127) << shift
            if b < 128:
                if (shift and b == 0) or value >= 2**64:
                    break  # Noncanonical or overflowing uint64.
                return value
        raise ValueError("invalid varint in Hefra trace")

    @property
    def field(self) -> int:
        return self.tag >> 3

    def take(self, field: int, wire: int = 0):
        if self.tag != (field << 3 | wire):
            raise ValueError(f"invalid or unsupported Hefra trace: expected field {field}")
        if wire == 0:
            value = self._varint()
        else:
            size = 8 if wire == 1 else self._varint()
            end = self.pos + size
            if end > len(self.data):
                raise ValueError("truncated field in Hefra trace")
            value = self.data[self.pos:end]
            self.pos = end
            if wire == 1:
                value = int.from_bytes(value, "little")
        self.tag = self._varint() if self.pos < len(self.data) else -1
        return value

    def message(self, field: int):
        return _Message(self.take(field, 2))

    def finish(self):
        if self.tag != -1:
            raise ValueError(f"unexpected field {self.field} in Hefra trace")


def _packets(trace: Path):
    stream = _Message(trace.read_bytes())
    header = stream.message(1)
    if header.take(87) != 1 or header.take(13) != 1 or header.take(10) != 1:
        raise ValueError("unsupported Hefra trace sequence header")
    header.finish()
    while stream.tag != -1:
        packet = stream.message(1)
        if packet.field == 60:  # TrackDescriptor
            ts, body = None, packet.message(60)
        else:  # timestamp and TrackEvent
            ts, body = packet.take(8), packet.message(11)
        if packet.take(10) != 1:
            raise ValueError("unexpected packet sequence in Hefra trace")
        packet.finish()
        yield ts, body


def _signed(n: int) -> int:
    return n - 2**64 if n >= 2**63 else n  # int64, not zigzag


def _slice(body: _Message, ts: int, sid: int, flows: dict) -> dict:
    name = body.take(23, 2).decode()
    args = {}
    while body.field == 4:
        arg = body.message(4)
        key = arg.take(10, 2).decode()
        if key in args:
            raise ValueError("duplicate debug annotation in Hefra trace")
        if arg.field == 4:
            args[key] = str(_signed(arg.take(4)))
        elif arg.field == 3:
            args[key] = str(arg.take(3))
        else:
            args[key] = arg.take(6, 2).decode()
        arg.finish()
    sources = []
    while body.field == 47:
        flow = body.take(47, 1)
        if flow in flows:
            raise ValueError("duplicate flow in Hefra trace")
        flows[flow] = sid
    while body.field == 48:
        flow = body.take(48, 1)
        source = flows.get(flow)
        if source is None or source == sid:
            raise ValueError("missing preceding flow source in Hefra trace")
        sources.append(source)
        flows[flow] = None
    return {"id": sid, "t": ts, "d": 0, "name": name, "args": args, "sources": sources}


def read_trace(trace: Path) -> dict:
    """Return report lanes for one complete Hefra capture, in relative ns."""
    if not trace.is_file():
        raise ValueError(f"not a local trace file: {trace}")
    tracks, lanes, flows, levels = {}, {}, {}, {}
    instants = {}
    last = origin = None
    sid = span = invokes = 0
    for ts, body in _packets(trace):
        if ts is None:
            uuid, name = body.take(1), body.take(2, 2).decode()
            counter = body.field == 8
            if last is not None or not uuid or uuid in tracks or (counter and body.take(8, 2)):
                raise ValueError("invalid track descriptor in Hefra trace")
            body.finish()
            tracks[uuid] = (name, None if counter else [])
            continue

        if last is not None and ts < last:
            raise ValueError("out-of-order timestamps in Hefra trace")
        if ts != last:
            instants.clear()
            last = ts
        # The writer appends type and UUID *after* the type-specific payload.
        if body.field == 23:
            event = _slice(body, ts, sid, flows)
            expected = (_BEGIN, _INSTANT)
        elif body.field == 30:
            sample = _signed(body.take(30))
            expected = (_SAMPLE,)
        else:
            expected = (_END,)
        kind, uuid = body.take(9), body.take(11)
        body.finish()
        if uuid not in tracks or kind not in expected:
            raise ValueError("unknown track or mismatched event type in Hefra trace")
        name, stack = tracks[uuid]
        if (kind == _SAMPLE) != (stack is None):
            raise ValueError("mismatched counter track in Hefra trace")
        if kind == _SAMPLE:
            if name.startswith(("50 ", "51 ", "52 ")):
                low, high = levels.get(name, (sample, sample))
                levels[name] = min(low, sample), max(high, sample)
            continue

        visible = _SLICES.match(name)
        if visible:
            if origin is None:
                origin = ts
            span = ts - origin
        if kind == _END:
            if not stack or stack[-1]["t"] >= ts:
                raise ValueError("unmatched slice end in Hefra trace")
            opened = stack.pop()
            opened["d"] = ts - opened["t"]
            continue

        sid += 1  # Perfetto numbers starts, including slices omitted by the report.
        depth = len(stack)
        if kind == _BEGIN:
            if depth >= 256:
                raise ValueError("excessive nesting in Hefra trace")
            stack.append(event)
            instants.pop(uuid, None)
        else:
            # Perfetto stacks coincident instants until the next timestamp.
            depth += instants.get(uuid, 0)
            instants[uuid] = instants.get(uuid, 0) + 1
        if name == "00 Session" and event["name"] == "Invoke":
            invokes += 1
        if visible:
            key = uuid, depth
            if key not in lanes:
                lanes[key] = {"name": name, "depth": depth, "events": []}
            lanes[key]["events"].append(event)

    if invokes != 1 or any(stack for _, stack in tracks.values()):
        raise ValueError("expected one complete 00 Session / Invoke and closed slices in Hefra trace")
    if any(source is not None for source in flows.values()):
        raise ValueError("unterminated flow in Hefra trace")
    if span >= 2**53:
        raise ValueError("trace exceeds the browser's exact nanosecond range")
    for lane in lanes.values():
        for event in lane["events"]:
            event["t"] -= origin

    def natural_order(text):
        return [int(p) if p.isdecimal() else p for p in re.split(r"(\d+)", text)]

    def lane_order(key):
        return natural_order(lanes[key]["name"]), key

    return {"file": trace.name, "span": span, "incomplete": 0,
            "waterlines": [[k, *levels[k]] for k in sorted(levels, key=natural_order)],
            "lanes": [lanes[k] for k in sorted(lanes, key=lane_order)]}
