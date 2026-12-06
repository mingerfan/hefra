"""Static submission DAG, prefetch rings, and happens-before Arena packing."""
from collections import Counter, defaultdict
from dataclasses import replace
import heapq

from .ir import Buffer, CompileError, Launch, StreamEvent, StreamProgram, require
from .sharding import U32, U64, reduction_width


class ScheduleCycle(CompileError):
    pass


class BudgetError(CompileError):
    pass


def topological_sort(events):
    table = {e.id: e for e in events}
    require(len(table) == len(events), "duplicate submission ID")
    following = defaultdict(list)
    counts = {}
    for event in events:
        counts[event.id] = len(set(event.deps))
        for dep in set(event.deps):
            require(dep in table, "unknown submission dependency")
            following[dep].append(event.id)
    # Ready prefetch loads can be submitted before independent compute (no host wait).
    def priority(i):
        return (table[i].op != "stream.param.load", i)

    ready = [priority(i) for i, remaining in counts.items() if not remaining]
    heapq.heapify(ready)
    order = []
    while ready:
        _, i = heapq.heappop(ready)
        order.append(table[i])
        for j in following[i]:
            counts[j] -= 1
            if not counts[j]:
                heapq.heappush(ready, priority(j))
    if len(order) != len(events):
        stuck = [i for i, edges in counts.items() if edges]
        raise ScheduleCycle(f"submission cycle involving timepoints {stuck[:12]}")
    return tuple(order)


def _aligned(n):
    return (n + 255) & ~255


def _happens_before(order):
    """Vector clocks over submission queues, including the logical host queue."""
    clocks, locations, epochs = {}, {}, Counter()
    for e in order:
        clock = {}
        for dependency in e.deps:
            for queue, epoch in clocks[dependency].items():
                clock[queue] = max(epoch, clock.get(queue, 0))
        for queue in e.queues:
            epochs[queue] += 1
            clock[queue] = epochs[queue]
        # Every submission occupies a FIFO. One coordinate suffices for group IDs.
        locations[e.id] = (e.queues[0], clock[e.queues[0]])
        clocks[e.id] = clock

    def before(a, b):
        q, epoch = locations[a]
        return a != b and clocks[b].get(q, 0) >= epoch

    return before


def pack_arena(order, buffers):
    """First fit, preserving only actually ordered aliases; communication is separate."""
    before = _happens_before(order)
    producers, uses = {}, defaultdict(list)
    for e in order:
        for n in e.reads:
            uses[n].append(e.id)
        for n in e.writes:
            producers[n] = e.id
            uses[n].append(e.id)
    offsets, sizes = {}, {}
    intervals = defaultdict(list)
    for name, start in producers.items():
        b = buffers[name]
        if b.kind not in ("transient", "comm"):
            continue
        scope = (b.device, b.kind)
        # Only maximal old readers matter, but checking all accesses is conservative.
        blocked = sorted((off, off+n) for off, n, old in intervals[scope]
                         if not all(before(e, start) for e in uses[old]))
        offset = 0
        for lo, hi in blocked:
            if offset + b.size <= lo:
                break
            offset = _aligned(max(offset, hi))
        intervals[scope].append((offset, b.size, name))
        offsets[name] = offset
        sizes[scope] = max(sizes.get(scope, 0), offset+b.size)
    return offsets, sizes


def _chunk(flow, limit):
    ops = []
    for op in flow.ops:
        ids = op.attrs.get("digit_ids", ())
        if op.attrs.get("kernel") != "key_switch_inner" or len(ids) <= limit:
            ops.append(op)
            continue
        require(len(op.inputs) == 2*len(ids), "KeySwitch chunking expects digits followed by EVK rows")
        acc = ()
        for i in range(0, len(ids), limit):
            end = min(i + limit, len(ids))
            more = end < len(ids)
            part = tuple(replace(b, name=f"{b.name}.partial{i}") for b in op.outputs) if acc or more else op.outputs
            ops.append(replace(op, inputs=op.inputs[i:end] + op.inputs[len(ids)+i:len(ids)+end],
                               outputs=part, attrs=op.attrs | {"digit_ids": ids[i:end], "digit_chunk": i}))
            if acc:
                out = tuple(replace(b, name=f"{b.name}.acc{i}") for b in op.outputs) if more else op.outputs
                ops.append(replace(op, inputs=tuple(b.name for pair in zip(acc, part) for b in pair), outputs=out,
                                   attrs={k: v for k, v in op.attrs.items() if k not in ("zero_digit", "digit_ids")}
                                   | {"kernel": "mod_add_partial", "digit_chunk": i}))
                acc = out
            else:
                acc = part
    return replace(flow, ops=ops)


class _Graph:
    def __init__(self, flow, hw, counts):
        self.flow, self.hw, self.counts = flow, hw, counts
        self.host = flow.metadata.get("host", "host")
        self.devices = {d.id: d for d in hw.devices()}
        self.virtual = {b.name: b for b in flow.inputs}
        self.buffers = self.virtual.copy()
        self.parameters, self.alias, self.producer = {}, {}, {}
        self.tails, self.events, self.h2d, self.indices = {}, [], Counter(), Counter()
        self.history = defaultdict(list)
        self.loaded, self.workspace = {}, Counter()
        self.seen_tables, self.tables = set(), Counter()
        self.host_tail = self.free = None
        self.pinned = 0
        self.collective_seq = Counter()
        self.collective_tail = {}
        self.moduli = {p: int(m) for p, m in flow.metadata.get("crypto_context", {}).get("moduli", ())}

    def event(self, op, queues, reads=(), writes=(), *, deps=(), attrs=None):
        i = len(self.events)
        dependencies = set(deps)
        dependencies.update(self.tails[q] for q in queues if q in self.tails)
        if self.host_tail is not None:
            dependencies.add(self.host_tail)
        dependencies.update(self.producer[n] for n in reads if n in self.producer)
        self.events.append(StreamEvent(i, "stream." + op, queues, reads, writes,
                                       tuple(sorted(dependencies)), attrs or {}))
        self.tails.update((q, i) for q in queues)
        self.producer.update((n, i) for n in writes)
        return i

    def queue(self, device, index):
        if device in self.devices and self.devices[device].backend == "cpu":
            index = 0
        require(device == self.host or device in self.devices and index < self.devices[device].limits.queues,
                f"{device}: invalid queue {index}")
        return ((device, index),)

    def buffer(self, b):
        require(b.name not in self.virtual and b.name not in self.buffers and type(b.size) is int and b.size > 0,
                f"invalid or duplicate buffer {b.name}")
        self.virtual[b.name] = b
        self.buffers[b.name] = b

    def param_ref(self, op):
        b, = op.outputs
        a = op.attrs
        require(a["scope"] in ("raw", "coeff", "pt", "evk") and isinstance(a["key"], str) and a["key"],
                "invalid parameter identity")
        source_size = a.get("descriptor", {}).get("byte_length")
        dst_end = 0
        for src, length, dst in sorted(a["spans"], key=lambda s: s[2]):
            require(all(type(x) is int for x in (src, length, dst)) and src >= 0 and length > 0
                    and dst == dst_end and (source_size is None or src + length <= source_size),
                    "invalid parameter span")
            dst_end += length
        require(dst_end == b.size and b.name not in self.virtual, "parameter size mismatch")
        self.virtual[b.name] = b
        self.parameters[b.name] = a

    def load(self, name):
        if name not in self.parameters or name in self.loaded:
            return
        b = self.virtual[name]
        index = self.indices[b.device] % self.counts[b.device]
        self.indices[b.device] += 1
        slot = f"$slot.{b.device}.{index}"
        cap = max(b.size, self.buffers[slot].size if slot in self.buffers else 0)
        self.buffers[slot] = Buffer(slot, b.device, cap, "slot")
        self.alias[name] = slot
        # Readers of a logical load version are added below, including readers
        # discovered after a subsequent load has already been assigned this slot.
        event = self.event("param.load", self.queue(b.device, 1), writes=(slot,), attrs=self.parameters[name])
        self.history[slot].append(name)
        self.loaded[name] = [event, set()]
        if b.device != self.host:
            self.h2d[b.device] += b.size

    def command(self, op, queue, ins, outs=(), attrs=None, deps=()):
        # Event data dependencies must refer to the logical load, never to the
        # latest physical-slot producer (which can be a different load version).
        deps = (*deps, *(self.loaded[n][0] for n in ins if n in self.loaded))
        reads = tuple(self.alias.get(n, n) for n in ins)
        slots = {n: self.producer.pop(n) for n in reads if n in self.producer and n in self.history}
        i = self.event(op, queue, reads, outs, deps=deps, attrs=attrs)
        self.producer.update(slots)
        for n in ins:
            if n in self.loaded:
                self.loaded[n][1].add(i)
        return i

    def copy(self, src, dst, route, attrs=None):
        b, out = self.virtual[src], self.buffers[dst]
        require(b.size == out.size, "transfer byte lengths differ")
        a = dict(attrs or {}, byte_length=b.size, route=route, src_device=b.device, dst_device=out.device)
        if route == "host_staged":
            pinned = "$host_staged"
            self.pinned = max(self.pinned, b.size)
            self.buffers[pinned] = Buffer(pinned, self.host, self.pinned, "pinned")
            ready = self.command("resource.transfer", self.queue(b.device, 1), (src,), (pinned,),
                                 a | {"route": "d2h", "dst_device": self.host, "stage": "chunk_ready"},
                                 deps=() if self.free is None else (self.free,))
            self.free = self.command("resource.transfer", self.queue(out.device, 1), (pinned,), (dst,),
                                     a | {"route": "h2d", "src_device": self.host, "stage": "chunk_free"}, (ready,))
            self.h2d[out.device] += b.size
        else:
            require(route in ("p2p", "h2d", "d2h", "local"), "invalid transfer route")
            if route == "p2p":
                link = self.hw.query_link(b.device, out.device)
                require(link and link.peer_access, "p2p transfer requires a directed peer link")
            if route == "h2d" and out.device != self.host:
                self.h2d[out.device] += b.size
            self.command("resource.transfer", self.queue(b.device if route == "d2h" else out.device,
                                                         2 if route == "p2p" else 1), (src,), (dst,), a)

    def collective(self, op, outs):
        a = op.attrs
        members, domain = tuple(a["members"]), a["domain"]
        require(members and tuple(self.hw.domain_members(domain)) == members and a["seq_id"] ==
                self.collective_seq[domain] and self.flow.metadata["transport"] == "nccl",
                "invalid collective group or sequence")
        self.collective_seq[domain] += 1
        srcs = tuple(self.virtual[n] for n in op.inputs)
        dsts = tuple(self.buffers[n] for n in outs)
        require(len({(b.size, b.domain, b.batch, b.components) for b in (*srcs, *dsts)}) == 1 and
                all(b.basis == tuple(a["basis"]) for b in (*srcs, *dsts)), "unaligned collective bindings")
        if a["op"] == "p2p":
            src, dst = a["src"], a["dst"]
            require(src != dst and {src, dst} <= set(members) and tuple(b.device for b in srcs) == (src,) and
                    tuple(b.device for b in dsts) == (dst,), "invalid grouped send/recv endpoints")
            ranks = tuple(d for d in members if d in (src, dst))
        else:
            require(tuple(b.device for b in dsts) == members, "missing collective rank")
            ranks = members
        if a["op"] == "all_reduce_mod":
            width = a["acc_width"]
            require(tuple(b.device for b in srcs) == members and width in (32, 64) and
                    a["elem_format"] == (U32 if width == 32 else U64) and
                    tuple(a["moduli"]) == tuple(self.moduli.get(p) for p in a["basis"]) and
                    reduction_width(a["moduli"], len(members), width//8, "nccl") == width and
                    all(b.size == (1 << self.flow.metadata["logN"]) * len(b.basis) * b.components *
                        b.batch * (width//8) for b in (*srcs, *dsts)), "invalid NCCL integer-sum overflow proof")
        elif a["op"] != "p2p":
            require(a["op"] == "broadcast" and len(srcs) == 1 and srcs[0].device == a["root"] in members,
                    "unsupported collective group")
        queues = tuple(self.queue(d, 2)[0] for d in ranks)
        # A grouped send/recv may occupy only a pair of rank FIFOs. Keep
        # the domain's global sequence even for disjoint pairs.
        prior = (self.collective_tail[domain],) if domain in self.collective_tail else ()
        self.collective_tail[domain] = self.command("cmd.collective", queues, op.inputs, outs, a, prior)

    def ext_call(self, op, outs):
        attrs = op.attrs
        require(isinstance(attrs.get("callee"), str) and attrs["callee"].startswith(("bench_", "ext_", "example_"))
                and attrs.get("side_effect", "none") in ("none", "io") and
                all(self.buffers[n].device == self.host for n in outs), "invalid synchronous host import")
        host_args = []
        for n in op.inputs:
            b = self.virtual[n]
            if b.device != self.host:
                view = replace(b, name=f"{n}.host_view.{len(self.events)}", device=self.host, kind="host")
                self.buffer(view)
                self.copy(n, view.name, "d2h")
                n = view.name
            host_args.append(n)
        queue = self.queue(self.host, 0)
        self.command("timepoint.await", queue, tuple(host_args))
        self.host_tail = self.command("cmd.ext_call", queue, tuple(host_args), outs, attrs)

    def run(self):
        require(len(self.buffers) == len(self.flow.inputs) and
                all(b.kind == "external" and b.size > 0 for b in self.flow.inputs), "invalid Flow inputs")
        for op in self.flow.ops:
            if op.op == "flow.param.ref":
                self.param_ref(op)
                continue
            require(all(n in self.virtual for n in op.inputs), f"{op.op}: input used before definition")
            for n in op.inputs:
                self.load(n)
            for b in op.outputs:
                self.buffer(b)
            outs = tuple(b.name for b in op.outputs)
            a = op.attrs
            if op.op == "flow.tensor.transfer":
                src, = op.inputs
                dst, = outs
                self.copy(src, dst, a["route"], a)
            elif op.op == "flow.collective":
                self.collective(op, outs)
            elif op.op == "flow.ext_call":
                self.ext_call(op, outs)
            else:
                require(op.op in ("flow.dispatch", "flow.extern_kernel", "flow.dist.gather",
                                  "flow.dist.split", "flow.dist.reshard"), f"cannot schedule {op.op}")
                Launch(a["grid"], a["block"], a["smem"])
                limit = self.hw.device_limits(op.device).shared_mem_per_block or 0
                require(a["smem"] <= limit and all(self.virtual[n].device == op.device for n in (*op.inputs, *outs)),
                        "illegal launch shared memory or nonlocal dispatch buffer")
                workspace, tables = a.get("workspace", 0), a.get("persistent_tables", 0)
                require(all(type(n) is int and n >= 0 for n in (workspace, tables)), "invalid workspace bound")
                if workspace and a.get("workspace_kind") == "transient":
                    scratch = Buffer(f"$scratch.{len(self.events)}", op.device, workspace)
                    self.buffer(scratch)
                    outs += (scratch.name,)
                else:
                    self.workspace[op.device] = max(self.workspace[op.device], workspace)
                    if workspace:
                        n = f"$library.{op.device}"
                        self.buffers[n] = Buffer(n, op.device, self.workspace[op.device], "library")
                        outs += (n,)
                table_key = (op.device, a.get("symbol", a["kernel"]))
                if tables and table_key not in self.seen_tables:
                    self.tables[op.device] += tables
                    self.seen_tables.add(table_key)
                self.command("cmd.fill" if a["kernel"] == "fill_zero" else "cmd.dispatch", self.queue(op.device, 0),
                             op.inputs, outs, a)

        outputs, returned = [], set()
        for n in self.flow.outputs:
            require(n in self.virtual, "unknown Flow return value")
            self.load(n)
            b = self.virtual[n]
            if n not in self.alias and b.kind != "external" and n not in returned:
                self.buffers[n] = replace(b, kind="external")
                outputs.append(n)
                returned.add(n)
            else:
                out = replace(b, name=f"$output.{len(outputs)}", kind="external")
                self.buffer(out)
                self.copy(n, out.name, "local")
                outputs.append(out.name)
        # Use the union of all reads of the previous version, not a single
        # linear last use. If a dispatch reads two versions, this creates a cycle.
        for names in self.history.values():
            for old, new in zip(names, names[1:]):
                first, readers = self.loaded[old]
                i = self.loaded[new][0]
                event = self.events[i]
                self.events[i] = replace(event, deps=tuple(sorted(set(event.deps) | (readers or {first}))),
                                         attrs=event.attrs | {"prior_readers": tuple(sorted(readers))})
        return topological_sort(self.events), tuple(outputs)


def schedule(flow, query, *, slots=2, budgets=None, persistent_tables=None, library_workspace=None,
             safety_margin=None, pinned_budget=None):
    """Allocate static slots; try ring expansion, then digit chunking on pressure."""
    require(type(slots) is int and slots > 0, "slot count must be positive")
    devices = {d.id: d for d in query.devices()}
    budgets, persistent_tables, library_workspace, safety_margin = (
        x or {} for x in (budgets, persistent_tables, library_workspace, safety_margin))
    for mapping in (budgets, persistent_tables, library_workspace, safety_margin):
        require(set(mapping) <= devices.keys() and all(type(n) is int and n >= 0 for n in mapping.values()),
                "invalid VRAM configuration")
    require(pinned_budget is None or type(pinned_budget) is int and pinned_budget >= 0, "invalid pinned budget")
    maxima = Counter(b.device for op in flow.ops if op.op == "flow.param.ref" for b in op.outputs)
    counts = {d: min(slots, n) for d, n in maxima.items()}

    def attempt(candidate, ring, diagnostics):
        graph = _Graph(candidate, query, ring)
        order, outputs = graph.run()
        offsets, sizes = pack_arena(order, graph.buffers)
        ledger = {}
        active = ({b.device for b in graph.buffers.values()} | set(candidate.metadata.get("members", ())) |
                  budgets.keys() | persistent_tables.keys() | library_workspace.keys() | safety_margin.keys())
        for d in sorted(active & devices.keys()):
            by_kind = Counter()
            for b in graph.buffers.values():
                if b.device == d:
                    by_kind[b.kind] += b.size
            entry = dict(external_io=by_kind["external"],
                         persistent_tables=by_kind["persistent"] + graph.tables[d] + persistent_tables.get(d, 0),
                         K_slots=by_kind["slot"], transient_arena=sizes.get((d, "transient"), 0),
                         comm_buffers=sizes.get((d, "comm"), 0),
                         library_workspace=max(library_workspace.get(d, 0), graph.workspace[d]),
                         safety_margin=safety_margin.get(d, 0))
            entry["peak_bytes"] = sum(entry.values())
            entry["budget_bytes"] = min(budgets.get(d, devices[d].limits.memory_bytes), devices[d].limits.memory_bytes)
            if entry["peak_bytes"] > entry["budget_bytes"]:
                raise BudgetError(f"{d}: peak VRAM {entry['peak_bytes']} exceeds budget {entry['budget_bytes']}")
            ledger[d] = entry
        if pinned_budget is not None and graph.pinned > pinned_budget:
            raise BudgetError(f"pinned staging {graph.pinned} exceeds budget {pinned_budget}")
        meta = candidate.metadata | dict(h2d_bytes=dict(graph.h2d), pinned_bytes=graph.pinned,
                                         slot_counts={d: min(n, graph.indices[d]) for d, n in ring.items()},
                                         scheduler_diagnostics=diagnostics)
        return StreamProgram(order, graph.buffers, outputs, tuple(b.name for b in candidate.inputs), offsets,
                             ledger, meta, candidate.binaries, candidate.executables, candidate.param_blobs)

    diagnostics = []
    try:
        return attempt(flow, counts, ())
    except ScheduleCycle as exc:
        diagnostics.append(str(exc))
        expanded = counts.copy()
        while any(n < maxima[d] for d, n in expanded.items()):
            expanded = {d: min(maxima[d], n + 1) for d, n in expanded.items()}
            try:
                return attempt(flow, expanded, (*diagnostics, "expanded prefetch slots"))
            except ScheduleCycle:
                continue
            except BudgetError as failure:
                diagnostics.append(str(failure))
                break
    except BudgetError as exc:
        diagnostics.append(str(exc))
    for limit in dict.fromkeys((slots, 1)):
        chunked = _chunk(flow, limit)
        if chunked.ops == flow.ops:
            continue
        try:
            return attempt(chunked, counts, (*diagnostics, f"digit-chunked (limit {limit})"))
        except (ScheduleCycle, BudgetError) as failure:
            diagnostics.append(str(failure))
    raise BudgetError("no cycle-free schedule within budget: " + "; ".join(diagnostics))
