"""Topology injection and lowering of the verified RNS DAG to physical Flow."""

from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path

from ..hw import load_query
from .ir import (Buffer, FlowOp, FlowProgram, Layout, Tensor, canonical_json, launch,
                 require, verify_scale)


U32 = "canonical_u32_le"
U64 = "canonical_u64_le"
DUAL_PRIME = 1
OPAQUE_RESEARCH = 4
POINTWISE = {"poly_add", "poly_sub", "poly_neg", "poly_mul", "poly_madd", "mod_reduce"}


def select_residue_format(primes, working_prime_universe, ordered_P, supports_u32):
    ids = (*working_prime_universe, *ordered_P)
    require(ids and len(set(ids)) == len(ids) and all(p in primes for p in ids),
            "invalid frozen prime universe")
    values = [primes[p] for p in ids]
    require(len(set(values)) == len(values) and all(type(m) is int and 2 < m < 2**64 and m % 2
                                                    for m in values), "invalid prime values")
    return (U32, 4) if supports_u32 and all(m < 2**30 for m in values) else (U64, 8)


def reduction_width(primes, ranks, elem_bytes, transport):
    """None denotes gather + canonical mod-add, not a wrapping integer sum."""
    require(type(ranks) is int and ranks > 0 and elem_bytes in (4, 8), "invalid reduction shape")
    limits = tuple(ranks * (m - 1) for m in primes)
    return next((w for w in (32, 64) if transport == "nccl" and w >= elem_bytes * 8
                 and all(0 <= bound < 2**w for bound in limits)), None)


@dataclass(frozen=True)
class Evk:
    key: str
    digits: tuple[int, ...]
    targets: tuple
    direction: tuple[str, str]
    keyset_id: str = ""
    kind: str = "relin"
    galois_elt: int | None = None


def evk_spans(evk, digits, targets, N, elem_bytes, components=(0, 1)):
    """Packed source layout is [stored digit][ordered target][component][N]."""
    require(len(set(evk.digits)) == len(evk.digits) and len(set(evk.targets)) == len(evk.targets)
            and len(set(digits)) == len(digits) and len(set(targets)) == len(targets)
            and set(digits) <= set(evk.digits) and set(targets) <= set(evk.targets)
            and set(components) <= {0, 1} and len(set(components)) == len(components),
            "invalid EVK coordinates")
    dindex, pindex = ({p: i for i, p in enumerate(ids)} for ids in (evk.digits, evk.targets))
    row, dst, spans = N * elem_bytes, 0, []
    for digit in digits:
        for p in targets:
            for c in components:
                src = ((dindex[digit] * len(evk.targets) + pindex[p]) * 2 + c) * row
                if spans and spans[-1][0] + spans[-1][1] == src:
                    off, length, prev_dst = spans[-1]
                    spans[-1] = (off, length + row, prev_dst)
                else:
                    spans.append((src, row, dst))
                dst += row
    return tuple(spans)


@dataclass(frozen=True)
class KernelProvider:
    """Resolved Dispatch ABI sidecar. Approval records are supplied separately."""
    binary: bytes | Path
    entry: str
    target: str
    binding_format: str
    contract_sha256: str
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    device: str | None = None
    workspace: int = 0
    persistent_tables: int = 0
    sidecar: dict = field(default_factory=dict)


def approval_record(provider, binary, *, context_id, params, numerical_transfer_sha256):
    return {"binary_sha256": sha256(binary).hexdigest(), "entry": provider.entry,
            "target": provider.target, "binding_format": provider.binding_format,
            "contract_sha256": provider.contract_sha256, "context_id": context_id,
            "numerical_transfer_sha256": numerical_transfer_sha256, "params": params,
            "sidecar_sha256": sha256(canonical_json({"sidecar": provider.sidecar,
                "workspace": provider.workspace, "tables": provider.persistent_tables})).hexdigest(),
            "inputs": [t.signature() for t in provider.inputs],
            "outputs": [t.signature() for t in provider.outputs]}


def inject_topology(target_path, profile_path=None, placement_path=None):
    return load_query(target_path, profile_path, placement_path)


class _Lower:
    def __init__(self, program, query, domain, mode, batch_parallel, supports_u32,
                 providers, approvals, research):
        self.p, self.hw = program, query
        config = query.normalized
        target = config["target"]
        self.devices = {d.id: d for d in query.devices()}
        require(not target["spmd_multi_node"] and len({d.node_id for d in self.devices.values()}) == 1,
                "v0 requires a single node")
        self.domains = {d["id"]: d for d in target["collective_domains"]}
        if domain is None and self.domains:
            require(len(self.domains) == 1, "select a collective domain explicitly")
            domain = next(iter(self.domains))
        if domain is not None:
            require(domain in self.domains, "unknown selected collective domain")
            self.members = query.domain_members(domain)
            self.transport = self.domains[domain]["transport"]
            if self.transport in ("pcie", "nvlink"):
                self.transport = "p2p"
            require(all(self.devices[d].backend == "cuda" for d in self.members),
                    "collective domains must contain GPUs")
        else:
            gpu = tuple(d.id for d in self.devices.values() if d.backend == "cuda")
            require(len(gpu) <= 1, "multi-GPU target requires an explicit domain")
            self.members = gpu or (next(iter(self.devices)),)
            self.transport = "p2p"
        self.domain = domain or "single_device"
        self.host = next((d.id for d in self.devices.values() if d.backend == "cpu"), "host")
        for d in self.members:
            require(query.device_limits(d).queues >= (3 if self.devices[d].backend == "cuda" else 1),
                    f"{d}: insufficient queues")
        if self.transport == "p2p":
            require(all((link := query.query_link(s, d)) and link.peer_access
                        for s in self.members for d in self.members if s != d),
                    "p2p domain requires every directed peer link")
        u32_capable = all(self.devices[d].backend == "cuda" and
                          any(t.startswith("cuda-sm") for t in self.devices[d].exec_targets)
                          for d in self.members)
        self.format, self.elem = select_residue_format(program.primes, program.working_prime_universe,
                                                       program.ordered_P, u32_capable and supports_u32)
        require(type(program.logN) is int and 0 < program.logN <= 30, "invalid logN")
        require(mode in ("A", "B"), "unknown KeySwitch sharding mode")
        self.N = 1 << program.logN
        self.mode, self.batch_parallel = mode, batch_parallel
        self.providers, self.approvals, self.research = providers, approvals, research
        self.placements = (config["placement"] or {}).get("placements", {})
        self.used_placements = set()
        self.ops, self.inputs, self.values, self.layouts, self.types = [], [], {}, {}, {}
        self.binaries, self.evk_refs, self.raw_refs = {}, {}, {}
        self.serial, self.seq = 0, 0
        require(program.numeric_conclusion in ("Proven Safe", "Unknown"), "invalid Stage 1 conclusion")
        self.meta = dict(residue_format=self.format, elem_bytes=self.elem, logN=program.logN,
                         context_id=program.context_id, encoder_convention=program.encoder_convention,
                         transport=self.transport, domain=self.domain, members=self.members,
                         target=target, hardware_fingerprint=query.fingerprint, feature_bits=0,
                         numeric_conclusion=program.numeric_conclusion, opaque_calls=[], reductions=[],
                         host=self.host, crypto_context=dict(logN=program.logN,
                             working_prime_universe=program.working_prime_universe, ordered_P=program.ordered_P,
                             moduli=[(p, str(program.primes[p])) for p in program.working_prime_universe + program.ordered_P],
                             primitive_roots=[(p, str(program.roots[p])) for p in program.working_prime_universe + program.ordered_P
                                              if p in program.roots]))
        self.unknown = set()

    def tensor(self, t):
        require(len(set(t.basis)) == len(t.basis) and set(t.basis) <=
                set(self.p.working_prime_universe + self.p.ordered_P), f"{t.name}: invalid ordered basis")
        require(type(t.components) is int and t.components > 0 and type(t.batch) is int and t.batch > 0
                and t.domain in ("coeff", "ntt") and type(t.raw_bytes) is int and t.raw_bytes >= 0,
                f"{t.name}: invalid frozen port")
        if t.scale_bits is not None:
            verify_scale(t.scale_bits)

    def new(self, device, basis=(), domain="", components=1, batch=1, *, size=None, kind="transient"):
        self.serial += 1
        return Buffer(f"v{self.serial}", device, self.N * self.elem * len(basis) * components * batch
                      if size is None else size, kind, tuple(basis), domain, components, batch)

    def place(self, t, previous=None, *, rebalance=False):
        override = self.placements.get(t.name)
        basis = t.basis
        require(basis, f"{t.name}: missing physical basis")
        if override is not None:
            self.used_placements.add(t.name)
            if "device" in override:
                require(override["device"] in self.members, f"{t.name}: device outside selected domain")
                layout = Layout(self.domain, "limb", self.members,
                                tuple(basis if d == override["device"] else () for d in self.members))
            else:
                require(override["domain"] == self.domain and override["axis"] in ("limb", "batch")
                        and override["kind"] == "shard", f"{t.name}: unsupported placement")
                layout = Layout(self.domain, override["axis"], self.members,
                                tuple(tuple(row) for row in override["rank_map"]))
        elif previous and not rebalance and (previous.axis == "batch" or
                                              set(basis) <= set().union(*map(set, previous.rank_map))):
            layout = replace(previous, rank_map=tuple(tuple(p for p in basis if p in row)
                             for row in previous.rank_map)) if previous.axis == "limb" else previous
        else:
            axis = "batch" if self.batch_parallel else "limb"
            ids = basis if axis == "limb" else tuple(range(t.batch))
            parts = self.partition(ids)
            layout = Layout(self.domain, axis, self.members, parts)
        ids = basis if layout.axis == "limb" else tuple(range(t.batch))
        for row in layout.rank_map:
            require(tuple(i for i in ids if i in row) == row, f"{t.name}: stale or reordered placement")
        require(Counter(i for row in layout.rank_map for i in row) == Counter(ids),
                f"{t.name}: placement must cover each active {layout.axis} exactly once")
        return layout

    def partition(self, ids):
        q, r = divmod(len(ids), len(self.members))
        return tuple(tuple(ids[i*q+min(i,r):(i+1)*q+min(i+1,r)]) for i in range(len(self.members)))

    def buffers(self, t, layout, *, kind="transient"):
        return {d: self.new(d, row if layout.axis == "limb" else t.basis, t.domain, t.components,
                            t.batch if layout.axis == "limb" else len(row), kind=kind)
                for d, row in zip(self.members, layout.rank_map) if row}

    def emit(self, opname, inputs, outputs, device="", **attrs):
        self.ops.append(FlowOp("flow." + opname, tuple(b.name for b in inputs), tuple(outputs), device, attrs))

    def kernel(self, name, ins, outs, device, *, op="dispatch", **attrs):
        size = max((b.size for b in (*outs, *ins)), default=self.elem)
        self.emit(op, ins, outs, device, kernel=name, binding_format=self.format,
                  **(launch(size // self.elem) | attrs))

    def transfer(self, b, dst):
        if dst == b.device:
            return b
        link = self.hw.query_link(b.device, dst)
        route = ("host_staged" if self.transport == "host_staged" else
                 "h2d" if b.device == self.host else "d2h" if dst == self.host else
                 "p2p" if link and link.peer_access else
                 "host_staged" if link and link.transport == "host_staged" else None)
        if self.host in (b.device, dst):
            route = "h2d" if b.device == self.host else "d2h"
        kind = "host" if dst == self.host else "comm"
        out = self.new(dst, b.basis, b.domain, b.components, b.batch, size=b.size, kind=kind)
        if route is not None:
            self.emit("tensor.transfer", (b,), (out,), dst, route=route)
        else:
            require(self.transport == "nccl" and {b.device, dst} <= set(self.members),
                    f"no transfer route {b.device} -> {dst}")
            self.emit("collective", (b,), (out,), op="p2p", domain=self.domain, seq_id=self.seq,
                      members=self.members, src=b.device, dst=dst, basis=b.basis, elem_format=self.format)
            self.seq += 1
        return out

    def assemble(self, sources, indices, axis, dst, t, *, op="dist.gather"):
        """Move ordered subsets only, then assemble by logical coordinates (not rank order)."""
        ins, picks = [], []
        for b, row in sources:
            part = tuple(p for p in indices if p in row)
            if not part:
                continue
            if part != row:
                sliced = self.new(b.device, part if axis == "limb" else b.basis, b.domain,
                                  b.components, b.batch if axis == "limb" else len(part))
                self.kernel("slice", (b,), (sliced,), b.device, op="dist.split", axis=axis,
                            indices=part, positions=tuple(row.index(p) for p in part))
                b = sliced
            ins.append(self.transfer(b, dst))
            picks.append(part)
        require(Counter(i for row in picks for i in row) == Counter(indices), "invalid gather coverage")
        if len(ins) == 1 and picks[0] == indices:
            return ins[0]
        out = self.new(dst, indices if axis == "limb" else t.basis, t.domain, t.components,
                       t.batch if axis == "limb" else len(indices))
        self.kernel("assemble", tuple(ins), (out,), dst, op=op, axis=axis,
                    source_indices=tuple(picks), indices=indices)
        return out

    def align(self, name, layout, dst, indices=None):
        t, src, values = self.types[name], self.layouts[name], self.values[name]
        if indices is None:
            indices = layout.rank_map[self.members.index(dst)]
        sources = tuple((values[d], row) for d, row in zip(src.members, src.rank_map) if row)
        if src.axis != layout.axis:
            full = self.assemble(sources, t.basis if src.axis == "limb" else tuple(range(t.batch)),
                                 src.axis, dst, t)
            sources = ((full, t.basis if layout.axis == "limb" else tuple(range(t.batch))),)
        return self.assemble(sources, indices, layout.axis, dst, t, op="dist.reshard")

    def collect(self, opname, ins, basis, *, width=None, root=None):
        if len(self.members) == 1 and opname != "all_reduce_mod":
            return ins
        exemplar = next(iter(ins.values()))
        if self.transport == "nccl":
            out = {d: self.new(d, basis, exemplar.domain, exemplar.components, exemplar.batch,
                               size=exemplar.size, kind="comm") for d in self.members}
            self.emit("collective", (ins[d] for d in self.members if d in ins), out.values(),
                      op=opname, domain=self.domain, seq_id=self.seq, members=self.members, root=root,
                      basis=basis, elem_format=(U64 if width == 64 else self.format), acc_width=width,
                      moduli=tuple(self.p.primes[p] for p in basis))
            self.seq += 1
            return out
        require(opname == "broadcast", "non-NCCL collectives must expand into explicit transfers")
        return {d: self.transfer(exemplar, d) for d in self.members}

    def rescale(self, op):
        src, = op.inputs
        t, = op.outputs
        source = self.types[src]
        dropped = tuple(p for p in reversed(source.basis) if p not in t.basis)
        require(source.domain == t.domain == "coeff" and set(t.basis) <= set(source.basis) and
                len(dropped) in ((1,) if op.op == "rescale_last" else (1, 2)),
                "unsupported rescale (requires coeff domain, A=empty and one or two dropped primes)")
        layout = self.layouts[src]
        if len(dropped) == 2:
            self.meta["feature_bits"] |= DUAL_PRIME
        values, basis = self.values[src], source.basis
        for step, prime in enumerate(dropped):
            newbasis = tuple(p for p in basis if p != prime)
            next_layout = layout if layout.axis == "batch" else replace(layout, rank_map=tuple(
                tuple(p for p in row if p != prime) for row in layout.rank_map))
            new = self.buffers(replace(t, basis=newbasis), next_layout)
            if layout.axis == "limb":
                root = next(d for d, row in zip(self.members, layout.rank_map) if prime in row)
                top = self.assemble(((values[root], values[root].basis),), (prime,), "limb", root, source)
                broadcast = self.collect("broadcast", {root: top}, (prime,), root=root)
            else:
                broadcast = {}
            for d, out in new.items():
                args = (values[d], broadcast[d]) if d in broadcast else (values[d],)
                attrs = dict(dropped_prime=prime, modulus=str(self.p.primes[prime]), step=step)
                if step == len(dropped) - 1 and t.scale_bits is not None:
                    attrs["scale_bits"] = t.scale_bits
                self.kernel("rescale_last", args, (out,), d, **attrs)
            values, basis, layout = new, newbasis, next_layout
        self.record_with_placement(t, values, layout)

    def record_with_placement(self, t, values, layout, *, rebalance=False):
        self.values[t.name], self.layouts[t.name] = values, layout
        dst = self.place(t, layout, rebalance=rebalance)
        if dst != layout or any(b.basis != tuple(p for p in t.basis if p in b.basis) for b in values.values()):
            self.values[t.name] = {d: self.align(t.name, dst, d) for d, row in
                                   zip(self.members, dst.rank_map) if row}
            self.layouts[t.name] = dst

    def evk_row(self, evk, digit_ids, targets, device):
        spans = evk_spans(evk, digit_ids, targets, self.N, self.elem)
        b = self.new(device, targets, "ntt", 2, size=sum(span[1] for span in spans))
        self.emit("param.ref", (), (b,), device, scope="evk", key=evk.key, spans=spans,
                  descriptor=dict(context_id=self.p.context_id, keyset_id=evk.keyset_id,
                                  direction=evk.direction, kind=evk.kind, galois_elt=evk.galois_elt,
                                  ordered_prime_ids=evk.targets, digit_ids=evk.digits,
                                  byte_length=len(evk.digits)*len(evk.targets)*2*self.N*self.elem,
                                  residue_format=self.format), digit_ids=digit_ids, targets=targets)
        return b

    def key_switch(self, op, source_name, blocks, evk):
        source = self.types[source_name]
        layout = self.layouts[source_name]
        targets = source.basis + self.p.ordered_P
        ids = tuple(op.attrs["active_digit_ids"])
        require(source.domain == "coeff" and source.components == 1 and self.p.ordered_P and
                not set(source.basis) & set(self.p.ordered_P) and len(ids) == len(set(ids)) and set(ids) == set(blocks)
                and Counter(p for row in blocks.values() for p in row) == Counter(source.basis)
                and all(tuple(p for p in source.basis if p in row) == tuple(row) and row for row in blocks.values()),
                "KeySwitch requires one ordered source block per active digit")
        require(isinstance(evk, Evk) and evk.key and len(evk.direction) == 2 and all(evk.direction)
                and evk.direction == tuple(op.attrs["direction"]) and set(targets) <= set(evk.targets),
                "KeySwitch EVK basis or direction mismatch")
        require(len(op.outputs) in (1, 2) and sum(t.components for t in op.outputs) == 2
                and all(t.batch == source.batch for t in op.outputs), "KeySwitch produces two components")
        mode = op.attrs.get("mode", self.mode)
        require(mode in ("A", "B"), "unknown KeySwitch mode")
        slices = dict(zip(self.members, layout.rank_map))
        batch_mode = layout.axis == "batch"
        local_targets = {d: (targets if batch_mode and row else () if batch_mode else
                             tuple(row) + self.p.ordered_P) for d, row in slices.items()}
        if op.attrs.get("P_local") is not None:
            declared = tuple(tuple(row) for row in op.attrs["P_local"])
            require(mode == "B" and not batch_mode and len(declared) == len(self.members) and
                    Counter(p for row in declared for p in row) == Counter(self.p.ordered_P) and
                    all(tuple(p for p in self.p.ordered_P if p in row) == row for row in declared),
                    "invalid P_local layout")
            local_targets = {d: slices[d] + row for d, row in zip(self.members, declared)}
        digit_place = op.attrs.get("digit_placement")
        if digit_place is not None:
            entry = self.placements.get(digit_place, {})
            require(mode == "A" and not batch_mode and entry.get("domain") == self.domain and
                    entry.get("axis") == "digit" and entry.get("kind") == "shard", "invalid digit placement")
            self.used_placements.add(digit_place)
            ownership = tuple(tuple(row) for row in entry["rank_map"])
            require(Counter(i for row in ownership for i in row) == Counter(ids), "stale digit placement")
        else:
            ownership = self.partition(ids)
        partials = {}
        for d, owned in zip(self.members, ownership):
            goal = targets if mode == "A" and not batch_mode else local_targets[d]
            if not goal:
                continue
            batch = len(slices[d]) if batch_mode else source.batch
            digits = owned if mode == "A" and not batch_mode else ids
            rows, inputs = [], []
            for digit in digits:
                src = self.align(source_name, layout, d, slices[d] if batch_mode else tuple(blocks[digit]))
                coeff = self.new(d, goal, "coeff", batch=batch)
                self.kernel("mod_up", (src,), (coeff,), d, digit_id=digit, source_basis=tuple(blocks[digit]),
                            target_basis=goal, centered=True)
                ntt = self.new(d, goal, "ntt", batch=batch)
                self.kernel("ntt", (coeff,), (ntt,), d)
                inputs.append(ntt)
                rows.append(self.evk_row(evk, (digit,), goal, d))
            partial = self.new(d, goal, "ntt", 2, batch)
            self.kernel("key_switch_inner" if digits else "fill_zero", (*inputs, *rows), (partial,), d,
                        digit_ids=digits, mode=mode, targets=goal, zero_digit=not digits)
            partials[d] = partial
        if not batch_mode and mode == "A" and len(self.members) > 1:
            moduli = tuple(self.p.primes[q] for q in targets)
            width = reduction_width(moduli, len(self.members), self.elem, self.transport)
            self.meta["reductions"].append(dict(targets=targets, acc_width=width,
                                                bounds=[str(len(self.members)*(m-1)) for m in moduli]))
            if width is not None:
                if width > 8 * self.elem:
                    for d, b in partials.items():
                        wide = replace(self.new(d, targets, "ntt", 2, b.batch, kind="comm"), size=b.size*2)
                        self.kernel("zero_extend_u32_to_u64", (b,), (wide,), d)
                        partials[d] = wide
                sums = self.collect("all_reduce_mod", partials, targets, width=width)
                for d, b in sums.items():
                    out = self.new(d, targets, "ntt", 2, b.batch)
                    self.kernel("mod_reduce", (b,), (out,), d, acc_width=width, targets=targets)
                    partials[d] = out
            else:
                # Pairwise gather and modular accumulation; never form an unbounded raw sum.
                old = partials.copy()
                for d, acc in old.items():
                    for peer, b in old.items():
                        if peer == d:
                            continue
                        received = self.transfer(b, d)
                        out = self.new(d, targets, "ntt", 2, b.batch)
                        self.kernel("mod_add", (acc, received), (out,), d, targets=targets,
                                    collective="all_gather", domain=self.domain)
                        acc = out
                    partials[d] = acc
        # Keep local Q + full P. A partitioned P is explicitly assembled across owners.
        distributed = partials.copy()
        for d, row in slices.items():
            want = targets if batch_mode else row + self.p.ordered_P
            if not want or not row and (batch_mode or not op.attrs.get("explicit_ntt")):
                continue
            if d not in distributed or distributed[d].basis != want:
                if d in distributed and set(want) <= set(distributed[d].basis):
                    sources = ((distributed[d], distributed[d].basis),)
                else:
                    sources = tuple((b, b.basis) for b in distributed.values())
                partials[d] = self.assemble(sources, want, "limb", d, replace(source, components=2, domain="ntt"))
        out_maps = [{} for _ in op.outputs]
        for d, row in slices.items():
            if not row and (batch_mode or not op.attrs.get("explicit_ntt")):
                continue
            part = partials[d]
            offset = 0
            for t, mapping in zip(op.outputs, out_maps):
                basis = part.basis
                value = self.new(d, basis, "ntt", t.components, part.batch)
                self.kernel("component_slice", (part,), (value,), d, component_offset=offset)
                offset += t.components
                if t.domain == "coeff":
                    coeff = self.new(d, basis, "coeff", t.components, part.batch)
                    self.kernel("intt", (value,), (coeff,), d)
                    output_basis = t.basis if batch_mode else row
                    value = self.new(d, output_basis, "coeff", t.components, part.batch)
                    self.kernel("mod_down", (coeff,), (value,), d, auxiliary_basis=self.p.ordered_P)
                mapping[d] = value
        for t, mapping in zip(op.outputs, out_maps):
            if op.attrs.get("explicit_ntt"):
                require(t.domain == "ntt" and t.basis == targets, "invalid key_switch_inner result type")
                # Keep replicated P for the immediate INTT/mod_down chain. One rank owns
                # each P limb logically; the other copies can still be consumed locally.
                if batch_mode:
                    out_layout = layout
                else:
                    out_layout = replace(layout, rank_map=tuple(row + (self.p.ordered_P if i == 0 else ())
                                                               for i, row in enumerate(layout.rank_map)))
                self.values[t.name], self.layouts[t.name] = mapping, out_layout
            else:
                require(t.domain == "coeff" and t.basis == source.basis, "invalid KeySwitch result type")
                self.record_with_placement(t, mapping, layout)

    def opaque(self, op):
        callee = op.attrs["callee"]
        require(self.research and callee in self.providers, f"{callee}: research provider not authorized/resolved")
        provider = self.providers[callee]
        d = provider.device or self.members[0]
        evks = tuple(self.evk_refs[n] for n in op.inputs if n in self.evk_refs)
        names = tuple(n for n in op.inputs if n not in self.evk_refs)
        require(d in self.members and self.hw.supports_exec_target(d, provider.target) and
                provider.binding_format == self.format and provider.contract_sha256 == op.attrs["contract_sha256"]
                and [t.signature() for t in provider.inputs] == [self.types[n].signature() for n in names]
                and [t.signature() for t in provider.outputs] == [t.signature() for t in op.outputs]
                and tuple(provider.sidecar.get("evk_directions", ())) == tuple(e.direction for e in evks)
                and provider.sidecar.get("communication", "none") == "none" and provider.entry,
                f"{callee}: incompatible provider contract/ports/target")
        require(all(type(n) is int and n >= 0 for n in (provider.workspace, provider.persistent_tables)),
                "invalid opaque workspace/table bound")
        binary = provider.binary.read_bytes() if isinstance(provider.binary, Path) else provider.binary
        require(isinstance(binary, bytes) and binary, f"{callee}: empty provider binary")
        record = approval_record(provider, binary, context_id=self.p.context_id, params=op.attrs.get("params", {}),
                                 numerical_transfer_sha256=op.attrs.get("numerical_transfer_sha256"))
        approved = (bool(record["numerical_transfer_sha256"]) and
                    any(canonical_json(a) == canonical_json(record) for a in self.approvals))
        conclusion = approved and op.attrs.get("numerical_precondition_proven") is True
        self.meta["feature_bits"] |= OPAQUE_RESEARCH
        if not conclusion:
            self.meta["numeric_conclusion"] = "Unknown"
            self.unknown.update(t.name for t in op.outputs)
        self.meta["opaque_calls"].append(dict(callee=callee, binary_sha256=record["binary_sha256"],
                                             approved=approved, numerical="Proven Safe" if conclusion else "Unknown",
                                             approval_identity=sha256(canonical_json(record)).hexdigest(),
                                             outputs=tuple(t.name for t in op.outputs)))
        symbol = f"opaque_{callee}_{sha256(canonical_json(record)).hexdigest()}"
        self.binaries[symbol] = (provider.target, binary)
        srcs = []
        for n in op.inputs:
            if n in self.evk_refs:
                evk = self.evk_refs[n]
                srcs.append(self.evk_row(evk, evk.digits, evk.targets, d))
            else:
                tensor = self.types[n]
                srcs.append(self.align(n, Layout(self.domain, "limb", self.members, ()), d, tensor.basis))
        outs = tuple(self.new(d, t.basis, t.domain, t.components, t.batch) for t in op.outputs)
        self.kernel(symbol, tuple(srcs), outs, d, op="extern_kernel", symbol=symbol, entry=provider.entry,
                    manifest_ref=record["sidecar_sha256"], workspace=provider.workspace,
                    persistent_tables=provider.persistent_tables, params=op.attrs.get("params", {}))
        previous = self.layouts[names[0]] if names else None
        for t, b in zip(op.outputs, outs):
            src = Layout(self.domain, "limb", self.members, tuple(t.basis if dev == d else () for dev in self.members))
            self.values[t.name], self.layouts[t.name] = {d: b}, src
            dst = self.place(t, previous or src, rebalance=op.attrs.get("rebalance", False))
            self.values[t.name] = {dev: self.align(t.name, dst, dev) for dev, row in
                                   zip(self.members, dst.rank_map) if row}
            self.layouts[t.name] = dst

    def encode(self, op):
        raw, = op.inputs
        t, = op.outputs
        require(t.domain == "ntt" and t.components == 1 and t.scale_bits is not None,
                "encode requires a frozen NTT plaintext type")
        # Raw coefficients are shared across the batch; each local slice has its own preparation.
        layout = self.place(t)
        self.values[t.name], self.layouts[t.name] = self.buffers(t, layout), layout
        is_const = raw in self.raw_refs
        require(is_const or (raw in self.values and self.types[raw].raw_bytes), "invalid raw input")
        attrs = dict(op.attrs, is_const=is_const, scale_bits=t.scale_bits, plaintext=t.name,
                     basis=t.basis, dist_layout=layout)
        if is_const:
            attrs.update(self.raw_refs[raw])
        for d, out in self.values[t.name].items():
            ins = () if is_const else tuple(self.values[raw].values())
            self.emit("encode_plain", ins, (out,), d, **attrs)

    def generic(self, op):
        name = op.op
        require(name in POINTWISE | {"ntt", "intt", "automorphism", "drop_limbs", "mod_raise", "mod_up", "mod_down",
                                      "ct_pack", "ct_unpack", "pt_unpack"}, f"unsupported rns.{name}")
        first = self.types[op.inputs[0]]
        prev = self.layouts[first.name]
        t = op.outputs[0]
        require(all(self.types[n].batch == t.batch for n in op.inputs), "batch mismatch")
        if name in POINTWISE - {"mod_reduce"}:
            require(all((self.types[n].basis, self.types[n].domain) == (t.basis, t.domain) for n in op.inputs)
                    and (name not in ("poly_mul", "poly_madd") or t.domain == "ntt"), "pointwise type mismatch")
        if name == "drop_limbs":
            require(set(t.basis) <= set(first.basis), "drop_limbs is not a subset")
        if name in ("mod_raise", "mod_up", "mod_down"):
            require(first.domain == t.domain == "coeff", "base conversion requires coeff domain")
        if name == "mod_raise":
            require(len(op.inputs) == len(op.outputs) == 1 and len(first.basis) == 1 and
                    t.basis == self.p.working_prime_universe and first.basis == t.basis[:1] and len(t.basis) > 1,
                    "bootstrap lift requires B_0 -> B_boot")
        if name in ("ntt", "intt"):
            require((first.domain, t.domain) == (("coeff", "ntt") if name == "ntt" else ("ntt", "coeff"))
                    and first.basis == t.basis, "invalid NTT transition")
        layout = self.place(t, prev)
        keep_p = name == "intt" and any(b.basis != row for d, row in zip(self.members, prev.rank_map)
                                        if (b := self.values[first.name].get(d))) and prev.axis == "limb"
        maps = [self.buffers(o, layout) for o in op.outputs]
        for d, row in zip(self.members, layout.rank_map):
            if keep_p and layout == prev and d in self.values[first.name]:
                inp = self.values[first.name][d]
                maps[0][d] = self.new(d, inp.basis, "coeff", t.components, t.batch)
                args = (inp,)
            elif not row:
                continue
            elif name == "mod_raise" and layout.axis == "limb":
                args = (self.align(first.name, layout, d, first.basis),)
            elif name == "mod_up" and layout.axis == "limb":
                args = (self.align(first.name, layout, d, tuple(op.attrs["source_basis"])),)
            elif name == "mod_down" and layout.axis == "limb":
                wanted = row + self.p.ordered_P
                local = self.values[first.name].get(d)
                args = (local if local and local.basis == wanted else self.align(first.name, layout, d, wanted),)
            else:
                args = tuple(self.align(n, layout, d) for n in op.inputs)
            self.kernel(name, args, tuple(m[d] for m in maps), d, basis=maps[0][d].basis,
                        domain=t.domain, **{k: v for k, v in op.attrs.items() if k not in ("basis", "domain")})
        for out, mapping in zip(op.outputs, maps):
            self.record_with_placement(out, mapping, layout)

    def run(self):
        p = self.p
        ops = [replace(o, op=o.op.removeprefix("rns.")) for o in p.ops]
        producers = {t.name: op for op in ops for t in op.outputs}
        digit_chains, absorbed = {}, set()
        uses = Counter(n for op in ops for n in op.inputs) + Counter(p.outputs)
        for op in ops:
            if op.op != "key_switch_inner" or "digit_blocks" in op.attrs:
                continue
            ids = tuple(op.attrs["active_digit_ids"])
            require(len(op.inputs) == len(ids)+1, "incorrect key_switch_inner arity")
            chain, blocks, srcs = [], {}, []
            for digit, name in zip(ids, op.inputs):
                ntt = producers.get(name)
                mod_up = producers.get(ntt.inputs[0]) if ntt and ntt.op == "ntt" else None
                require(mod_up and mod_up.op == "mod_up" and mod_up.attrs["digit_idx"] == digit and
                        uses[name] == uses[ntt.inputs[0]] == 1, "noncanonical KeySwitch digit chain")
                chain.extend((name, ntt.inputs[0]))
                blocks[digit] = tuple(mod_up.attrs["source_basis"])
                srcs.extend(mod_up.inputs)
            require(len(set(srcs)) == 1, "KeySwitch digits must share a coeff source")
            digit_chains[op.outputs[0].name] = srcs[0], blocks
            absorbed.update(chain)
        for t in p.inputs:
            self.tensor(t)
            require(t.name not in self.types, "duplicate input")
            self.types[t.name] = t
            if t.raw_bytes:
                b = self.new(self.host, size=t.raw_bytes, kind="external")
                self.values[t.name] = {self.host: b}
            else:
                self.layouts[t.name] = self.place(t)
                self.values[t.name] = self.buffers(t, self.layouts[t.name], kind="external")
            self.inputs.extend(self.values[t.name].values())
        for op in ops:
            require(all(n in self.types for n in op.inputs), f"rns.{op.op}: use before definition")
            for t in op.outputs:
                self.tensor(t)
                require(t.name not in self.types, f"duplicate value {t.name}")
                self.types[t.name] = t
            if any(n in self.unknown for n in op.inputs):
                self.unknown.update(t.name for t in op.outputs)
            if op.outputs and all(t.name in absorbed for t in op.outputs):
                continue
            if op.op == "evk_ref":
                self.evk_refs[op.outputs[0].name] = op.attrs["evk"]
            elif op.op == "raw_ref":
                self.raw_refs[op.outputs[0].name] = op.attrs
            elif op.op == "pt_ref":
                t, = op.outputs
                layout = self.place(t)
                require(layout.axis == "limb" and t.batch == t.components == 1, "unsupported external PT layout")
                self.layouts[t.name], self.values[t.name] = layout, self.buffers(t, layout)
                for d, b in self.values[t.name].items():
                    row = self.N * self.elem
                    self.emit("param.ref", (), (b,), d, scope="pt", key=op.attrs["key"],
                              spans=tuple((t.basis.index(q)*row, row, i*row) for i, q in enumerate(b.basis)),
                              descriptor=dict(context_id=p.context_id, ordered_prime_ids=t.basis,
                                              residue_format=self.format, scale_bits=t.scale_bits,
                                              byte_length=len(t.basis)*row))
            elif op.op == "encode_ckks":
                self.encode(op)
            elif op.op in ("rescale_basis", "rescale_last"):
                self.rescale(op)
            elif op.op == "key_switch_inner":
                if "digit_blocks" in op.attrs:
                    self.key_switch(op, op.inputs[0], op.attrs["digit_blocks"], self.evk_refs[op.inputs[-1]])
                else:
                    source, blocks = digit_chains[op.outputs[0].name]
                    self.key_switch(replace(op, attrs=op.attrs | {"explicit_ntt": True}), source,
                                    blocks, self.evk_refs[op.inputs[-1]])
            elif op.op == "opaque_call":
                self.opaque(op)
            elif op.op == "host.ext_call":
                args = []
                for n in op.inputs:
                    t = self.types[n]
                    # Host orchestration handles ordinary raw views, not RNS ciphertexts.
                    require(t.raw_bytes > 0, "host ext_call requires ordinary host views")
                    args.extend(self.values[n].values())
                out = [self.new(self.host, size=t.raw_bytes, kind="host") for t in op.outputs]
                require(all(b.size for b in out), "host ext_call requires explicit return sizes")
                self.emit("ext_call", args, out, self.host, **op.attrs)
                for t, b in zip(op.outputs, out):
                    self.values[t.name] = {self.host: b}
            else:
                self.generic(op)
        require(self.used_placements == self.placements.keys(),
                f"unused placement overrides: {sorted(self.placements.keys() - self.used_placements)}")
        require(all(n in self.values for n in p.outputs), "invalid program result")
        for name in p.outputs:
            layout = self.layouts.get(name)
            if layout and layout.axis == "limb" and any(b.basis != row for d, row in zip(self.members, layout.rank_map)
                                                         if (b := self.values[name].get(d))):
                self.values[name] = {d: self.align(name, layout, d) for d, row in zip(self.members, layout.rank_map)
                                     if row}
        self.meta.update(output_layouts={n: self.layouts[n].rank_map for n in p.outputs if n in self.layouts},
                         unknown_outputs=[n for n in p.outputs if n in self.unknown],
                         output_ports={n: self.types[n].signature() for n in p.outputs},
                         input_ports={t.name: t.signature() for t in p.inputs})
        return FlowProgram(self.ops, tuple(self.inputs), tuple(b.name for n in p.outputs
                           for b in self.values[n].values()), self.meta, self.binaries)


def lower_to_flow(program, query, *, domain=None, key_switch_mode="A", batch_parallel=False,
                  supports_u32=True, providers=None, approvals=(), allow_research=False):
    """Passes 2.1–2.2. ``providers`` map semantic callee IDs to vetted ABI sidecars.

    The RNS adapter may supply a grouped KS with ``digit_blocks`` and a coeff
    output, or the explicit mod_up -> ntt -> key_switch_inner -> intt/mod_down
    sequence. The latter retains replicated P internally through INTT.
    """
    return _Lower(program, query, domain, key_switch_mode, batch_parallel, supports_u32,
                  providers or {}, approvals, allow_research).run()
