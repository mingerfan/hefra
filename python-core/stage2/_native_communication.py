"""Ranked communication records, physical accesses and directed CUDA peer requirements."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from ._native_math import modulus_limit, require

BROADCAST, GATHER, REDUCE, GATHER_LIMBS, TRANSFER, SCATTER = range(1, 7)


@dataclass(frozen=True, slots=True)
class Transfer:
    src: int
    dst: int
    send: tuple  # (root allocation, 0, absolute byte offset, byte length)
    recv: tuple

    def check(self, ranks, width):
        require(0 <= self.src < ranks and 0 <= self.dst < ranks and self.src != self.dst and
                self.send[3] == self.recv[3], 'invalid transfer endpoints or length')
        for resource, fmt, offset, size in (self.send, self.recv):
            require(resource in (0, 1) and not fmt and offset >= 0 and size > 0 and offset + size < 2**63
                    and not (offset % width or size % width), 'invalid transfer span')

    def accesses(self):
        yield self.src, self.send, False
        yield self.dst, self.recv, True


def append_transfer(commands, records, src, dst, send, recv):
    """Canonicalize kernel formats away: HCG moves bytes, never converts."""
    require(len(records) < 16384, 'too many HCG1 records')
    commands.append(('transfer', len(records)))
    records.append(Transfer(src, dst, (send[0], 0, *send[2:]), (recv[0], 0, *recv[2:])))


@dataclass(frozen=True, slots=True)
class Collective:
    index: int
    name: str
    root: int
    sends: tuple
    recvs: tuple

    def accesses(self, rank):
        if self.sends[rank][3]:
            yield self.sends[rank], False
        if self.recvs[rank][3]:
            yield self.recvs[rank], True


def collective(index, record, ranks, width):
    """Expand the actual send/receive spans, not logical tensor capacities."""
    require(not isinstance(record, Transfer), 'expected collective HCG record')
    op, root, limbs, n, mods, bindings, *extra = record
    names = {BROADCAST: 'broadcast', GATHER: 'all_gather', REDUCE: 'all_reduce_mod',
             GATHER_LIMBS: 'gather_limbs', SCATTER: 'reduce_scatter_mod'}
    require(op in names and len(bindings) == ranks and limbs > 0 and n > 0, 'invalid physical collective')
    if op == SCATTER:
        # Two components. The Q prefix is cyclic; only consumers of Q need P.
        q, mask = extra
        require(not root and 0 < q < limbs <= 128 and n <= 65536 and len(mods) == limbs and 0 < mask < 1 << ranks,
                'invalid reduce_scatter_mod shape or contributors')
        limit = modulus_limit(width)
        require(all(2 < m < limit and m % 2 for m in mods), 'invalid reduce_scatter_mod modulus')
    else:
        require(not extra and 0 <= root < ranks, 'invalid collective root')
    size = limbs * n * width
    sends, recvs = [], []
    for rank, (src, dst, soff, doff) in enumerate(bindings):
        send = size if op != BROADCAST or rank == root else 0
        recv = size * ranks if op == GATHER else size
        if op == GATHER_LIMBS:
            send = len(range(rank, limbs, ranks)) * n * width
            recv = size if rank == root else 0
        elif op == SCATTER:
            send = 2 * size if mask >> rank & 1 else 0
            rows = len(range(rank, q, ranks))
            recv = 2 * (rows + limbs - q) * n * width if rows else 0
            require(0 <= soff < 2**63 - send and 0 <= doff < 2**63 - recv and not (soff % width or doff % width)
                    and (not send or not recv or src != dst or soff + send <= doff or doff + recv <= soff),
                    'invalid or overlapping reduce_scatter_mod spans')
        require(src in (0, 1) and dst in (0, 1) and (send or src == soff == 0) and
                (recv or dst == doff == 0), 'invalid collective binding')
        sends.append((src, 0, soff, send))
        recvs.append((dst, 0, doff, recv))
    return Collective(index, names[op], root, tuple(sends), tuple(recvs))


def required_links(records, ranks, width):
    """(accessing device, peer): the destination stream reads the source."""
    links = set()
    for i, record in enumerate(records):
        if isinstance(record, Transfer):
            record.check(ranks, width)
            links.add((record.dst, record.src))
        else:
            group = collective(i, record, ranks, width)
            links.update((dst, src) for dst, recv in enumerate(group.recvs) if recv[3]
                         for src, send in enumerate(group.sends) if send[3] and src != dst)
    return links


def check_links(target, records):
    if not records:
        return
    require(target.transport in ('p2p', 'host_staged'), 'unsupported communication route')
    if target.transport == 'host_staged':
        require(all(isinstance(r, Transfer) or r[0] != SCATTER for r in records), 'reduce_scatter_mod requires p2p')
        return
    peers = getattr(target, 'peer_access', None)
    if peers is not None:
        for dst, src in sorted(required_links(records, len(target.devices), target.width) - peers):
            raise ValueError(f'p2p requires directed peer_access {target.devices[dst]}->{target.devices[src]}; '
                             'no implicit downgrade')


class TransferHazards:
    """Index only intervals touched by transfers, not all HDS site pairs.

    Cut at every transfer endpoint. Each transfer covers whole cells, so a
    compute access to even one byte in a cell conflicts with precisely the
    transfers covering that cell. Track the last read and write on each
    ordered lane separately: a later reader must not hide an earlier writer,
    and a remote reader on a different destination is an independent fence.
    Non-transfer pairs are handled by compute FIFO / the collective fork.
    """
    def __init__(self, records):
        cuts = defaultdict(set)
        for t in records:
            if isinstance(t, Transfer):
                for r, (root, _, off, size), _ in t.accesses():
                    cuts[r, root].update((off, off + size))
        self.cuts = {k: sorted(v) for k, v in cuts.items()}
        self.cells = defaultdict(dict)

    def record(self, accesses, lane, version, *, transfer=False):
        """Return prerequisite versions by lane; replace only touched cells."""
        deps = {}
        for r, (root, _, off, size), write in accesses:
            points = self.cuts.get((r, root))
            if not points or not size:
                continue
            start = max(0, bisect_right(points, off) - 1)
            end = min(len(points)-1, bisect_left(points, off+size))
            for i in range(start, end):
                cell = self.cells[r, root, i]
                for (other, rw, remote), value in cell.items():
                    if other != lane and (transfer or remote) and (write or rw):
                        deps[other] = max(deps.get(other, 0), value)
                cell[lane, bool(write), transfer] = version
        return deps
