"""Public sparse aggregation and two-hop encrypted ego networks."""

from collections import defaultdict
from functools import reduce
from operator import add

import numpy as np

from .slots import sum_slots, sum_slots_target


def _edges(adj, n):
    if hasattr(adj, "tocoo"):
        coo = adj.tocoo()
        if coo.shape != (n, n):
            raise ValueError("incorrect sparse adjacency shape")
        rows, cols, data = coo.row, coo.col, coo.data
    elif isinstance(adj, tuple) and len(adj) == 3:
        rows, cols, data = map(np.asarray, adj)
    else:
        a = np.asarray(adj)
        if a.shape != (n, n):
            raise ValueError("expected square adjacency or (row, col, weight) arrays")
        rows, cols = np.nonzero(a)
        data = a[rows, cols]
    if (rows.ndim != 1 or rows.shape != cols.shape or rows.shape != data.shape
            or (len(rows) and (rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu"))
            or np.any(rows < 0) or np.any(rows >= n) or np.any(cols < 0) or np.any(cols >= n)
            or data.dtype.kind not in "biuf" or not np.isfinite(data).all()):
        raise ValueError("invalid sparse edges")
    return rows.astype(np.int64), cols.astype(np.int64), data.astype(np.float64)


def _diagonal_split(shifts, slots):
    """Share the exact sparse BSGS rotation count with static planning."""
    def rotation_count(step):
        return len({d % step for d in shifts} - {0}) + len({d // step for d in shifts} - {0})

    step = min((1 << i for i in range(slots.bit_length())), key=rotation_count)
    return step, rotation_count(step)


def public_graph_aggregate(backend, x, adj_sparse, *, n_nodes, features):
    """Compute A @ X in node-major order with unused trailing slots zero.

    Accept a sparse matrix with tocoo(), a COO triple, or a dense matrix.
    A[dst, src] weights the incoming edge. Duplicate COO edges accumulate.
    """
    if (type(n_nodes) is not int or type(features) is not int or min(n_nodes, features) < 1
            or n_nodes * features > backend.slots):
        raise ValueError("node features must fit one ciphertext")
    rows, cols, data = _edges(adj_sparse, n_nodes)
    if not len(rows):
        return x * 0.0
    # The diagonal is constant over all features of a destination node.
    offsets = ((cols - rows) * features) % backend.slots
    shifts = np.unique(offsets).tolist()

    step, _ = _diagonal_split(shifts, backend.slots)
    babies = {d: x.rotate(d) for d in sorted({s % step for s in shifts})}
    groups = defaultdict(list)
    for d in shifts:
        groups[d - d % step].append(d)

    def diagonal(d, giant):
        keep = offsets == d
        weights = np.bincount(rows[keep], weights=data[keep], minlength=n_nodes)
        mask = np.zeros(backend.slots)
        mask[:n_nodes * features] = np.repeat(weights, features)
        return babies[d % step] * backend.const(np.roll(mask, giant))

    return reduce(add, (reduce(add, (diagonal(d, g) for d in ds)).rotate(g)
                        for g, ds in groups.items()))


def _check_axes(*axes):
    if any(type(v) is not int or v < 1 or v & (v - 1) for v in axes):
        raise ValueError("private graph dimensions must be positive powers of two")


def private_egonet_2layer_single(backend, adj_ct, feat_ct, *, n_nodes=64, features=64):
    """Return only row zero of A @ A @ X for symmetric A, zero elsewhere.

    Repeat A.T along a trailing tile axis of size slots / n_nodes**2.
    Repeat each node's feature row to fill n_nodes * tile slots. The client
    places the private center at row zero before packing both inputs.
    """
    _check_axes(n_nodes, features)
    tile = backend.slots // (n_nodes * n_nodes)
    if not tile or features % tile or (n_nodes * tile) % features:
        raise ValueError("feature rows do not fit the encrypted adjacency tiles")
    slots = np.arange(backend.slots)
    select = backend.const(slots % features < tile)
    keep = backend.const(slots < tile)
    blocks = features // tile

    def block(offset):
        selected = feat_ct.rotate(offset) * select
        u = sum_slots_target(backend, selected, blocks, tile, blocks - 1)
        y = sum_slots(backend, adj_ct * u, n_nodes, n_nodes * tile)
        # Symmetry lets the second hop use the same encrypted adjacency.
        z = sum_slots(backend, y * adj_ct, n_nodes, tile)
        return (z * keep).rotate(-offset)

    return reduce(add, map(block, range(0, features, tile)))


def private_egonet_2layer_batched8(backend, diag_ct, feat_ct, *, n_nodes=64, features=64, batch_graphs=8):
    """Return the first [feature, graph] row and zeros for all other nodes.

    Pack X as [node, feature, graph]. For diagonal d = g + baby, g a
    multiple of the BSGS step, pack A[:, i, (i+d)%N] at [(i+g)%N, d, :].
    All graphs use the same public dimensions. Adjacencies may differ.
    """
    _check_axes(n_nodes, features, batch_graphs)
    stride = features * batch_graphs
    if n_nodes != features or n_nodes * stride != backend.slots:
        raise ValueError("the diagonal and feature tensors must both fill one ciphertext")
    lane = np.arange(backend.slots) // batch_graphs % n_nodes
    diagonals = []
    for d in range(n_nodes):
        one = diag_ct * backend.const(lane == d)
        diagonals.append(sum_slots_target(backend, one, n_nodes, batch_graphs, n_nodes - 1 - d))

    step = 1 << ((n_nodes.bit_length() - 1) // 2)
    x = feat_ct
    for _ in range(2):
        babies = [x.rotate(i * stride) for i in range(step)]
        x = reduce(add, (reduce(add, (ct * diagonals[g + i] for i, ct in enumerate(babies)))
                         .rotate(g * stride) for g in range(0, n_nodes, step)))
    return x * backend.const(np.arange(backend.slots) < stride)
