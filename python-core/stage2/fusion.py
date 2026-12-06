"""Pass 2.3: fuse same-device chains in each contiguous pointwise region."""
from collections import Counter
from dataclasses import replace

from .ir import FlowOp, launch, require
from .sharding import POINTWISE


def fuse_pointwise(flow):
    ops, exes = [], dict(flow.executables)
    region = {}
    uses = Counter(n for op in flow.ops for n in op.inputs) + Counter(flow.outputs)
    devices = {b.name: b.device for b in flow.inputs}
    devices.update((b.name, b.device) for op in flow.ops for b in op.outputs)

    def key(op):
        if (op.op == "flow.dispatch" and op.attrs.get("kernel") in POINTWISE
                and len(op.outputs) == 1 and op.attrs.get("acc_width") is None):
            b, = op.outputs
            require(all(devices[n] == b.device for n in op.inputs), "nonlocal pointwise operand")
            return b.device, b.basis, b.domain, b.batch, b.components
        return None

    def emit(group):
        body = {b.name for op in group for b in op.outputs}
        args = Counter(n for op in group for n in op.inputs)
        ins = tuple(n for n in args if n not in body)
        outs = tuple(b for op in group for b in op.outputs if uses[b.name] > args[b.name])
        if not outs:
            return
        symbol = f"pointwise_{len(exes)}"
        while symbol in exes:
            symbol += "_"
        local = {n: i for i, n in enumerate(ins)}
        steps = []
        for op in group:
            operands = tuple(local[n] for n in op.inputs)
            idx = local[op.outputs[0].name] = len(local)
            steps.append(dict(op=op.attrs["kernel"], inputs=operands, result=idx))
        device, basis, domain, _, _ = key(group[0])
        binding_format = flow.metadata["residue_format"]
        exes[symbol] = dict(entry="entry", device=device, basis=basis, domain=domain,
                            binding_format=binding_format, steps=steps, input_count=len(ins),
                            results=tuple(local[b.name] for b in outs))
        ops.append(FlowOp("flow.dispatch", ins, outs, device,
                          dict(kernel=symbol, symbol=symbol, entry="entry", binding_format=binding_format,
                               basis=basis, domain=domain, fused_count=len(group),
                               **launch(max(b.size for b in outs)//flow.metadata["elem_bytes"]))))

    for op in flow.ops:
        placement = key(op)
        if placement is None:
            for group in region.values():
                emit(group)
            region.clear()
            ops.append(op)
        else:
            device = placement[0]
            group = region.setdefault(device, [])
            if group and key(group[0]) != placement:
                emit(group)
                group.clear()
            group.append(op)
    for group in region.values():
        emit(group)
    return replace(flow, ops=ops, executables=exes)
