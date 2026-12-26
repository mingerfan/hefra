"""Emit PT-DSL by walking supported graph nodes with the requested refresh mode."""

import json
import re

from ..intake import Graph


def _input_conv_peak(graph, tensor, calibration):
    """Interval envelope of a direct input convolution, including any folded BN."""
    import numpy as np
    from ..kernels.conv import fold_bn
    producer = graph.producer(tensor)
    bn = producer if producer and producer.op == "batchnorm" else None
    conv = graph.producer(bn.inputs[0]) if bn else producer
    if not conv or conv.op != "conv2d" or conv.inputs[0] not in graph.inputs:
        return 0.
    limits = calibration.get(conv.inputs[0])
    if limits is None:
        return 0.
    # Include zero padding in the range even for strictly positive inputs.
    lo, hi = min(0., float(limits["min"])), max(0., float(limits["max"]))
    weights = graph.weights
    w = np.asarray(weights[conv.attrs["weight"]], dtype=np.float64)
    bias = weights.get(conv.attrs.get("bias"))
    if bn:
        scale, bias = fold_bn(*(weights[bn.attrs[k]] for k in ("weight", "bias", "mean", "var")),
                              bn.attrs["eps"], bias)
        w = w * scale[:, None, None, None]
    center = w.sum((1, 2, 3)) * ((hi + lo) / 2) + (0. if bias is None else bias)
    radius = np.abs(w).sum((1, 2, 3)) * ((hi - lo) / 2)
    return float((np.abs(center) + radius).max())


def plan(graph: Graph, calibration: dict, *, deg: int = 63, margin: float | None = None,
         slots: int = 16384, placement: str = "depth-dp", refresh: str = "compiler",
         act_method: str = "cheb") -> str:
    if (getattr(graph, 'intake_stats', {}).get('transformer_normalized')
            or any(node.op == "patchify" for node in graph.nodes)):
        from .transformer_rule import plan as token_plan
        if refresh!='compiler':raise ValueError('token rule uses compiler refresh')
        return token_plan(graph,calibration,slots=slots,placement=placement)
    if margin is None:
        margin = 1.7 if act_method == "composite" else 1.4
    if margin < 1.1:
        raise ValueError("rule planner requires margin >= 1.1")
    if refresh not in ("compiler", "agent"):
        raise ValueError("refresh must be compiler or agent")
    params = ", ".join(f'{p}: Cipher[{", ".join(map(str, graph.tensors[p].shape))}]'
                       for p in graph.inputs)
    header = (f'@fhe.program(slots={slots}, refresh="agent", placement="depth-dp", l_max=5, boot_out_level=5)'
              if refresh == "agent" else f'@fhe.program(slots={slots}, refresh="compiler", placement={json.dumps(placement)})')
    lines = [header, f'def {graph.name}({params}):']
    names, used = {}, set(graph.inputs)

    def name(tensor):
        if tensor not in names:
            base = re.sub(r"_+", "_", "v_"+re.sub(r"[^A-Za-z0-9]", "_", tensor)).rstrip("_")
            candidate, suffix = base, 2
            while candidate in used:
                candidate = f"{base}_{suffix}"
                suffix += 1
            names[tensor] = candidate
            used.add(candidate)
        return names[tensor]

    def wref(key):
        return "W["+json.dumps(key)+"]"

    for param in graph.inputs:
        layout = '"flat"' if len(graph.tensors[param].shape) == 2 else '"mux", gap=1'
        lines.append(f'    {name(param)} = pack({param}, layout={layout})')
    skipped = set()
    for node in graph.nodes:
        if node.id in skipped:
            continue
        a = node.attrs
        output = node.outputs[0]
        prev = name(node.inputs[0])
        if node.op == "conv2d":
            args = [prev, "w="+wref(a["weight"])]
            if a.get("bias") is not None:
                args.append("b="+wref(a["bias"]))
            consumers = graph.consumers(output)
            if len(consumers) == 1 and consumers[0].op == "batchnorm":
                bn = consumers[0]
                weight_name = bn.attrs["weight"]
                prefix = weight_name.removesuffix(".weight")
                if (not weight_name.endswith(".weight") or bn.attrs["bias"] != prefix+".bias"
                        or bn.attrs["mean"] != prefix+".running_mean" or bn.attrs["var"] != prefix+".running_var"):
                    raise ValueError(f"{bn.id}: inconsistent batchnorm weight names")
                args.extend(("bn="+json.dumps(prefix), "bn_eps="+repr(float(bn.attrs["eps"]))))
                output = bn.outputs[0]
                skipped.add(bn.id)
            if a['groups'] != 1:
                args.append('groups='+repr(a['groups']))
            args.extend(("stride="+repr(tuple(a["stride"])), "pad="+repr(tuple(a["padding"])), 'algo="mpcb"'))
            expression = "conv2d("+", ".join(args)+")"
        elif node.op == "act":
            from ..kernels.poly import SMOOTH_GATES, smooth_degrees
            limits = calibration[node.inputs[0]]
            peak = max(abs(float(limits["min"])), abs(float(limits["max"])))
            if act_method == "composite" and a["fn"] in SMOOTH_GATES and margin * peak >= 8:
                bound = margin * peak
                degrees = smooth_degrees(a["fn"], bound)
                expression = (f'act({prev}, fn={json.dumps(a["fn"])}, method="composite", '
                              f'degrees={degrees!r}, domain={(-bound, bound)!r})')
            elif act_method == "composite" and a["fn"] == "relu":
                bound = max(margin * peak, 1.2 * _input_conv_peak(graph, node.inputs[0], calibration)) or 1.
                expression = (f'act({prev}, fn="relu", method="composite", '
                              f'degrees=(15, 15), eps=0.015, domain={(-bound, bound)!r})')
            elif act_method == "minimax_comp" and a["fn"] == "relu":
                bound = margin * peak
                expression = (f'act({prev}, fn="relu", method="minimax_comp", '
                              f'degrees=(15, 15, 27), domain={(-bound, bound)!r})')
            else:
                domain = (min(0., float(limits["min"]))*margin,
                          max(0., float(limits["max"]))*margin)
                if domain == (0., 0.):
                    domain = (-1., 1.)
                expression = f'act({prev}, fn={json.dumps(a["fn"])}, method="cheb", deg={deg}, domain={domain!r})'
        elif node.op in ("layernorm", "rmsnorm"):
            shape = graph.tensors[node.inputs[0]].shape
            if (len(shape) != 2 or shape[0] != 1 or 2*(1 << (shape[1]-1).bit_length()) > slots
                    or tuple(a.get("normalized_shape", shape[1:])) != shape[1:]):
                raise ValueError(f"{node.id}: normalization requires one flat feature vector fitting slots/2")
            limits = calibration[output+"::rsqrt"]
            eps = float(a["eps"])
            domain = (max(eps, float(limits["min"])*0.85), float(limits["max"])*1.25)
            args = [prev, f"eps={eps!r}", 'rsqrt_method="cheb"', f"rsqrt_deg={deg}",
                    f"rsqrt_domain={domain!r}"]
            for role, key in (("w", "weight"), ("b", "bias")):
                if a.get(key) is not None:
                    args.append(role+"="+wref(a[key]))
            expression = node.op+"("+", ".join(args)+")"
        elif node.op in ('avgpool', 'maxpool'):
            args = [prev, 'k='+repr(tuple(a['kernel'])), 'stride='+repr(tuple(a['stride'])), 'pad='+repr(tuple(a['padding']))]
            if node.op == 'maxpool':
                limits = calibration[node.outputs[0]+'::differences']
                domain = (float(limits['min'])*1.5, float(limits['max'])*1.5)
                if act_method == 'minimax_comp':
                    bound = max(abs(domain[0]), abs(domain[1]))
                    args += ['method="minimax_comp"', 'degrees=(15, 15, 27)', 'domain='+repr((-bound, bound))]
                else:
                    args += ['method="cheb"', 'deg=127', 'domain='+repr(domain)]
            expression = node.op+'('+', '.join(args)+')'
        elif node.op == 'adaptive_avgpool':
            if tuple(a['output_size']) != (1, 1):
                raise ValueError(f'{node.id}: adaptive avgpool requires output (1,1)')
            expression = f'mean({prev}, axis=(2, 3))'
        elif node.op == 'concat':
            expression = 'concat('+', '.join(name(v) for v in node.inputs)+', axis='+repr(a['axis'])+')'
        elif node.op in ('flatten', 'reshape'):
            out_shape = graph.tensors[output].shape
            if len(out_shape) != 2 or out_shape[0] != 1:
                raise ValueError(f'{node.id}: flatten requires a (1,F) output')
            expression = f'flatten({prev}, start_dim=1)'
        elif node.op == 'batchnorm':
            prefix = a['weight'].removesuffix('.weight')
            if any(a[key] != prefix+'.'+suffix for key, suffix in
                   (('weight','weight'), ('bias','bias'), ('mean','running_mean'), ('var','running_var'))):
                raise ValueError(f'{node.id}: inconsistent batchnorm weight names')
            expression = f'batchnorm({prev}, bn={json.dumps(prefix)}, eps={float(a["eps"])!r})'
        elif node.op in ("add", "sub", "mul"):
            if len(node.inputs) == 2:
                rhs = name(node.inputs[1])
            elif "const" in a:
                rhs = wref(a["const"])
            else:
                rhs = f'scalar={float(a["scalar"])!r}'
            reverse = ", reverse=True" if a.get("reverse") else ""
            expression = f"{node.op}({prev}, {rhs}{reverse})"
        elif node.op == "slice":
            expression = (f'slice({prev}, axis={a["axis"]}, start={a["start"]}, '
                          f'end={a["end"]!r}, step={a["step"]})')
        elif node.op == "pad":
            expression = f'pad({prev}, pads={tuple(a["pads"])!r})'
        elif (node.op == "mean" and a['keepdim'] and set(a['axes']) == {2, 3}
              and output not in graph.outputs and len(graph.consumers(output)) == 1
              and graph.consumers(output)[0].op in ('flatten', 'reshape')):
            # ATen represents AdaptiveAvgPool(1) as a keepdim spatial mean.
            # The existing global-mean kernel already returns the flat vector.
            expression = f'mean({prev}, axis=(2, 3))'
        elif node.op == "mean":
            expression = f'mean({prev}, axis={tuple(a["axes"])!r})'
        elif node.op == "linear":
            flat = prev
            if graph.producer(node.inputs[0]) is not None and graph.producer(node.inputs[0]).op == "mean":
                flat = name(node.inputs[0]+"_flat")
                lines.append(f'    {flat} = relayout({prev}, layout="flat")')
            args = [flat, "w="+wref(a["weight"])]
            if a.get("bias") is not None:
                args.append("b="+wref(a["bias"]))
            expression = "linear("+", ".join(args)+', algo="bsgs")'
        else:
            raise ValueError(f"{node.id}: unsupported graph node {node.op}")
        lines.append(f"    {name(output)} = {expression}")
    lines.append("    return "+", ".join(name(output) for output in graph.outputs))
    return "\n".join(lines)+"\n"
