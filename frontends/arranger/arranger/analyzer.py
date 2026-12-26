"""NumPy float64 reference; exact GELU uses math.erf through np.vectorize."""

from collections import Counter
import math

import numpy as np

from .intake.graph import Graph


def _conv2d(x, weight, bias, stride, padding, dilation, groups):
    n, cin, _, _ = x.shape
    cout, _, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, ((kh-1)*dh+1, (kw-1)*dw+1), axis=(2, 3))
    windows = windows[:, :, ::sh, ::sw, ::dh, ::dw]
    ho, wo = windows.shape[2:4]
    cg, og = cin // groups, cout // groups
    parts = []
    for group in range(groups):
        columns = windows[:, group*cg:(group+1)*cg].transpose(0, 2, 3, 1, 4, 5).reshape(n*ho*wo, cg*kh*kw)
        kernel = weight[group*og:(group+1)*og].reshape(og, cg*kh*kw)
        result = (columns @ kernel.T).reshape(n, ho, wo, og).transpose(0, 3, 1, 2)
        parts.append(result)
    result = parts[0] if groups == 1 else np.concatenate(parts, axis=1)
    return result if bias is None else result + bias.reshape(1, -1, 1, 1)


def _conv1d(x, weight, bias, stride, padding, dilation, groups):
    n, cin, _ = x.shape
    cout, _, kw = weight.shape
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kw - 1) * dilation + 1, axis=2)
    windows = windows[:, :, ::stride, ::dilation]
    lo = windows.shape[2]
    cg, og = cin // groups, cout // groups
    parts = []
    for group in range(groups):
        columns = windows[:, group * cg:(group + 1) * cg].transpose(0, 2, 1, 3).reshape(n * lo, cg * kw)
        kernel = weight[group * og:(group + 1) * og].reshape(og, cg * kw)
        result = (columns @ kernel.T).reshape(n, lo, og).transpose(0, 2, 1)
        parts.append(result)
    result = parts[0] if groups == 1 else np.concatenate(parts, axis=1)
    return result if bias is None else result + bias.reshape(1, -1, 1)


def _act(x, fn, *, beta=1.0, threshold=20.0):
    if fn == "relu":
        return np.maximum(x, 0)
    if fn == "quick_gelu":
        return x/(1 + np.exp(-1.702*x))
    if fn == "gelu":
        return 0.5*x*(1+np.vectorize(math.erf, otypes=[np.float64])(x/math.sqrt(2)))
    if fn == "gelu_tanh":
        return 0.5*x*(1+np.tanh(math.sqrt(2/math.pi)*(x+0.044715*x**3)))
    if fn == "sigmoid":
        return 1/(1+np.exp(-x))
    if fn == "silu":
        return x/(1+np.exp(-x))
    if fn == "softplus":
        bx = beta * x
        return np.where(bx > threshold, x, np.logaddexp(0.0, bx) / beta)
    if fn == "hardswish":
        return x*np.clip(x+3, 0, 6)/6
    if fn == "hardsigmoid":
        return np.clip(x/6.0+0.5, 0.0, 1.0)
    if fn == "tanh":
        return np.tanh(x)
    if fn == "exp":
        return np.exp(x)
    raise ValueError(f"Unknown activation {fn}")


def _evaluate(node, values, batch):
    attrs = node.attrs
    args = [values[name] for name in node.inputs]
    x = args[0]
    op = node.op
    weight = lambda key: values[attrs[key]] if attrs.get(key) is not None else None
    if op == "conv2d":
        return _conv2d(x, weight("weight"), weight("bias"), attrs["stride"], attrs["padding"], attrs["dilation"], attrs["groups"])
    if op == "conv1d":
        return _conv1d(x, weight("weight"), weight("bias"), attrs["stride"], attrs["padding"], attrs["dilation"], attrs["groups"])
    if op == "linear":
        result = x @ weight("weight").T
        return result if weight("bias") is None else result + weight("bias")
    if op == "matmul":
        return np.matmul(x, args[1])
    if op in ("add", "sub", "mul"):
        y = args[1] if len(args) == 2 else (values[attrs["const"]] if "const" in attrs else attrs["scalar"])
        if op == "add":
            return x+y
        if op == "mul":
            return x*y
        return y-x if attrs.get("reverse", False) else x-y
    if op == "batchnorm":
        shape = (1, -1) + (1,)*(x.ndim-2)
        return ((x-weight("mean").reshape(shape))/np.sqrt(weight("var").reshape(shape)+attrs["eps"])
                * weight("weight").reshape(shape)+weight("bias").reshape(shape))
    if op == "rmsnorm":
        g = attrs.get("group_size")
        if g is not None and g != x.shape[-1]:
            grouped = x.reshape(*x.shape[:-1], x.shape[-1] // g, g)
            out = grouped / np.sqrt(np.mean(grouped * grouped, axis=-1, keepdims=True) + attrs["eps"])
            if weight("weight") is not None:
                out = out * weight("weight")
            return out.reshape(x.shape)
        result = x/np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+attrs["eps"])
        return result if weight("weight") is None else result*weight("weight")
    if op == "layernorm":
        axes = tuple(range(x.ndim-len(attrs["normalized_shape"]), x.ndim))
        result = (x-np.mean(x, axis=axes, keepdims=True))/np.sqrt(np.var(x, axis=axes, keepdims=True)+attrs["eps"])
        if weight("weight") is not None:
            result = result*weight("weight")
        if weight("bias") is not None:
            result = result+weight("bias")
        return result
    if op == "act":
        return _act(x, attrs["fn"], beta=attrs.get("beta", 1.0), threshold=attrs.get("threshold", 20.0))
    if op == "softmax":
        ax = attrs["axis"]
        max_v = np.max(x, axis=ax, keepdims=True)
        if attrs.get("safe"):
            all_neg_inf = np.isneginf(x).all(axis=ax, keepdims=True)
            safe_max = np.where(all_neg_inf, 0.0, max_v)
            ex = np.exp(x - safe_max)
            denom = np.sum(ex, axis=ax, keepdims=True)
            return np.where(all_neg_inf, 0.0, ex / np.where(all_neg_inf, 1.0, denom))
        result = np.exp(x - max_v)
        return result/np.sum(result, axis=ax, keepdims=True)
    if op == 'maxpool':
        import torch
        from torch.nn import functional as F
        return F.max_pool2d(torch.from_numpy(x), attrs['kernel'], attrs['stride'],
                            attrs['padding'], attrs.get('dilation', (1, 1)), attrs.get('ceil_mode', False)).numpy()
    if op == "avgpool":
        ph, pw = attrs["padding"]
        padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, attrs["kernel"], axis=(2, 3))
        sh, sw = attrs["stride"]
        return np.mean(windows[:, :, ::sh, ::sw], axis=(-2, -1))
    if op == "adaptive_avgpool":
        h, w = x.shape[-2:]
        oh, ow = attrs["output_size"]
        result = np.empty(x.shape[:-2]+(oh, ow), dtype=np.float64)
        for i in range(oh):
            for j in range(ow):
                window = x[..., i*h//oh:((i+1)*h+oh-1)//oh, j*w//ow:((j+1)*w+ow-1)//ow]
                result[..., i, j] = np.mean(window, axis=(-2, -1))
        return result
    if op == "flatten":
        start, end = attrs["start_dim"], attrs["end_dim"]
        return x.reshape(x.shape[:start]+(math.prod(x.shape[start:end+1]),)+x.shape[end+1:])
    if op == "reshape":
        if attrs["shape"][0] != 1:
            raise ValueError("reference reshape requires a static leading dimension of 1")
        return x.reshape((batch,)+attrs["shape"][1:])
    if op == "permute":
        return np.transpose(x, attrs["dims"])
    if op == "concat":
        return np.concatenate(args, axis=attrs["axis"])
    if op == "slice":
        indices = [slice(None)]*x.ndim
        indices[attrs["axis"]] = slice(attrs["start"], attrs["end"], attrs["step"])
        return x[tuple(indices)]
    if op == "split":
        return np.split(x, np.cumsum(attrs["sizes"])[:-1], axis=attrs["axis"])
    if op == "pad":
        pads = [(0, 0)]*x.ndim
        for i in range(len(attrs["pads"])//2):
            pads[-i-1] = attrs["pads"][2*i:2*i+2]
        return np.pad(x, pads)
    if op in ("mean", "sum"):
        function = np.mean if op == "mean" else np.sum
        return function(x, axis=attrs["axes"], keepdims=attrs["keepdim"])
    if op == "cumsum":
        return np.cumsum(x, axis=attrs["axis"])
    if op == "clamp":
        return np.clip(x, attrs.get("min"), attrs.get("max"))
    if op == "bitwise_and":
        y = args[1] if len(args) == 2 else (values[attrs["const"]] if "const" in attrs else attrs["scalar"])
        return np.bitwise_and(np.asarray(x, dtype=bool), np.asarray(y, dtype=bool)).astype(x.dtype)
    if op == "bitwise_or":
        y = args[1] if len(args) == 2 else (values[attrs["const"]] if "const" in attrs else attrs["scalar"])
        return np.bitwise_or(np.asarray(x, dtype=bool), np.asarray(y, dtype=bool)).astype(x.dtype)
    if op == "bitwise_not":
        return np.logical_not(np.asarray(x, dtype=bool)).astype(x.dtype)
    if op == "index":
        idx = tuple(
            slice(None) if item is None
            else (values[item].astype(bool) if values[item].dtype == bool else values[item].astype(np.int64))
            for item in attrs["indices"]
        )
        return x[idx]
    if op == "cast":
        dtype_name = attrs["dtype"].removeprefix("torch.")
        np_map = {"float64": np.float64, "float32": np.float32, "bool": bool, "int64": np.int64, "int32": np.int32}
        return x.astype(np_map.get(dtype_name, np.float64))
    if op == "identity":
        return x
    raise ValueError(f"Unknown core op {op}")


def reference_forward(graph: Graph, inputs: dict[str, np.ndarray], *, keep: bool = False) -> dict[str, np.ndarray]:
    if (getattr(graph, 'intake_stats', {}).get('transformer_normalized')
            or any(node.op == "patchify" for node in graph.nodes)):
        from .intake.graph_exec import forward
        result=forward(graph,inputs,keep=keep)
        return {name: value.detach().cpu().numpy() if hasattr(value,'detach') else value
                for name,value in result.items()}
    values = dict(graph.weights)
    for name in graph.inputs:
        array = np.asarray(inputs[name], dtype=np.float64)
        if array.shape[1:] != graph.tensors[name].shape[1:]:
            raise ValueError(f"Input shape differs for {name}")
        values[name] = array
    batch = len(values[graph.inputs[0]])
    uses = Counter(name for node in graph.nodes for name in node.inputs)
    uses.update(graph.outputs)
    for node in graph.nodes:
        result = _evaluate(node, values, batch)
        results = result if node.op == "split" else [result]
        values.update(zip(node.outputs, results))
        if not keep:
            for name in node.inputs:
                uses[name] -= 1
                if uses[name] == 0 and name not in graph.weights:
                    values.pop(name, None)
    return values if keep else {name: values[name] for name in graph.outputs}


def approximation_points(graph):
    """Stable ordered point keys; activation keys retain the frozen spelling."""
    result=[]
    for node in graph.nodes:
        if node.op in ('act','maxpool'):
            result.append((node,node.inputs[0] if node.op=='act' else node.outputs[0]+'::differences'))
        elif node.op in ('layernorm','rmsnorm'):
            result.append((node,node.outputs[0]+'::rsqrt'))
        elif node.op=='softmax':
            result.extend((node,node.outputs[0]+'::'+role) for role in ('exp','inv'))
    return result


def approximation_values(graph, values, *, include_softmax_inverse=True):
    from .kernels.cnn import DifferenceStats, maxpool_tensor
    result = {}
    for node, name in approximation_points(graph):
        if node.op == 'act':
            result[name] = values[node.inputs[0]]
        elif node.op in ('layernorm','rmsnorm'):
            x=values[node.inputs[0]]
            group_size=node.attrs.get('group_size') if node.op=='rmsnorm' else None
            if group_size is not None and group_size != x.shape[-1]:
                x = x.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
            centered=x if node.op=='rmsnorm' else x-x.mean(-1,keepdims=True)
            result[name]=((centered*centered).mean(-1,keepdims=True)+node.attrs['eps']).reshape(1,-1)
        elif node.op=='softmax':
            if name.endswith('::inv') and not include_softmax_inverse:
                continue
            x=values[node.inputs[0]];a=node.attrs
            keep=np.ones(x.shape,dtype=bool)
            if a.get('keep')=='causal':
                keep &= np.arange(x.shape[-1])[None,:] <= np.arange(x.shape[-2])[:,None]
            if a.get('mask') is not None:
                keep &= values[a['mask']].reshape((len(x),)+(1,)*(x.ndim-2)+(x.shape[-1],)).astype(bool)
            result[name]=(x[keep].reshape(1,-1) if name.endswith('::exp') else
                          (np.exp(x)*keep).sum(-1,keepdims=True).reshape(1,-1))
        else:
            stats = DifferenceStats()
            a = node.attrs
            maxpool_tensor(values[node.inputs[0]], kernel=a['kernel'], stride=a['stride'],
                           pad=a['padding'], apply=lambda x: np.maximum(x, 0), observer=stats.add)
            result[name] = stats.value
    return result


def calibrate(graph: Graph, inputs: dict[str, np.ndarray], batch: int = 100) -> dict[str, dict]:
    if batch <= 0:
        raise ValueError("batch must be positive")
    count = len(inputs[graph.inputs[0]])
    masks = {n.attrs.get("mask") for n in graph.nodes if n.op == "softmax"}
    masks.update(n.inputs[1] for n in graph.nodes if n.op == "select")
    # reference_forward promotes inputs to float64, so inspect the original dtype.
    observed = []
    for name, tensor in graph.tensors.items():
        if tensor.kind not in ("act", "input"):
            continue
        if name in graph.inputs and (name in masks or name == "mask" or name.endswith("_mask")
                                     or not np.issubdtype(np.asarray(inputs[name]).dtype, np.floating)):
            continue
        observed.append(name)
    result = {}
    softmax_rows = {}
    for start in range(0, count, batch):
        values = reference_forward(graph, {name: array[start:start+batch] for name, array in inputs.items()}, keep=True)
        for name in observed:
            value = values[name]
            low, high = float(np.min(value)), float(np.max(value))
            absolute = float(np.max(np.abs(value)))
            percentile = float(np.percentile(np.abs(value), 99.9))
            if name not in result:
                result[name] = dict(min=low, max=high, absmax=absolute, p999=percentile, count=int(value.size))
            else:
                old = result[name]
                old.update(min=min(old["min"], low), max=max(old["max"], high), absmax=max(old["absmax"], absolute),
                           p999=max(old["p999"], percentile), count=old["count"]+int(value.size))
        pool_names = {name for node, name in approximation_points(graph) if node.op != 'act'}
        if pool_names:
            for name, value in approximation_values(graph, values, include_softmax_inverse=False).items():
                if name not in pool_names:
                    continue
                low, high = float(value.min()), float(value.max())
                absolute = max(abs(low), abs(high))
                if name not in result:
                    result[name] = dict(min=low, max=high, absmax=absolute)
                else:
                    old = result[name]
                    old.update(min=min(old['min'], low), max=max(old['max'], high), absmax=max(old['absmax'], absolute))
        # Select one public normalization only after all calibration score
        # bounds are known. Keep the original exact-check observations above
        # available through approximation_values' unchanged default interface.
        for node in graph.nodes:
            if node.op == 'softmax':
                x = values[node.inputs[0]]
                mask = values[node.attrs['mask']] if node.attrs.get('mask') else None
                softmax_rows.setdefault(node.id, []).append((np.array(x, copy=True),
                    None if mask is None else np.array(mask, copy=True)))
    if softmax_rows:
        from .planners.transformer_rule import centered_softmax_adjustments, squared_softmax_adjustments
        for node in graph.nodes:
            if node.op != 'softmax':
                continue
            name = node.outputs[0]+'::inv'
            key_count = graph.tensors[node.inputs[0]].shape[-1]
            config = squared_softmax_adjustments(result[node.outputs[0]+'::exp'], key_count)
            # An explicit kernel transform, when present, is authoritative.
            config.update({key: node.attrs[key] for key in ('shift', 'steps', 'inv_scale') if key in node.attrs})
            shift, steps, scale = (config[key] for key in ('shift', 'steps', 'inv_scale'))
            if not math.isfinite(shift) or not math.isfinite(scale) or scale <= 0:
                raise ValueError('Softmax calibration requires finite public shift and positive inverse scale')
            centered_exp_name = node.outputs[0] + '::exp_centered'
            centered_inv_name = node.outputs[0] + '::inv_centered'
            centered_batches = []
            for x, mask in softmax_rows[node.id]:
                keep = np.ones(x.shape, dtype=bool)
                if node.attrs.get('keep') == 'causal':
                    keep &= np.arange(x.shape[-1])[None, :] <= np.arange(x.shape[-2])[:, None]
                    row_div = np.minimum(x.shape[-1], np.arange(1, x.shape[-2] + 1, dtype=np.float64)).reshape(
                        (1,) * (x.ndim - 2) + (x.shape[-2], 1))
                else:
                    row_div = float(x.shape[-1])
                if mask is not None:
                    keep &= mask.reshape((len(x),)+(1,)*(x.ndim-2)+(x.shape[-1],)).astype(bool)
                if not keep.any(axis=-1).all():
                    raise ValueError('Softmax calibration encountered an all-masked row')
                # Row-mean centered calibration scores (public divisor per row, zero extra inverse).
                row_mean = (x * keep).sum(-1, keepdims=True) / row_div
                x_centered = x - row_mean
                centered_active = x_centered[keep]
                if centered_active.size:
                    clo, chi = float(centered_active.min()), float(centered_active.max())
                    if centered_exp_name not in result:
                        result[centered_exp_name] = dict(min=clo, max=chi, absmax=max(abs(clo), abs(chi)))
                    else:
                        old = result[centered_exp_name]
                        old.update(min=min(old['min'], clo), max=max(old['max'], chi),
                                   absmax=max(old['absmax'], abs(clo), abs(chi)))
                centered_batches.append((x_centered, keep))
                # This is exactly the kernel's initial inverse input:
                # sum(exp((scores-shift)*2**(-steps))*mask)/inv_scale.
                # Exclude masked entries before exp, avoiding inf*0.
                z = np.where(keep, (x-shift)*(2.0**(-steps)), -np.inf)
                value = np.exp(z).sum(-1, keepdims=True)/scale
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite softmax inverse input under the declared public normalization')
                low, high = float(value.min()), float(value.max())
                if name not in result:
                    result[name] = dict(min=low, max=high, absmax=max(abs(low), abs(high)))
                else:
                    old = result[name]
                    old.update(min=min(old['min'], low), max=max(old['max'], high),
                               absmax=max(old['absmax'], abs(low), abs(high)))
            result[name]['normalization'] = dict(shift=shift, steps=steps, inv_scale=scale,
                scope='Initial inverse input of the declared public R0 kernel normalization; candidate kernels retain their own analytical inverse bounds',
                source='All calibration scores only; no heldout, confirmation or report data')
            if centered_exp_name in result:
                ccfg = centered_softmax_adjustments(result[centered_exp_name], None, key_count)
                cshift, csteps = ccfg['shift'], ccfg['steps']
                for x_centered, keep in centered_batches:
                    zc = np.where(keep, (x_centered - cshift) * (2.0 ** (-csteps)), -np.inf)
                    raw_sum = np.exp(zc).sum(-1, keepdims=True)
                    if not np.isfinite(raw_sum).all():
                        continue
                    rlo, rhi = float(raw_sum.min()), float(raw_sum.max())
                    if centered_inv_name not in result:
                        result[centered_inv_name] = dict(min=rlo, max=rhi, absmax=max(abs(rlo), abs(rhi)),
                                                         shift=cshift, steps=csteps)
                    else:
                        old = result[centered_inv_name]
                        old.update(min=min(old['min'], rlo), max=max(old['max'], rhi),
                                   absmax=max(old['absmax'], abs(rlo), abs(rhi)))
    return result
