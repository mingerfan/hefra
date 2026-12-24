"""Float64 PT-Graph semantic interpreter, independent of FHE lowering.

This interpreter checks imports only. It supplies neither candidate selection
nor a replacement for encrypted execution.
"""

import math

import numpy as np


def forward(graph, inputs, *, keep=False):
    import torch
    from torch.nn import functional as F

    values = {name: torch.as_tensor(np.array(value), dtype=torch.float64)
              for name, value in graph.weights.items()}
    for name in graph.inputs:
        value = inputs[name]
        values[name] = (value.detach().to(dtype=torch.float64) if torch.is_tensor(value)
                        else torch.as_tensor(np.asarray(value), dtype=torch.float64))
    batch = len(values[graph.inputs[0]])
    for node in graph.nodes:
        a = node.attrs
        args = [values[name] for name in node.inputs]
        x = args[0]
        w = lambda key: values[a[key]] if a.get(key) is not None else None
        op = node.op
        if op == 'conv2d':
            result = F.conv2d(x.to(torch.float64), w('weight'), w('bias'), a['stride'], a['padding'], a['dilation'], a['groups'])
        elif op == 'patchify':
            patches = F.unfold(x, kernel_size=a['patch'], stride=a['patch']).transpose(1, 2)
            result = F.pad(patches, (0, 0, 1, 0))
        elif op == 'conv1d':
            result = F.conv1d(x.to(torch.float64), w('weight'), w('bias'), a['stride'], a['padding'], a['dilation'], a['groups'])
        elif op == 'linear':
            result = F.linear(x.to(torch.float64), w('weight'), w('bias'))
        elif op == 'matmul':
            if a.get('transpose_b') is not None:
                h,kv=a['heads'],a['kv_heads'];y=args[1]
                if a['transpose_b']:
                    n,l,d=x.shape;k=y.shape[1];dh=d//h
                    q=x.reshape(n,l,h,dh).transpose(1,2)
                    k=y.reshape(n,k,kv,dh).transpose(1,2).repeat_interleave(h//kv,dim=1)
                    result=q@k.transpose(-1,-2)
                    if a.get('scale') is not None:result=result*a['scale']
                else:
                    n,h,l,k=x.shape;dh=y.shape[-1]//kv
                    v=y.reshape(n,k,kv,dh).transpose(1,2).repeat_interleave(h//kv,dim=1)
                    result=(x@v).transpose(1,2).reshape(n,l,h*dh)
            else:
                dt = torch.result_type(x, args[1])
                result = torch.matmul(x.to(dt), args[1].to(dt))
        elif op in ('add', 'sub', 'mul'):
            y = args[1] if len(args) > 1 else w('const') if 'const' in a else a['scalar']
            result = x+y if op == 'add' else x*y if op == 'mul' else y-x if a.get('reverse') else x-y
        elif op == 'batchnorm':
            result = F.batch_norm(x, w('mean'), w('var'), w('weight'), w('bias'), training=False, eps=a['eps'])
        elif op == 'layernorm':
            result = F.layer_norm(x, a['normalized_shape'], w('weight'), w('bias'), a['eps'])
        elif op == 'rmsnorm':
            group_size = a.get('group_size')
            if group_size is not None and group_size != x.shape[-1]:
                if x.shape[-1] % group_size != 0:
                    raise ValueError(f'{node.id}: rmsnorm group_size={group_size} does not divide {x.shape[-1]}')
                grouped = x.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
                inv_rms = torch.rsqrt((grouped * grouped).mean(-1, keepdim=True) + a['eps'])
                out = grouped * inv_rms
                if w('weight') is not None:
                    out = out * w('weight')
                result = out.reshape(x.shape)
            else:
                result = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + a['eps'])
                if w('weight') is not None:
                    result = result * w('weight')
        elif op == 'shuffle':
            result=x[...,a['index']]*torch.tensor(a['sign'],dtype=torch.float64)
        elif op == 'select':
            result=(x*args[1][...,None]).sum(dim=1,keepdim=True)
        elif op == 'act':
            fn = a['fn']
            functions = dict(relu=F.relu, silu=F.silu, sigmoid=torch.sigmoid, tanh=torch.tanh,
                             hardswish=F.hardswish, hardsigmoid=F.hardsigmoid, exp=torch.exp, rsqrt=torch.rsqrt,
                             sqrt=torch.sqrt, reciprocal=torch.reciprocal, erf=torch.erf)
            if fn in functions:
                result = functions[fn](x)
            elif fn == 'quick_gelu':
                result = x * torch.sigmoid(1.702 * x)
            elif fn == 'softplus':
                result = F.softplus(x, beta=a.get('beta', 1.0), threshold=a.get('threshold', 20.0))
            elif fn in ('gelu', 'gelu_tanh'):
                result = F.gelu(x, approximate='tanh' if fn == 'gelu_tanh' else 'none')
            elif fn == 'pow':
                result = torch.pow(x, a['exponent'])
            else:
                raise ValueError(f'{node.id}: unknown act function {fn}')
        elif op == 'softmax':
            safe = bool(a.get('safe', False))
            if 'keep' in a:
                keep_mask=torch.ones_like(x,dtype=torch.bool)
                if a['keep']=='causal':
                    keep_mask &= torch.arange(x.shape[-1])[None,:] <= torch.arange(x.shape[-2])[:,None]
                if len(args)>1:
                    keep_mask &= args[1].reshape((len(args[1]),)+(1,)*(x.ndim-2)+(x.shape[-1],)).bool()
                result=torch.softmax(x.masked_fill(~keep_mask,float('-inf')),dim=-1)
                if safe:
                    all_masked = ~keep_mask.any(dim=-1, keepdim=True)
                    result = torch.where(all_masked, torch.zeros_like(result), result)
            else:
                result = torch.softmax(x, dim=a['axis'])
                if safe:
                    all_neg_inf = torch.isneginf(x).all(dim=a['axis'], keepdim=True)
                    result = torch.where(all_neg_inf, torch.zeros_like(result), result)
        elif op == 'maxpool_indices':
            result = F.max_pool2d(x, a['kernel'], a['stride'], a['padding'], a['dilation'], a['ceil_mode'], return_indices=True)[1]
        elif op == 'maxpool':
            result = F.max_pool2d(x, a['kernel'], a['stride'], a['padding'], a['dilation'], a['ceil_mode'])
        elif op == 'avgpool':
            result = F.avg_pool2d(x, a['kernel'], a['stride'], a['padding'])
        elif op == 'adaptive_avgpool':
            result = F.adaptive_avg_pool2d(x, a['output_size'])
        elif op == 'flatten':
            result = torch.flatten(x, a['start_dim'], a['end_dim'])
        elif op in ('reshape', 'broadcast'):
            shape = tuple(a['shape'])
            # Graphs describe batch=1. The optional batched reference extension
            # only changes an existing leading singleton, never other axes.
            if batch != 1 and shape and shape[0] == 1:
                shape = (batch,) + shape[1:]
            result = x.reshape(shape) if op == 'reshape' else x.expand(shape)
        elif op == 'permute':
            result = x.permute(a['dims'])
        elif op == 'concat':
            result = torch.cat(args, dim=a['axis'])
        elif op == 'slice':
            indices = [slice(None)] * x.ndim
            indices[a['axis']] = slice(a['start'], a['end'], a['step'])
            result = x[tuple(indices)]
        elif op == 'split':
            result = torch.split(x, a['sizes'], dim=a['axis'])
        elif op == 'pad':
            result = F.pad(x, a['pads'])
        elif op in ('mean', 'sum'):
            function = torch.mean if op == 'mean' else torch.sum
            result = function(x, dim=a['axes'], keepdim=a['keepdim'])
        elif op == 'cumsum':
            result = torch.cumsum(x, dim=a['axis'])
        elif op == 'clamp':
            result = torch.clamp(x, min=a.get('min'), max=a.get('max'))
        elif op == 'bitwise_and':
            y = args[1] if len(args) > 1 else w('const') if 'const' in a else a['scalar']
            result = (x.bool() & torch.as_tensor(y).bool()).to(dtype=x.dtype)
        elif op == 'bitwise_or':
            y = args[1] if len(args) > 1 else w('const') if 'const' in a else a['scalar']
            result = (x.bool() | torch.as_tensor(y).bool()).to(dtype=x.dtype)
        elif op == 'bitwise_not':
            result = (~x.bool()).to(dtype=x.dtype)
        elif op == 'index':
            idx = tuple(
                slice(None) if item is None
                else (values[item].bool() if values[item].dtype == torch.bool else values[item].long())
                for item in a['indices']
            )
            result = x[idx]
        elif op == 'identity':
            result = x
        elif op == 'cast':
            result = x.to(getattr(torch, a['dtype'].removeprefix('torch.')))
        elif op == 'compare':
            y = args[1] if len(args) > 1 else w('const') if 'const' in a else a['scalar']
            result = getattr(torch, a['predicate'])(x, y)
        elif op == 'where':
            result = torch.where(x.bool(), args[1], args[2])
        elif op == 'slice_scatter':
            result = torch.slice_scatter(x, args[1], dim=a['axis'], start=a['start'], end=a['end'], step=a['step'])
        else:
            raise ValueError(f'{node.id}: no reference semantics for {op}')
        outputs = result if op == 'split' else [result]
        values.update(zip(node.outputs, outputs))
    return values if keep else {name: values[name].detach().cpu().numpy() for name in graph.outputs}


reference_forward = forward
