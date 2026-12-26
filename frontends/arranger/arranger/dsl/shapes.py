"""R1 shape inference over static tuples and public weight-shape metadata."""

import builtins
from math import prod
from typing import Callable

from .ops_spec import OPS


class ShapeError(Exception):
    pass


class WeightError(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg
        super().__init__(msg)


def _axis(axis, rank):
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        raise ShapeError(f"axis {axis} outside rank {rank}")
    return axis


def _pair(value):
    return (value, value) if type(value) is int else value


def patch_shape(shape, patch):
    """A CLS placeholder followed by raster-ordered, non-overlapping tiles."""
    ph, pw = _pair(patch)
    if (len(shape) != 4 or shape[0] != 1 or min(ph, pw) < 1
            or shape[2] % ph or shape[3] % pw):
        raise ShapeError("patch packing requires [1,C,H,W] divisible by the patch shape")
    return 1, 1 + (shape[2] // ph) * (shape[3] // pw), shape[1] * ph * pw


def infer(kind: str, in_shapes: list[tuple], attrs: dict,
          wshape: Callable[[str], tuple]) -> list[tuple]:
    a = {key: attrs.get(key, field.default) for key, field in OPS[kind].attrs.items()}
    x = in_shapes[0]
    rank = len(x)

    def weight(ref):
        return tuple(wshape(ref.name))

    def expected(ref, shape):
        actual = weight(ref)
        if actual != shape:
            raise WeightError("E_WEIGHT_SHAPE", f"{ref.name}: expected {shape}, got {actual}")

    def bn(prefix, channels):
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            name = prefix + "." + suffix
            actual = tuple(wshape(name))
            if actual != (channels,):
                raise WeightError("E_WEIGHT_SHAPE", f"{name}: expected {(channels,)}, got {actual}")

    if kind == "pack" and a.get("patch") is not None:
        return [patch_shape(x, a["patch"])]
    if kind in ("pack", "relayout", "act", "poly", "scale", "refresh"):
        return [x]
    if kind == "softmax":
        _axis(a["axis"], rank)
        if a.get('mask') is not None and (len(in_shapes) != 2 or in_shapes[1] != (1, x[-1])):
            raise ShapeError('softmax key Mask must have shape [1,Lk]')
        return [x]
    if kind == "conv2d":
        if rank != 4 or x[0] != 1:
            raise ShapeError("conv2d requires [1,C,H,W]")
        w = weight(a["w"])
        if len(w) != 4:
            raise WeightError("E_WEIGHT_SHAPE", f"{a['w'].name}: expected rank 4, got {w}")
        co, ci, kh, kw = w
        groups = a["groups"]
        if x[1] % groups or co % groups or ci != x[1] // groups:
            raise WeightError("E_WEIGHT_SHAPE", f"{a['w'].name}: channels/groups incompatible with {x}")
        sh, sw = _pair(a["stride"])
        ph, pw = _pair(a["pad"])
        dh, dw = _pair(a["dilation"])
        ho = (x[2] + 2*ph - dh*(kh-1) - 1)//sh + 1
        wo = (x[3] + 2*pw - dw*(kw-1) - 1)//sw + 1
        if min(ho, wo) < 1:
            raise ShapeError("conv2d produces an empty spatial dimension")
        if a["b"] is not None:
            expected(a["b"], (co,))
        if a["bn"] is not None:
            bn(a["bn"], co)
        return [(1, co, ho, wo)]
    if kind == "linear":
        if rank < 1:
            raise ShapeError("linear requires rank >= 1")
        w = weight(a["w"])
        if len(w) != 2 or w[1] != x[-1]:
            raise WeightError("E_WEIGHT_SHAPE", f"{a['w'].name}: expected [out,{x[-1]}], got {w}")
        if a["b"] is not None:
            expected(a["b"], (w[0],))
        return [x[:-1] + (w[0],)]
    if kind == "matmul":
        y = in_shapes[1]
        if a['transpose_b'] is not None:
            h, kv = a['heads'], a['kv_heads']
            if h is None or kv is None:
                raise ShapeError('attention matmul requires heads and kv_heads')
            if a['transpose_b']:
                if rank != 3 or len(y) != 3 or x[-1] % h or y[-1] % kv or x[-1]//h != y[-1]//kv:
                    raise ShapeError('Q/K token head dimensions differ')
                return [(1, h, x[1], y[1])]
            if rank != 4 or len(y) != 3 or x[1] != h or x[-1] != y[1] or y[-1] % kv:
                raise ShapeError('P/V attention dimensions differ')
            return [(1, x[2], h*(y[-1]//kv))]
        if rank < 2 or len(y) < 2 or x[:-2] != y[:-2] or x[-1] != y[-2]:
            raise ShapeError("matmul requires equal batch shapes and matching contracted dimensions")
        return [x[:-2] + (x[-2], y[-1])]
    if kind in ("avgpool", "maxpool"):
        if rank != 4:
            raise ShapeError("avgpool requires rank 4")
        kh, kw = _pair(a["k"])
        sh, sw = _pair(a["stride"] or a["k"])
        ph, pw = _pair(a["pad"])
        ho, wo = (x[2]+2*ph-kh)//sh+1, (x[3]+2*pw-kw)//sw+1
        if min(ho, wo) < 1:
            raise ShapeError("avgpool produces an empty spatial dimension")
        return [x[:2] + (ho, wo)]
    if kind in ("mean", "sum"):
        axes = a["axis"] if isinstance(a["axis"], tuple) else (a["axis"],)
        axes = tuple(_axis(axis, rank) for axis in axes)
        if len(set(axes)) != len(axes):
            raise ShapeError("Reduction axes must be distinct")
        result = tuple(1 if i in axes else n for i, n in enumerate(x)) if a["keepdim"] else tuple(
            n for i, n in enumerate(x) if i not in axes)
        if not result:
            raise ShapeError("Scalar reductions are outside PT-DSL v1")
        return [result]
    if kind in ("add", "sub", "mul"):
        if "scalar" in attrs:
            return [x]
        if 'constant' in attrs:
            shape = weight(attrs['constant'])
            if len(shape) > rank or any(u not in (1, v) for u, v in zip(shape, x[rank-len(shape):])):
                raise ShapeError('public operand must broadcast to the input shape')
            return [x]
        if x != in_shapes[1]:
            raise ShapeError(f"{kind} requires equal tensor shapes")
        return [x]
    if kind == "bias":
        expected(a["b"], (x[_axis(a["axis"], rank)],))
        return [x]
    if kind == "batchnorm":
        if rank < 2:
            raise ShapeError("batchnorm requires rank >= 2")
        bn(a["bn"], x[1])
        return [x]
    if kind in ('layernorm', 'rmsnorm'):
        if rank < 1:
            raise ShapeError("layernorm requires rank >= 1")
        group_size = a.get("group_size") if kind == "rmsnorm" else None
        norm_width = x[-1] if group_size is None else group_size
        if norm_width <= 0 or x[-1] % norm_width != 0:
            raise ShapeError(f"rmsnorm group_size={norm_width} must divide last dimension {x[-1]}")
        for key in ("w", "b"):
            if a.get(key) is not None:
                expected(a[key], (norm_width,))
        return [x]
    if kind == 'shuffle':
        if rank != 3 or len(a['index']) != x[-1] or max(a['index']) >= x[-1]:
            raise ShapeError('shuffle index/sign must describe the last token dimension')
        return [x]
    if kind == 'select':
        if rank != 3 or in_shapes[1] != (1, x[1]):
            raise ShapeError('select requires [1,L,D] and Mask[1,L]')
        return [(1, 1, x[-1])]
    if kind == "flatten":
        start = _axis(a["start_dim"], rank)
        return [x[:start] + (prod(x[start:]),)]
    if kind == "conv1d":
        if rank != 3:
            raise ShapeError("conv1d expects rank-3 [N, C, L] input")
        n, c, l_in = x
        g = a["groups"]
        if g <= 0 or c % g != 0:
            raise ShapeError("conv1d groups must divide input channels")
        wshape = weight(a["w"])
        if len(wshape) != 3 or wshape[1] != c // g or wshape[0] % g != 0:
            raise ShapeError(f"conv1d weight {a['w'].name} shape mismatch for input {x} and groups={g}")
        c_out, _, k = wshape
        if a.get("b") is not None:
            expected(a["b"], (c_out,))
        l_out = (l_in + 2 * a["pad"] - a["dilation"] * (k - 1) - 1) // a["stride"] + 1
        if l_out <= 0:
            raise ShapeError("conv1d output length must be positive")
        return [(n, c_out, l_out)]
    if kind == "cumsum":
        _axis(a["axis"], rank)
        return [x]
    if kind == "clamp":
        if a.get("min") is not None and a.get("max") is not None and a["min"] > a["max"]:
            raise ShapeError("clamp min must not exceed max")
        return [x]
    if kind == "reshape":
        target = list(a["shape"])
        if target.count(-1) > 1 or any(n < 1 and n != -1 for n in target):
            raise ShapeError("Invalid reshape dimensions")
        if -1 in target:
            known = prod(n for n in target if n != -1)
            if prod(x) % known:
                raise ShapeError("Inferred reshape dimension must divide the element count")
            target[target.index(-1)] = prod(x)//known
        if prod(target) != prod(x):
            raise ShapeError("reshape changes the element count")
        return [tuple(target)]
    if kind == "permute":
        dims = tuple(_axis(axis, rank) for axis in a["dims"])
        if sorted(dims) != list(range(rank)):
            raise ShapeError("permute dims must be a permutation of all axes")
        return [tuple(x[i] for i in dims)]
    if kind == "concat":
        axis = _axis(a["axis"], rank)
        if any(len(y) != rank or any(y[i] != x[i] for i in range(rank) if i != axis) for y in in_shapes):
            raise ShapeError("concat shapes differ outside the concatenated axis")
        return [x[:axis] + (sum(y[axis] for y in in_shapes),) + x[axis+1:]]
    if kind == "slice":
        axis = _axis(a["axis"], rank)
        length = len(range(*builtins.slice(a["start"], a["end"], a["step"]).indices(x[axis])))
        if length < 1:
            raise ShapeError("slice produces an empty dimension")
        return [x[:axis] + (length,) + x[axis+1:]]
    if kind == "split":
        axis = _axis(a["axis"], rank)
        if sum(a["sizes"]) != x[axis]:
            raise ShapeError("split sizes must sum to the split dimension")
        return [x[:axis] + (size,) + x[axis+1:] for size in a["sizes"]]
    if kind == "pad":
        pads = a["pads"]
        if len(pads)//2 > rank:
            raise ShapeError("pad has more pairs than tensor dimensions")
        result = list(x)
        for i in range(len(pads)//2):
            result[rank-1-i] += pads[2*i] + pads[2*i+1]
        return [tuple(result)]
    raise ShapeError(f"Unknown operator {kind}")
