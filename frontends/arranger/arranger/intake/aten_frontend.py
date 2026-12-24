"""Real-tensor ATen tracing into the static core vocabulary."""

from collections import Counter
from contextlib import contextmanager
import copy
import operator
import sys
import traceback

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.shape_prop import ShapeProp

from . import decompose
from .graph import Graph, TensorInfo
from .observation import observe
from .torch_frontend import IntakeError
from .torch_mapping import Mapper, Unsupported, arg, axis, pair


CONTROL_FLOW_REASON = "data-dependent control flow: traced graph differs from module on other inputs"
_ACTS = {f"aten.{name}.default": name for name in
         ("relu", "silu", "sigmoid", "softplus", "tanh", "hardswish", "hardsigmoid", "exp", "rsqrt", "sqrt", "reciprocal", "erf")}
_IDENTITIES = {f"aten.{name}.default" for name in
               ("clone", "alias", "detach", "contiguous", "lift_fresh_copy")}
_BINARIES = {"aten.add.Tensor": "add", "aten.add_.Tensor": "add", "aten.add.Scalar": "add",
             "aten.sub.Tensor": "sub", "aten.sub_.Tensor": "sub", "aten.sub.Scalar": "sub",
             "aten.mul.Tensor": "mul", "aten.mul_.Tensor": "mul", "aten.mul.Scalar": "mul"}


@contextmanager
def _sdpa_math_guard():
    """Force MATH SDPA backend during make_fx so fused SDPA decomposes into matmul/softmax."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception:
        yield
        return
    with sdpa_kernel(SDPBackend.MATH):
        yield


@contextmanager
def _transformers_tracing_guard():
    """Let Transformers' is_tracing() recognize make_fx(..., tracing_mode='real').

    Prevents create_recurrent_attention_mask from calling torch.all(attention_mask == 1)
    and dropping the tensor mask during real-mode FX tracing.
    """
    patched = []
    always_true = lambda *args, **kwargs: True
    for mod_name in ("transformers.utils.generic", "transformers.masking_utils"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "is_tracing"):
            orig = getattr(mod, "is_tracing")
            setattr(mod, "is_tracing", always_true)
            patched.append((mod, orig))
    try:
        yield
    finally:
        for mod, orig in reversed(patched):
            setattr(mod, "is_tracing", orig)


def _trace_error(module, reason, *, stage=None, exc_type=None, location=None):
    record = dict(fx_node="<trace>", op="trace", target=type(module).__name__, reason=reason)
    if stage is not None:
        record["stage"] = stage
    if exc_type is not None:
        record["exc_type"] = exc_type
    if location is not None:
        record["location"] = location
    return IntakeError([record])


def _different(actual, expected):
    if isinstance(expected, torch.Tensor):
        return (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                or bool(torch.any(torch.abs(actual-expected) > 1e-9*(1+torch.abs(expected)))))
    if isinstance(expected, (tuple, list)):
        return (not isinstance(actual, type(expected)) or len(actual) != len(expected)
                or any(_different(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (not isinstance(actual, dict) or actual.keys() != expected.keys()
                or any(_different(actual[key], expected[key]) for key in expected))
    return actual != expected


class _AtenMapper(Mapper):
    def __init__(self, graph, module, names):
        super().__init__(graph, module)
        self.parameter_names = names
        self.constants = {}
        self.absorbed = set()
        for node in module.graph.nodes:
            if str(node.target) == "aten.t.default" and node.args[0].op == "get_attr":
                if node.users and all(self.linear_weight(user) is node.args[0] for user in node.users):
                    self.absorbed.add(node)

    def weight(self, name, value):
        if (isinstance(value, torch.Tensor) and value.device.type == "cpu"
                and value.dtype == torch.float64 and value.layout == torch.strided
                and value.data_ptr() in self.parameter_names):
            # Only registered storage from the private deepcopy may be shared.
            # Captured external tensors retain Mapper's snapshot-copy behavior.
            array = value.detach().numpy()
            array.setflags(write=False)
            self.graph.weights[name] = array
            self.graph.tensors[name] = TensorInfo(name, tuple(array.shape), "weight")
            return name
        return super().weight(name, value)

    @staticmethod
    def linear_weight(node):
        target = str(node.target)
        if target not in ("aten.addmm.default", "aten.mm.default"):
            return None
        value = node.args[2 if target == "aten.addmm.default" else 1]
        if (isinstance(value, torch.fx.Node) and str(value.target) == "aten.t.default"
                and isinstance(value.args[0], torch.fx.Node) and value.args[0].op == "get_attr"):
            return value.args[0]
        return None

    def tuple_result(self, node, op, attrs):
        for user in node.users:
            if user.target is not operator.getitem or user.args[1] not in (0, 1, 2):
                raise Unsupported("tuple result requires getitem[0]")
            if user.args[1] != 0 and user.users:
                raise Unsupported("only getitem[0] may have consumers")
        first = next((user.name for user in node.users if user.args[1] == 0), node.name+".0")
        shape = tuple(int(dim) for dim in node.meta["tensor_meta"][0].shape)
        self.emit(node, op, [self.activation(node.args[0])], attrs, names=[first], shapes=[shape])
        self.aliases[node] = [first, node.name+".1", node.name+".2"]

    def map(self, node):
        if node.op == "get_attr":
            value = self.module
            for part in node.target.split("."):
                value = getattr(value, part)
            if not isinstance(value, torch.Tensor):
                raise Unsupported("get_attr must hold a tensor")
            name = self.parameter_names.get(value.data_ptr(), "const."+node.target)
            self.aliases[node] = self.weight(name, value)
            self.constants[node] = value
            return
        if node in self.absorbed or not node.users:
            return
        if node.op != "call_function":
            raise Unsupported("aten op not in mapping table")
        # Evaluate only subgraphs whose entire transitive input is static. In
        # particular attention masks supplied as inputs never enter this table.
        if all(value in self.constants for value in node.all_input_nodes):
            if not any(part in str(node.target) for part in ('rand', 'empty')):
                resolved = lambda value: torch.fx.node.map_arg(value, lambda n: self.constants[n])
                value = node.target(*resolved(node.args), **resolved(node.kwargs))
                self.constants[node] = value
                if torch.is_tensor(value):
                    self.aliases[node] = self.constant(node, value)
                elif isinstance(value, (tuple, list)) and all(torch.is_tensor(v) for v in value):
                    self.aliases[node] = [self.constant(node, v) for v in value]
                else:
                    self.static[node] = value
                return
        if node.target is operator.getitem:
            self.getitem(node)
            return
        target = str(node.target)
        x = node.args[0] if node.args else None
        if target == "aten.convolution.default":
            if arg(node, 6, "transposed"):
                raise Unsupported("transposed convolution")
            stride_raw = node.args[3]
            is_1d = (isinstance(stride_raw, (tuple, list)) and len(stride_raw) == 1) or len(self.shape(x)) == 3
            if is_1d:
                def _single(v):
                    if isinstance(v, int):
                        return int(v)
                    if isinstance(v, (tuple, list)) and len(v) == 1 and isinstance(v[0], int):
                        return int(v[0])
                    raise Unsupported("conv1d expects static 1D integer stride/padding/dilation")
                attrs = dict(weight=self.get_weight(node.args[1]), stride=_single(stride_raw),
                             padding=_single(node.args[4]), dilation=_single(node.args[5]), groups=int(node.args[8]))
                if node.args[2] is not None:
                    attrs['bias'] = self.get_weight(node.args[2])
                self.emit(node, "conv1d", [self.activation(x)], attrs)
            else:
                attrs = dict(weight=self.get_weight(node.args[1]), stride=pair(stride_raw),
                             padding=pair(node.args[4]), dilation=pair(node.args[5]), groups=int(node.args[8]))
                if node.args[2] is not None:
                    attrs['bias'] = self.get_weight(node.args[2])
                self.emit(node, "conv2d", [self.activation(x)], attrs)
        elif target in ("aten.native_batch_norm.default", "aten._native_batch_norm_legit_no_training.default"):
            if target == "aten.native_batch_norm.default" and node.args[5]:
                raise Unsupported("BatchNorm requires training=False")
            attrs = dict(weight=self.get_weight(node.args[1]), bias=self.get_weight(node.args[2]),
                         mean=self.get_weight(node.args[3]), var=self.get_weight(node.args[4]),
                         eps=float(node.args[7 if target == "aten.native_batch_norm.default" else 6]))
            self.tuple_result(node, "batchnorm", attrs)
        elif target == "aten.softplus.default":
            beta = float(arg(node, 1, "beta", 1.0))
            threshold = float(arg(node, 2, "threshold", 20.0))
            attrs = dict(fn="softplus")
            if beta != 1.0:
                attrs["beta"] = beta
            if threshold != 20.0:
                attrs["threshold"] = threshold
            self.emit(node, "act", [self.activation(x)], attrs)
        elif target == "aten.leaky_relu.default":
            slope = float(arg(node, 1, "negative_slope", 0.01))
            src = self.activation(x)
            if slope == 0.0:
                self.emit(node, "act", [src], dict(fn="relu"))
            else:
                shape = self.shape(x)
                rel = node.name + ".relu"
                pos = node.name + ".pos"
                neg = node.name + ".neg"
                self.emit(node, "act", [src], dict(fn="relu"), names=[rel], shapes=[shape])
                self.emit(node, "mul", [rel], dict(scalar=1.0 - slope), names=[pos], shapes=[shape])
                self.emit(node, "mul", [src], dict(scalar=slope), names=[neg], shapes=[shape])
                self.emit(node, "add", [pos, neg], {})
        elif target in _ACTS or target == "aten.gelu.default":
            if target == "aten.gelu.default":
                mode = arg(node, 1, "approximate", "none")
                if mode not in ("none", "tanh"):
                    raise Unsupported(f"unknown GELU approximation {mode!r}")
                fn = "gelu_tanh" if mode == "tanh" else "gelu"
            else:
                fn = _ACTS[target]
            self.emit(node, "act", [self.activation(x)], dict(fn=fn))
        elif target in ("aten.clamp.default", "aten.clamp_min.default", "aten.clamp_max.default"):
            if target == "aten.clamp_min.default":
                min_v, max_v = arg(node, 1, "min"), None
            elif target == "aten.clamp_max.default":
                min_v, max_v = None, arg(node, 1, "max")
            else:
                min_v = arg(node, 1, "min", None)
                max_v = arg(node, 2, "max", None)
            if isinstance(min_v, torch.fx.Node) or isinstance(max_v, torch.fx.Node):
                raise Unsupported("clamp requires static scalar bounds")
            attrs = {}
            if min_v is not None:
                attrs["min"] = float(min_v)
            if max_v is not None:
                attrs["max"] = float(max_v)
            self.emit(node, "clamp", [self.activation(x)], attrs)
        elif target == "aten.cumsum.default":
            dim = axis(node.args[1], len(self.shape(x)))
            self.emit(node, "cumsum", [self.activation(x)], dict(axis=dim))
        elif target in ("aten.zeros_like.default", "aten.ones_like.default", "aten.full_like.default",
                        "aten.new_zeros.default", "aten.new_ones.default", "aten.new_full.default"):
            meta = node.meta.get("tensor_meta")
            if meta is None or not hasattr(meta, "shape"):
                raise Unsupported(f"{target} requires static tensor_meta shape")
            shape = tuple(int(v) for v in meta.shape)
            dtype = getattr(meta, "dtype", torch.float64)
            if target in ("aten.zeros_like.default", "aten.new_zeros.default"):
                fill_val = 0.0
            elif target in ("aten.ones_like.default", "aten.new_ones.default"):
                fill_val = 1.0
            else:
                raw_fill = node.args[1] if target == "aten.full_like.default" else node.args[2]
                if isinstance(raw_fill, torch.fx.Node):
                    raise Unsupported(f"{target} requires a static scalar fill value")
                fill_val = float(raw_fill)
            filled = torch.full(shape, fill_val, dtype=dtype)
            self.constants[node] = filled
            self.aliases[node] = self.constant(node, filled)
        elif target == 'aten.pow.Tensor_Scalar':
            self.emit(node, 'act', [self.activation(x)], dict(fn='pow', exponent=float(node.args[1])))
        elif (target == "aten.add_.Scalar" and str(x.target) == "aten.mean.dim"
              and len(x.users) == 1):
            # RMSNorm adds eps in-place to a fresh, private reduction even
            # after functionalization. No other use can observe that mutation.
            if arg(node, 2, "alpha", 1) != 1:
                raise Unsupported("add requires alpha=1")
            self.binary(node, "add", x, node.args[1])
        elif target in _BINARIES:
            if arg(node, 2, "alpha", 1) != 1:
                raise Unsupported("add/sub requires alpha=1")
            self.binary(node, _BINARIES[target], x, node.args[1])
        elif target == "aten.rsub.Scalar":
            if arg(node, 2, "alpha", 1) != 1:
                raise Unsupported("add/sub requires alpha=1")
            self.emit(node, "sub", [self.activation(x)], dict(reverse=True, scalar=float(node.args[1])))
        elif target == "aten.rsub.Tensor":
            if arg(node, 2, "alpha", 1) != 1:
                raise Unsupported("add/sub requires alpha=1")
            self.binary(node, "sub", node.args[1], x)
        elif target in ("aten.div.Tensor", "aten.div.Scalar"):
            denominator = node.args[1]
            if isinstance(denominator, torch.fx.Node) and self.ref(denominator) not in self.graph.weights:
                name = node.name+'.reciprocal'
                self.emit(node, 'act', [self.activation(denominator)], dict(fn='reciprocal'),
                          names=[name], shapes=[self.shape(denominator)])
                self.emit(node, 'mul', [self.activation(x), name], {})
            else:
                self.divide(node, x, denominator)
        elif target == "aten.neg.default":
            self.emit(node, "mul", [self.activation(x)], dict(scalar=-1.0))
        elif target in ("aten.addmm.default", "aten.mm.default"):
            weight = self.linear_weight(node)
            if weight is not None:
                if node.kwargs.get('alpha', 1) != 1 or node.kwargs.get('beta', 1) != 1:
                    raise Unsupported("linear addmm requires alpha=beta=1")
                attrs = dict(weight=self.get_weight(weight))
                if target == "aten.addmm.default":
                    attrs['bias'] = self.get_weight(node.args[0])
                self.emit(node, "linear", [self.activation(node.args[1] if target == "aten.addmm.default" else x)], attrs)
            elif target == "aten.mm.default":
                self.emit(node, "matmul", [self.activation(x), self.activation(node.args[1])], {})
            else:
                raise Unsupported("linear addmm requires t(weight get_attr)")
        elif target == "aten.bmm.default":
            self.emit(node, "matmul", [self.activation(x), self.activation(node.args[1])], {})
        elif target == "aten.t.default":
            self.emit(node, "permute", [self.ref(x)], dict(dims=(1, 0)))
        elif target == "aten.expand.default":
            if tuple(node.meta['tensor_meta'].shape) == self.shape(x):
                self.emit(node, "identity", [self.activation(x)], {})
            else:
                self.emit(node, 'broadcast', [self.activation(x)], dict(shape=tuple(node.meta['tensor_meta'].shape)))
        elif target in ("aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
                        "aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default"):
            self.emit(node, "reshape", [self.activation(x)], dict(shape=tuple(int(v) for v in node.meta['tensor_meta'].shape)))
        elif target == 'aten._to_copy.default':
            self.emit(node, 'cast', [self.ref(x)], dict(dtype=str(node.kwargs.get('dtype', torch.float64))))
        elif target == 'aten.copy.default':
            source = self.ref(node.args[1])
            dtype = node.meta['tensor_meta'].dtype
            if node.args[1].meta['tensor_meta'].dtype != dtype:
                name = node.name+'.cast'
                self.emit(node, 'cast', [source], dict(dtype=str(dtype)), names=[name],
                          shapes=[self.shape(node.args[1])])
                source = name
            self.emit(node, 'broadcast', [source], dict(shape=tuple(node.meta['tensor_meta'].shape)))
        elif target == 'aten.slice_scatter.default':
            dim = axis(arg(node, 2, 'dim', 0), len(self.shape(x)))
            length = self.shape(x)[dim]
            start, end, step = slice(arg(node, 3, 'start', 0), arg(node, 4, 'end', length),
                                     arg(node, 5, 'step', 1)).indices(length)
            self.emit(node, 'slice_scatter', [self.ref(x), self.ref(node.args[1])],
                      dict(axis=dim, start=start, end=end, step=step))
        elif target == 'aten.select.int':
            dim = axis(node.args[1], len(self.shape(x)))
            index = int(node.args[2]) % self.shape(x)[dim]
            temporary = node.name+'.slice'
            shape = list(self.shape(x)); shape[dim] = 1
            self.emit(node, 'slice', [self.activation(x)], dict(axis=dim, start=index, end=index+1, step=1),
                      names=[temporary], shapes=[shape])
            self.emit(node, 'reshape', [temporary], dict(shape=tuple(node.meta['tensor_meta'].shape)))
        elif target == "aten.permute.default":
            self.emit(node, "permute", [self.activation(x)], dict(dims=tuple(node.args[1])))
        elif target == "aten.transpose.int":
            dims = list(range(len(self.shape(x))))
            first, second = axis(node.args[1], len(dims)), axis(node.args[2], len(dims))
            dims[first], dims[second] = dims[second], dims[first]
            self.emit(node, "permute", [self.activation(x)], dict(dims=tuple(dims)))
        elif target == "aten.slice.Tensor":
            dim = axis(node.args[1], len(self.shape(x)))
            length = self.shape(x)[dim]
            start, end, step = slice(arg(node, 2, 'start', 0), arg(node, 3, 'end', length),
                                     arg(node, 4, 'step', 1)).indices(length)
            if (start, end, step) == (0, length, 1):
                self.emit(node, "identity", [self.activation(x)], {})
            else:
                self.emit(node, "slice", [self.activation(x)], dict(axis=dim, start=start, end=end, step=step))
        elif target == "aten.constant_pad_nd.default":
            if arg(node, 2, 'value', 0) != 0:
                raise Unsupported("pad requires value=0")
            self.emit(node, "pad", [self.activation(x)], dict(pads=tuple(node.args[1])))
        elif target == "aten.avg_pool2d.default":
            if (arg(node, 4, 'ceil_mode', False) or not arg(node, 5, 'count_include_pad', True)
                    or arg(node, 6, 'divisor_override', None) is not None):
                raise Unsupported("avg_pool2d requires ceil_mode=False, count_include_pad=True and no divisor_override")
            kernel = pair(node.args[1])
            attrs = dict(kernel=kernel, stride=pair(arg(node, 2, 'stride', []) or kernel),
                         padding=pair(arg(node, 3, 'padding', [0, 0])))
            self.emit(node, "avgpool", [self.activation(x)], attrs)
        elif target == "aten._adaptive_avg_pool2d.default":
            self.emit(node, "adaptive_avgpool", [self.activation(x)], dict(output_size=pair(node.args[1])))
        elif target in ("aten.mean.dim", "aten.sum.dim_IntList"):
            dims = node.args[1]
            dims = (dims,) if isinstance(dims, int) else tuple(dims)
            self.emit(node, "mean" if target == "aten.mean.dim" else "sum", [self.activation(x)],
                      dict(axes=tuple(axis(dim, len(self.shape(x))) for dim in dims),
                           keepdim=bool(arg(node, 2, 'keepdim', False))))
        elif target == "aten.cat.default":
            tensors = node.args[0]
            self.emit(node, "concat", [self.ref(tensor) for tensor in tensors],
                      dict(axis=axis(arg(node, 1, 'dim', 0), len(self.shape(tensors[0])))))
        elif target in ("aten.split.Tensor", "aten.split_with_sizes.default"):
            dim = axis(arg(node, 2, 'dim', 0), len(self.shape(x)))
            metas = node.meta['tensor_meta']
            names = [next((user.name for user in node.users if user.target is operator.getitem
                           and user.args[1] == index), f'{node.name}.{index}') for index in range(len(metas))]
            self.emit(node, "split", [self.activation(x)],
                      dict(axis=dim, sizes=tuple(int(meta.shape[dim]) for meta in metas)),
                      names=names, shapes=[tuple(int(v) for v in meta.shape) for meta in metas])
            self.aliases[node] = names
        elif target == "aten.unbind.int":
            dim = axis(arg(node, 1, 'dim', 0), len(self.shape(x)))
            metas = node.meta['tensor_meta']
            in_shape = list(self.shape(x))
            slice_shape = tuple(1 if i == dim else d for i, d in enumerate(in_shape))
            tmp_names = [f'{node.name}.u{i}' for i in range(len(metas))]
            self.emit(node, "split", [self.activation(x)],
                      dict(axis=dim, sizes=(1,) * len(metas)),
                      names=tmp_names, shapes=[slice_shape] * len(metas))
            out_names = [next((user.name for user in node.users if user.target is operator.getitem
                               and user.args[1] == index), f'{node.name}.{index}') for index in range(len(metas))]
            for tmp, out_name, meta in zip(tmp_names, out_names, metas):
                target_shape = tuple(int(v) for v in meta.shape)
                self.emit(node, "reshape", [tmp], dict(shape=target_shape),
                          names=[out_name], shapes=[target_shape])
            self.aliases[node] = out_names
        elif target == "aten.repeat.default":
            repeats = tuple(int(r) for r in node.args[1])
            if any(r < 1 for r in repeats):
                raise Unsupported("repeat requires positive integer repeats")
            cur = self.activation(x)
            cur_shape = list(self.shape(x))
            steps = []
            if len(repeats) > len(cur_shape):
                cur_shape = [1] * (len(repeats) - len(cur_shape)) + cur_shape
                steps.append(("reshape", tuple(cur_shape)))
            for i, r in enumerate(repeats):
                if r > 1:
                    cur_shape = list(cur_shape)
                    cur_shape[i] *= r
                    steps.append(("concat", (i, r, tuple(cur_shape))))
            if not steps:
                self.emit(node, "identity", [cur], {})
            else:
                for idx, (kind, info) in enumerate(steps):
                    out_name = node.name if idx == len(steps) - 1 else f"{node.name}.rep{idx}"
                    if kind == "reshape":
                        self.emit(node, "reshape", [cur], dict(shape=info), names=[out_name], shapes=[info])
                    else:
                        ax, r, out_shape = info
                        self.emit(node, "concat", [cur] * r, dict(axis=ax), names=[out_name], shapes=[out_shape])
                    cur = out_name
        elif target in ("aten._softmax.default", "aten._safe_softmax.default"):
            if target == "aten._softmax.default" and node.args[2]:
                raise Unsupported("softmax requires half_to_float=False")
            attrs = dict(axis=axis(node.args[1], len(self.shape(x))))
            if target == "aten._safe_softmax.default":
                attrs["safe"] = True
            self.emit(node, "softmax", [self.activation(x)], attrs)
        elif target == "aten.native_layer_norm.default":
            attrs = dict(normalized_shape=tuple(node.args[1]), eps=float(arg(node, 4, "eps", 1e-5)))
            for i, key in ((2, "weight"), (3, "bias")):
                value = arg(node, i, key, None)
                if value is not None:
                    attrs[key] = self.get_weight(value)
            self.tuple_result(node, "layernorm", attrs)
        elif target in ('aten.eq.Scalar', 'aten.ne.Scalar', 'aten.lt.Scalar', 'aten.le.Scalar',
                        'aten.gt.Scalar', 'aten.ge.Scalar', 'aten.eq.Tensor', 'aten.ne.Tensor',
                        'aten.lt.Tensor', 'aten.le.Tensor', 'aten.gt.Tensor', 'aten.ge.Tensor'):
            self.binary(node, 'compare', x, node.args[1])
            self.graph.nodes[-1].attrs['predicate'] = target.split('.')[1]
        elif target in ('aten.bitwise_and.Tensor', 'aten.logical_and.Tensor'):
            self.binary(node, 'bitwise_and', x, node.args[1])
        elif target in ('aten.bitwise_or.Tensor', 'aten.logical_or.Tensor'):
            self.binary(node, 'bitwise_or', x, node.args[1])
        elif target in ('aten.bitwise_not.default', 'aten.logical_not.default'):
            self.emit(node, 'bitwise_not', [self.activation(x)], {})
        elif target == 'aten.index.Tensor':
            idx_list = node.args[1]
            if not isinstance(idx_list, (list, tuple)):
                raise Unsupported("index.Tensor expects a list of index tensors or None")
            resolved_indices = []
            for item in idx_list:
                if item is None:
                    resolved_indices.append(None)
                elif isinstance(item, torch.fx.Node) and item in self.constants:
                    resolved_indices.append(self.ref(item))
                elif isinstance(item, torch.fx.Node) and self.ref(item) in self.graph.weights:
                    resolved_indices.append(self.ref(item))
                else:
                    raise Unsupported("data-dependent tensor indexing is unsupported")
            self.emit(node, 'index', [self.ref(x)], dict(indices=tuple(resolved_indices)))
        elif target in ('aten.where.self', 'aten.where.default'):
            inputs = []
            for value in node.args:
                inputs.append(self.ref(value) if isinstance(value, torch.fx.Node) else self.constant(node, value))
            self.emit(node, 'where', inputs, {})
        elif target in ('aten.masked_fill.Scalar', 'aten.masked_fill_.Scalar',
                        'aten.masked_fill.Tensor', 'aten.masked_fill_.Tensor'):
            mask = self.ref(node.args[1])
            fill = self.ref(node.args[2]) if isinstance(node.args[2], torch.fx.Node) else self.constant(node, node.args[2])
            self.emit(node, 'where', [mask, fill, self.ref(x)], {})
        elif target in _IDENTITIES:
            self.emit(node, "identity", [self.ref(x)], {})
        elif target == "aten.max_pool2d_with_indices.default":
            kernel = pair(node.args[1])
            attrs = dict(kernel=kernel, stride=pair(arg(node, 2, 'stride', []) or kernel),
                         padding=pair(arg(node, 3, 'padding', [0, 0])),
                         dilation=pair(arg(node, 4, 'dilation', [1, 1])),
                         ceil_mode=bool(arg(node, 5, 'ceil_mode', False)))
            used_indices = [user for user in node.users if user.target is operator.getitem and user.args[1] == 1 and user.users]
            if used_indices:
                first = next((user.name for user in node.users if user.target is operator.getitem and user.args[1] == 0), node.name+'.0')
                second = used_indices[0].name
                shapes = [tuple(int(dim) for dim in meta.shape) for meta in node.meta['tensor_meta']]
                inputs = [self.activation(node.args[0])]
                self.emit(node, 'maxpool', inputs, dict(attrs), names=[first], shapes=[shapes[0]])
                self.emit(node, 'maxpool_indices', inputs, dict(attrs), names=[second], shapes=[shapes[1]])
                self.aliases[node] = [first, second]
            else:
                self.tuple_result(node, 'maxpool', attrs)
        else:
            raise Unsupported("aten op not in mapping table")


def _explain_unmapped(module, inputs, errors, *, functional):
    """Obtain source scopes only on failure, without slowing normal model imports."""
    def traced(*args):
        return module(*args)
    # PyTorch's module stack tracer takes the original scope from this wrapper.
    fn = torch.func.functionalize(traced) if functional else traced
    fn._orig_mod = module
    try:
        with torch.no_grad(), _transformers_tracing_guard(), _sdpa_math_guard():
            traced_graph = make_fx(fn, tracing_mode="real", record_module_stack=True)(*inputs)
    except Exception:
        return  # Keep the original ATen name and tensor metadata on older torch versions.
    nodes = {n.name: n for n in traced_graph.graph.nodes}
    for item in errors:
        n = nodes.get(item["fx_node"])
        if n is not None and str(n.target) == item["target"]:
            scope = n.meta.get("nn_module_stack")
            if scope:
                path, source = list(scope.values())[-1]
                item.update(module_path=path or "<root>", module_type=str(source))


def _fold_quick_gelu(graph):
    """Recognize exactly x * sigmoid(1.702 * x), preserving unrelated consumers."""
    by_output = {name: n for n in graph.nodes for name in n.outputs}
    uses = Counter(v for n in graph.nodes for v in n.inputs)
    uses.update(graph.outputs)
    removed = set()
    for n in graph.nodes:
        if n.op != "mul" or len(n.inputs) != 2:
            continue
        for x, gate in (n.inputs, n.inputs[::-1]):
            sig = by_output.get(gate)
            if not sig or sig.op != "act" or sig.attrs.get("fn") != "sigmoid":
                continue
            scale = by_output.get(sig.inputs[0])
            if (not scale or scale.op != "mul" or scale.inputs != [x]
                    or scale.attrs.get("scalar") != 1.702):
                continue
            n.op, n.inputs, n.attrs = "act", [x], dict(fn="quick_gelu")
            uses[gate] -= 1
            if not uses[gate]:
                removed.add(sig.id)
                uses[sig.inputs[0]] -= 1
                if not uses[sig.inputs[0]]:
                    removed.add(scale.id)
            break
    if removed:
        for node in graph.nodes:
            if node.id in removed:
                for name in node.outputs:
                    graph.tensors.pop(name, None)
        graph.nodes = [n for n in graph.nodes if n.id not in removed]
    return graph


def import_module_aten(module, example_inputs: tuple, name: str, *,
                       validation_inputs=None, observer=None) -> Graph:
    probes = None
    if validation_inputs is not None:
        probes = tuple(validation_inputs)
        if not probes:
            raise ValueError('validation_inputs must contain at least one complete input tuple')
        for probe in probes:
            if not isinstance(probe, tuple) or len(probe) != len(example_inputs):
                raise ValueError('Validation input count differs from trace inputs')
            if any(value.shape != example.shape for value, example in zip(probe, example_inputs)):
                raise ValueError('Validation input shapes differ from trace inputs')
        probes = tuple(tuple(value.to(dtype=torch.float64) for value in probe) for probe in probes)
    with observe(observer, 'intake.deepcopy'):
        m = copy.deepcopy(module).eval().double()
        inputs = tuple(value.to(dtype=torch.float64) for value in example_inputs)
    functional = False
    stage = "intake.make_fx"
    try:
        with torch.no_grad():
            with observe(observer, 'intake.make_fx'), _transformers_tracing_guard(), _sdpa_math_guard():
                gm = make_fx(m, tracing_mode="real")(*inputs)
            # Effect-only writes (e.g. writing a computed value into a view)
            # cannot be discarded just because their returned tensor is dead.
            # Convert observable mutations into explicit dataflow before static
            # folding. Keep the already supported SSA-style add_ path stable.
            if any(getattr(getattr(node.target, '_schema', None), 'is_mutable', False)
                   and (not node.users or str(node.target) not in _BINARIES)
                   for node in gm.graph.nodes if node.op == 'call_function'):
                functional = True
                stage = "intake.functionalize"
                with observe(observer, 'intake.functionalize'), _transformers_tracing_guard(), _sdpa_math_guard():
                    gm = make_fx(torch.func.functionalize(m), tracing_mode='real')(*inputs)
            if probes is None:
                stage = "intake.legacy_probes"
                with observe(observer, 'intake.legacy_probes'):
                    generator = torch.Generator().manual_seed(20261022)
                    for _ in range(3):
                        samples = tuple(torch.randn(value.shape, generator=generator, dtype=torch.float64)
                                        for value in inputs)
                        if _different(gm(*samples), m(*samples)):
                            raise _trace_error(m, CONTROL_FLOW_REASON, stage=stage)
            else:
                stage = "intake.real_probes"
                with observe(observer, 'intake.real_probes', probe_count=len(probes)):
                    for index, samples in enumerate(probes):
                        with observe(observer, 'intake.real_probe', probe_index=index):
                            if _different(gm(*samples), m(*samples)):
                                raise _trace_error(m, CONTROL_FLOW_REASON, stage=stage)
            stage = "intake.shape_prop"
            with observe(observer, 'intake.shape_prop'):
                ShapeProp(gm).propagate(*inputs)
    except IntakeError:
        raise
    except Exception as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        loc = f"{frames[-1].filename}:{frames[-1].lineno} ({frames[-1].name})" if frames else None
        reason = f"{stage}: {type(exc).__name__}: {exc}"
        raise _trace_error(m, reason, stage=stage, exc_type=type(exc).__name__, location=loc) from exc
    with observe(observer, 'intake.map_weights'):
        names = {}
        for key, value in list(m.named_parameters())+list(m.named_buffers()):
            names.setdefault(value.data_ptr(), key)
        graph = Graph(name, [], {}, {}, [], [])
        mapper = _AtenMapper(graph, gm, names)
        errors = []
        output = None
        for node in gm.graph.nodes:
            meta = node.meta.get('tensor_meta')
            if hasattr(meta, 'shape'):
                graph.tensors[node.name] = TensorInfo(node.name, tuple(int(v) for v in meta.shape),
                                                      'input' if node.op == 'placeholder' else 'act')
            if node.op == 'placeholder':
                graph.inputs.append(node.name)
            elif node.op == 'output':
                output = node
            else:
                try:
                    mapper.map(node)
                except Unsupported as exc:
                    shapes = [tuple(v.meta['tensor_meta'].shape) for v in node.all_input_nodes
                              if hasattr(v.meta.get('tensor_meta'), 'shape')]
                    errors.append(dict(fx_node=node.name, op=node.op, target=str(node.target), reason=str(exc),
                                       aten_op=str(node.target), module_path="<root>", module_type=type(m).__name__,
                                       input_shapes=shapes, output_shape=tuple(meta.shape) if hasattr(meta, 'shape') else None))
        if errors:
            _explain_unmapped(m, inputs, errors, functional=functional)
            raise IntakeError(errors)

        def outputs(value):
            if isinstance(value, torch.fx.Node):
                resolved = mapper.aliases.get(value, value.name)
                return [resolved] if isinstance(resolved, str) else list(resolved)
            if isinstance(value, (tuple, list)):
                return [name for item in value for name in outputs(item)]
            raise IntakeError([dict(fx_node=output.name, op='output', target=str(output.target),
                                    reason='output must contain tensors')])

        graph.outputs = outputs(output.args[0])
        graph = _fold_quick_gelu(decompose.run(_fold_flat_rmsnorm(graph)))
        graph.intake_stats = dict(original_nodes=sum(node.op == 'call_function' for node in gm.graph.nodes),
                                 folded_nodes=sum(node.op == 'call_function' and node in mapper.constants
                                                  for node in gm.graph.nodes),
                                 original_unmapped={})
    return graph


def _fold_flat_rmsnorm(graph):
    """Recognize x * rsqrt(mean(x**2, -1, keepdim=True) + eps) [* gamma]."""
    producers = {out: node for node in graph.nodes for out in node.outputs}
    uses = Counter(name for node in graph.nodes for name in node.inputs)
    uses.update(graph.outputs)
    removed = set()

    def private(name, kind):
        node = producers.get(name)
        return node if node and node.op == kind and uses[name] == 1 else None

    for product in graph.nodes:
        if product.op != "mul" or len(product.inputs) != 2:
            continue
        for x, inverse in (product.inputs, reversed(product.inputs)):
            shape = graph.tensors[x].shape
            inv = private(inverse, "act")
            if len(shape) != 2 or inv is None or inv.attrs["fn"] != "rsqrt":
                continue
            add = private(inv.inputs[0], "add")
            if add is None or not add.attrs.get("scalar", 0) > 0:
                continue
            mean = private(add.inputs[0], "mean")
            if mean is None or not mean.attrs["keepdim"] or tuple(mean.attrs["axes"]) != (1,):
                continue
            square = private(mean.inputs[0], "act") or private(mean.inputs[0], "mul")
            if square is None or not (square.op == "act" and square.inputs == [x]
                                      and square.attrs == dict(fn="pow", exponent=2)
                                      or square.op == "mul" and square.inputs == [x, x]):
                continue
            removed.update(n.id for n in (inv, add, mean, square))
            weight = None
            if uses[product.outputs[0]] == 1 and product.outputs[0] not in graph.outputs:
                consumer, = graph.consumers(product.outputs[0])
                key = consumer.attrs.get("const")
                if consumer.op == "mul" and key is not None and graph.weights[key].shape == shape[1:]:
                    weight = key
                    product.outputs = consumer.outputs
                    removed.add(consumer.id)
            product.op = "rmsnorm"
            product.inputs = [x]
            product.attrs = dict(weight=weight, eps=add.attrs["scalar"])
            break
    graph.nodes = [n for n in graph.nodes if n.id not in removed]
    return graph
