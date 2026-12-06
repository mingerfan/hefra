"""CIFAR-10 ResNet-20 weights, independent NumPy inference, and leveled segments."""

from dataclasses import dataclass

import numpy as np

if __package__:
    from .bsgs_ops import Layout, PackedLinear, AvgPool, conv2d, fold_batch_norm
    from .bsgs_ops import packed_conv2d, packed_avgpool, packed_fc
    from .poly_act import Recipe, activate, recipe
else:
    from bsgs_ops import Layout, PackedLinear, AvgPool, conv2d, fold_batch_norm
    from bsgs_ops import packed_conv2d, packed_avgpool, packed_fc
    from poly_act import Recipe, activate, recipe


@dataclass(frozen=True)
class Conv:
    weights: np.ndarray
    bias: np.ndarray | None
    stride: int = 1
    pad: int = 1

    def direct(self, x):
        return conv2d(x, self.weights, self.bias, stride=self.stride, pad=self.pad)

    def compile(self, layout):
        return packed_conv2d(layout, self.weights, self.bias, stride=self.stride, pad=self.pad)


def _normalize(weights, gain):
    axes = tuple(range(1, weights.ndim))
    return gain * weights / np.abs(weights).sum(axis=axes, keepdims=True)


def _seeded_conv(rng, cin, cout, gain, stride=1):
    # Choose well-conditioned BN parameters, then fold them before compiling.
    gamma = rng.uniform(0.8, 1.2, cout)
    var = rng.uniform(0.7, 1.3, cout)
    mean = rng.uniform(-0.02, 0.02, cout)
    eps = 1e-5
    scale = gamma / np.sqrt(var + eps)
    raw = _normalize(rng.normal(size=(cout, cin, 3, 3)), gain) / scale[:, None, None, None]
    beta = mean * scale + rng.uniform(-0.005, 0.005, cout)
    w, b = fold_batch_norm(raw, None, gamma, beta, mean, var, eps)
    return Conv(w, b, stride)


@dataclass(frozen=True)
class Block:
    name: str
    conv1: Conv
    conv2: Conv
    shortcut: Conv | None = None

    def direct(self, x, act, trace):
        n = self.name
        a = trace(f"{n}.conv1", self.conv1.direct(x))
        a = trace(f"{n}.act1", act(a))
        b = trace(f"{n}.conv2", self.conv2.direct(a))
        skip = x if self.shortcut is None else trace(f"{n}.projection", self.shortcut.direct(x))
        return trace(f"{n}.act2", act(trace(f"{n}.sum", b + skip)))

    def compile(self, layout, act):
        a = self.conv1.compile(layout)
        b = self.conv2.compile(a.output)
        skip = None if self.shortcut is None else self.shortcut.compile(layout)
        return PackedBlock(self.name, a, b, skip, act)


def seeded_block(seed, stage, index, cin, cout):
    rng = np.random.default_rng(np.random.SeedSequence([seed, stage, index]))
    downsample = cin != cout
    # A fixed rectangular identity projection (with gain) supplies the
    # stride-2 shortcut without adding trainable layers to the 20-layer net.
    skip = Conv(0.5 * np.eye(cout, cin)[:, :, None, None], None, 2, 0) if downsample else None
    return Block(f"stage{stage}.block{index}",
                 _seeded_conv(rng, cin, cout, 0.30, 2 if downsample else 1),
                 _seeded_conv(rng, cout, cout, 0.15), skip)


@dataclass(frozen=True)
class ResNet20:
    stem: Conv
    stages: tuple[tuple[Block, ...], ...]
    fc_weights: np.ndarray
    fc_bias: np.ndarray

    def direct(self, x, act, trace=None):
        def emit(name, value):
            if trace is not None:
                trace(name, value)
            return value

        x = emit("stem.act", act(emit("stem.conv", self.stem.direct(x))))
        for stage in self.stages:
            for block in stage:
                x = block.direct(x, act, emit)
        x = emit("head.avgpool", x.mean(axis=(1, 2)))
        return emit("head.fc", self.fc_weights @ x + self.fc_bias)

    def compile(self, slots=16384, act=None):
        act = recipe() if act is None else act
        stem = PackedStem(self.stem.compile(Layout((3, 32, 32), slots)), act)
        layout = stem.output
        stages = []
        for stage in self.stages:
            blocks = []
            for block in stage:
                plan = block.compile(layout, act)
                blocks.append(plan)
                layout = plan.output
            stages.append(blocks)
        pool = packed_avgpool(layout)
        head = PackedHead(pool, packed_fc(pool.output, self.fc_weights, self.fc_bias))
        # Three BasicBlocks would exceed the budget, even with degree 3.
        # Each segment is independently callable and has a single live output.
        a, b, c = stages
        return (Segment("stem-stage1a", (stem, a[0])), Segment("stage1b", tuple(a[1:])),
                Segment("stage2a", (b[0],)), Segment("stage2b", tuple(b[1:])),
                Segment("stage3a", (c[0],)), Segment("stage3b", tuple(c[1:])),
                Segment("head", (head,)))


def seeded_resnet20(seed=20):
    rng = np.random.default_rng(seed)
    stem = _seeded_conv(rng, 3, 16, 0.35)
    stages = tuple(tuple(seeded_block(seed, stage, i, cin if i == 0 else cout, cout)
                         for i in range(3))
                   for stage, (cin, cout) in enumerate(((16, 16), (16, 32), (32, 64)), 1))
    return ResNet20(stem, stages, _normalize(rng.normal(size=(10, 64)), 0.8),
                    rng.uniform(-0.0001, 0.0001, 10))


def synthetic_input(seed=0):
    rng = np.random.default_rng(seed)
    # Mix a coarse colour field with per-pixel perturbation. Range [-1,1].
    coarse = rng.uniform(-1, 1, (3, 8, 8)).repeat(4, axis=1).repeat(4, axis=2)
    return 0.75 * coarse + 0.25 * rng.uniform(-1, 1, (3, 32, 32))


def _emit(trace, name, layout, value):
    if trace is not None:
        trace(name, layout, value)
    return value


@dataclass(frozen=True)
class PackedBlock:
    name: str
    conv1: PackedLinear
    conv2: PackedLinear
    shortcut: PackedLinear | None
    act: Recipe

    @property
    def input(self):
        return self.conv1.input

    @property
    def output(self):
        return self.conv2.output

    @property
    def depth(self):
        main = self.conv1.depth + self.act.depth + self.conv2.depth
        skip = 0 if self.shortcut is None else self.shortcut.depth
        return max(main, skip) + self.act.depth

    def required_rotations(self):
        rotations = self.conv1.required_rotations() | self.conv2.required_rotations()
        return rotations if self.shortcut is None else rotations | self.shortcut.required_rotations()

    def __call__(self, engine, x, trace=None):
        def emit(label, layout, value):
            return _emit(trace, f"{self.name}.{label}", layout, value)

        a = emit("conv1", self.conv1.output, self.conv1(engine, x))
        a = emit("act1", self.conv1.output, activate(engine, a, self.act, self.conv1.output.size))
        b = emit("conv2", self.output, self.conv2(engine, a))
        skip = x if self.shortcut is None else emit("projection", self.output, self.shortcut(engine, x))
        y = emit("sum", self.output, engine.align_add(b, skip))
        return emit("act2", self.output, activate(engine, y, self.act, self.output.size))


@dataclass(frozen=True)
class PackedStem:
    conv: PackedLinear
    act: Recipe

    @property
    def input(self):
        return self.conv.input

    @property
    def output(self):
        return self.conv.output

    @property
    def depth(self):
        return self.conv.depth + self.act.depth

    def required_rotations(self):
        return self.conv.required_rotations()

    def __call__(self, engine, x, trace=None):
        y = _emit(trace, "stem.conv", self.output, self.conv(engine, x))
        return _emit(trace, "stem.act", self.output, activate(engine, y, self.act, self.output.size))


@dataclass(frozen=True)
class PackedHead:
    pool: AvgPool
    fc: PackedLinear

    @property
    def input(self):
        return self.pool.input

    @property
    def output(self):
        return self.fc.output

    @property
    def depth(self):
        return self.pool.depth + self.fc.depth

    def required_rotations(self):
        return self.pool.required_rotations() | self.fc.required_rotations()

    def __call__(self, engine, x, trace=None):
        x = _emit(trace, "head.avgpool", self.pool.output, self.pool(engine, x))
        return _emit(trace, "head.fc", self.output, self.fc(engine, x))


@dataclass(frozen=True)
class Segment:
    name: str
    layers: tuple[PackedStem | PackedBlock | PackedHead, ...]

    @property
    def input(self):
        return self.layers[0].input

    @property
    def output(self):
        return self.layers[-1].output

    @property
    def depth(self):
        return sum(layer.depth for layer in self.layers)

    def required_rotations(self):
        return set().union(*(layer.required_rotations() for layer in self.layers))

    def __call__(self, engine, x, trace=None):
        for layer in self.layers:
            x = layer(engine, x, trace)
        return x


def required_rotations(segments):
    return set().union(*(segment.required_rotations() for segment in segments))
