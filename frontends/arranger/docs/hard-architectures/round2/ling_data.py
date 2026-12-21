"""Offline teacher fixtures. No downloaded model code is executed."""

import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

TRAIN, VALID, TEST = 16384, 2048, 2048
C, H, D = 32, 16, 128


def f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def weights(root):
    for i in range(8):
        header = json.loads((root / f"{i}.json").read_text())
        for name, entry in header.items():
            if not name.startswith(("model.layers.0.", "model.layers.1.")):
                continue
            assert entry["dtype"] in ("BF16", "F32")
            array = np.memmap(
                root / f"{i}.data",
                mode="r",
                offset=entry["data_offsets"][0],
                shape=tuple(entry["shape"]),
                dtype="<u2" if entry["dtype"] == "BF16" else "<f4",
            )
            yield name.removeprefix("model.layers.").removesuffix(".weight"), array


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80.0, 80.0)))


def rms(x, w):
    return x * w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def kda(x, w, sample):
    # B independent 32-token windows. Same convolution convention as a
    # causal depthwise Conv1d with three zero history samples.
    def proj(name):
        return (x @ w[name + "_proj"].T).reshape(len(x), C, H, -1)

    def conv(name):
        p = proj(name)
        conv = w[name + "_conv1d"].reshape(H, D, 4)
        z = p * conv[:, :, 3]
        for j in range(1, 4):
            z[:, j:] += p[:, :-j] * conv[:, :, 3 - j]
        return z * sigmoid(z)

    def norm(q):
        return q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)

    q = norm(conv("q")) * np.float32(D**-0.5)
    k = norm(conv("k"))
    v = conv("v")
    beta = sigmoid(proj("b"))
    alpha = np.exp(-5 * sigmoid((proj("f") + w["dt_bias"].reshape(H, D)) * np.exp(w["A_log"])[:, None]))
    state = np.zeros((len(x), H, D, D), np.float32)
    out = np.empty_like(q)
    for i in range(C):
        state *= alpha[:, i, :, :, None]
        pred = np.einsum("bhd,bhdv->bhv", k[:, i], state)
        state += (beta[:, i] * k[:, i])[..., None] * (v[:, i] - pred)[..., None, :]
        out[:, i] = np.einsum("bhd,bhdv->bhv", q[:, i], state)
    if sample is not None:
        sample.update(
            {
                name: u[0].copy()
                for name, u in zip(
                    ("q", "k", "v", "alpha", "beta", "out", "state"),
                    (q, k, v, alpha, beta, out, state),
                    strict=True,
                )
            }
        )
    y = rms(out, w["o_norm"]) * sigmoid(proj("g"))
    return y.reshape(len(x), C, H * D) @ w["o_proj"].T


def choose(x, k):
    a = np.zeros_like(x)
    np.put_along_axis(a, np.argsort(-x, axis=-1, kind="stable")[..., :k], 1, axis=-1)
    return a


def route(s, bias):
    u = (s + bias).reshape(-1, 8, 16)
    g = (choose(u, 2) * u).sum(2)
    valid = choose(g, 4)
    z = np.where(valid[..., None] != 0, u, -np.inf).reshape(-1, 128)
    raw = choose(z, 8) * s
    return raw / raw.sum(1, keepdims=True), g, z


def mlp(x, w, prefix):
    gate = x @ w[prefix + "gate_proj"].T
    h = (gate * sigmoid(gate)) * (x @ w[prefix + "up_proj"].T)
    return h @ w[prefix + "down_proj"].T, h


def teacher(root):
    total = TRAIN + VALID + TEST
    tok = Tokenizer.from_file(str(root / "tok.json"))
    ids = np.array(
        tok.encode((root / "text.txt").read_text()[:90000], add_special_tokens=False).ids[:total]
    ).reshape(-1, C)
    x = np.empty((*ids.shape, 1536), np.float32)
    for i in np.unique(ids // 16384):
        a = np.memmap(root / f"emb{i}.data", mode="r", dtype="<u2").reshape(-1, 1536)
        sel = ids // 16384 == i
        x[sel] = f32(a[ids[sel] % 16384])
    raw = dict(weights(root))

    def read(name):
        w = raw[name]
        return f32(w) if w.dtype == np.uint16 else np.asarray(w)

    w = {k: read(k) for k in raw if ".experts." not in k}
    sample = {}
    for i in (0, 1):
        prefix = f"{i}.attention."
        attn = {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)}
        for start in range(0, len(x), 16):
            a = x[start : start + 16]
            a += kda(
                rms(a, w[f"{i}.input_layernorm"]),
                attn,
                sample if i == 1 and start == (TRAIN + VALID) // C else None,
            )
            a[:] = (
                rms(a, w[f"{i}.post_attention_layernorm"])
                if i
                else (a + mlp(rms(a, w["0.post_attention_layernorm"]), w, "0.mlp.")[0])
            )
        print(f"layer {i} through attention", file=sys.stderr, flush=True)
    x = x.reshape(total, -1)
    bias = w["1.mlp.gate.expert_bias"]
    logits = x @ w["1.mlp.gate"].T
    s = sigmoid(logits)
    g, _, _ = route(s, bias)
    shared, h = mlp(x, w, "1.mlp.shared_experts.")
    target = np.zeros_like(shared)
    for e in range(128):
        rows = np.flatnonzero(g[:, e])
        p = f"1.mlp.experts.{e}."
        ew = {k: read(k) for k in raw if k.startswith(p)}
        assert len(ew) == 3
        target[rows] += g[rows, e, None] * mlp(x[rows], ew, p)[0]
    assert np.isfinite(target).all() and np.all((g > 0).sum(1) == 8)
    np.savez(
        root / "teacher.npz",
        x=x,
        h=h,
        shared=shared,
        target=target * 2.5,
        g=g,
        s=s,
        bias=bias,
        logits=logits,
        ids=ids,
        **sample,
    )


if __name__ == "__main__":
    teacher(Path(sys.argv[1]))
