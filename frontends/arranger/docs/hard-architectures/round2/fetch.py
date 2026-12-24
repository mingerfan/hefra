"""Fetch only public data for the optional real graph / Ling experiments."""

import argparse
import json
from pathlib import Path
import subprocess

HF = "https://huggingface.co/inclusionAI/Ling-3.0-tiny/resolve/main/"


def fetch(url, target, offset=None, end=None):
    if target.exists():
        return
    args = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--retry",
        "3",
        "--connect-timeout",
        "20",
        "--max-time",
        "300",
    ]
    if offset is not None:
        args += ["--range", f"{offset}-{end - 1}", "--max-filesize", str(end - offset + 100000)]
        url += f"?download=true&start={offset}&end={end}"
    tmp = target.with_suffix(".part")
    subprocess.run([*args, "--output", tmp, url], check=True)
    tmp.replace(target)


def fetch_ling(root):
    fetch(HF + "tokenizer.json", root / "tok.json")
    fetch(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        root / "text.txt",
    )
    for i in range(8):
        # Locate just the early blocks of the original safetensors shards.
        url = HF + f"model-{i:05d}-of-00032.safetensors"
        fetch(url, root / f"{i}.meta", 0, 8)
        start = 8 + int.from_bytes((root / f"{i}.meta").read_bytes(), "little")
        fetch(url, root / f"{i}.json", 8, start)
        meta = json.loads((root / f"{i}.json").read_text())
        model = [
            v["data_offsets"]
            for k, v in meta.items()
            if k.startswith(("model.layers.0.", "model.layers.1."))
        ]
        stop = max(b for a, b in model)
        print(f"Ling shard {i}, layer 0/1", flush=True)
        fetch(url, root / f"{i}.data", start, start + stop)
        if i == 0:
            a, b = meta["model.word_embeddings.weight"]["data_offsets"]
            # Keep embedding rows in separate 16384-row pieces for retry.
            step = 16384 * 1536 * 2
            for j, base in enumerate(range(a, b, step)):
                fetch(url, root / f"emb{j}.data", start + base, start + min(base + step, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("data", choices=["graphs", "ling"])
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.data == "graphs":
        fetch("https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz", args.root / "cora.tgz")
        fetch("https://snap.stanford.edu/data/facebook_combined.txt.gz", args.root / "fb.gz")
    else:
        fetch_ling(args.root)
