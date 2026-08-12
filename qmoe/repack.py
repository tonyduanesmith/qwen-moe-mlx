"""Repack a checkpoint's routed experts into the packed record store.

    pack   --layers 0-39     write <store>/L.experts (+ manifest.json once)
    verify --layers 0-39     re-read K random records, byte-compare vs the source
    bench  --layer 0         random-record pread timing, F_NOCACHE (the SSD's own
                             number, not the page cache's)

`verify` is not optional ceremony. The record store is the model: a silent byte
error here surfaces as mysterious degradation a long way downstream, so the
store is byte-checked against the checkpoint before anything trusts it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .record import MANIFEST

PROJS = ("gate_proj", "up_proj", "down_proj")
KINDS = (("w", "weight"), ("s", "scales"), ("b", "biases"))

# Checkpoint key prefixes seen in the wild for the same architecture: the
# mlx-vlm convert nests the text tower, a text-only convert does not.
PREFIXES = ("language_model.model.layers.{L}.mlp.switch_mlp.",
            "model.language_model.layers.{L}.mlp.switch_mlp.",
            "model.layers.{L}.mlp.switch_mlp.",
            "model.layers.{L}.ffn.switch_mlp.")


def _index(ckpt: Path) -> dict:
    return json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]


def _text_cfg(ckpt: Path) -> dict:
    cfg = json.loads((ckpt / "config.json").read_text())
    return cfg.get("text_config", cfg), cfg


def _resolve(idx: dict, layer: int) -> str:
    """-> the key prefix this checkpoint uses for `layer`'s switch_mlp."""
    for p in PREFIXES:
        base = p.format(L=layer)
        if base + "gate_proj.weight" in idx:
            return base
    raise KeyError(f"no switch_mlp keys for layer {layer}; tried {PREFIXES}")


_SHARD_CACHE: dict[str, dict] = {}


def _shard(ckpt: Path, name: str) -> dict:
    """Lazily-loaded shard, memoised one at a time.

    Checkpoints pack ~10 layers into a single multi-GB shard, so loading per
    tensor would reopen the same file nine times per layer. Layers are packed in
    order, so a one-entry cache turns that into one open per shard; holding more
    than one would pin several GB of mappings for no gain.
    """
    if name not in _SHARD_CACHE:
        _SHARD_CACHE.clear()
        _SHARD_CACHE[name] = mx.load(str(ckpt / name))
    return _SHARD_CACHE[name]


# numpy has no bfloat16, so a straight np.array() on MLX scales/biases raises.
# Repack only ever moves *bytes*, so we stage through a same-width integer view
# and record the true MLX dtype in the manifest separately. Affine quantisation
# puts scales/biases in bfloat16; mxfp4 puts them in uint8, which needs none of
# this — hence the fallback rather than an unconditional view.
_VIEW_BY_WIDTH = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}


def _to_np(a) -> tuple[np.ndarray, str]:
    """-> (byte-identical numpy array, true MLX dtype name)."""
    name = str(a.dtype).rsplit(".", 1)[-1]
    try:
        return np.array(a), name
    except (RuntimeError, TypeError):
        width = a.nbytes // max(a.size, 1)
        return np.array(a.view(_VIEW_BY_WIDTH[width])), name


def _load_layer(ckpt: Path, idx: dict, layer: int):
    """-> ({'gate_proj_w': [E,...], ...}, {'gate_proj_w': 'uint32', ...}).

    Absent tensors (e.g. a quant mode with no biases) are simply omitted, and
    the manifest records only what exists — that is what keeps the record layout
    a property of the checkpoint rather than of this file.
    """
    base = _resolve(idx, layer)
    out, dtypes = {}, {}
    for p in PROJS:
        for short, kind in KINDS:
            key = f"{base}{p}.{kind}"
            if key not in idx:
                continue
            arr, dt = _to_np(_shard(ckpt, idx[key])[key])
            out[f"{p}_{short}"] = arr
            dtypes[f"{p}_{short}"] = dt
    return out, dtypes


def _fields(tensors: dict[str, np.ndarray], dtypes: dict[str, str]) -> tuple[list[dict], int]:
    """Field table in a fixed, documented order: per proj, weight/scales/biases.

    `dtype` is the MLX dtype the tensor really has (what pool buffers must be
    allocated as); `np_dtype` is the same-width type numpy stages it through.
    They differ exactly when MLX has a type numpy lacks, e.g. bfloat16.
    """
    fields, off = [], 0
    for p in PROJS:
        for short, _ in KINDS:
            name = f"{p}_{short}"
            if name not in tensors:
                continue
            a = tensors[name][0]
            fields.append({"name": name, "shape": list(a.shape),
                           "dtype": dtypes[name], "np_dtype": str(a.dtype),
                           "offset": off, "nbytes": int(a.nbytes)})
            off += int(a.nbytes)
    return fields, off


def _record_bytes(tensors, fields, e: int) -> bytes:
    return b"".join(np.ascontiguousarray(tensors[f["name"]][e]).tobytes()
                    for f in fields)


def pack(ckpt: Path, store: Path, layers):
    idx = _index(ckpt)
    tcfg, cfg = _text_cfg(ckpt)
    qcfg = cfg.get("quantization", {})
    store.mkdir(parents=True, exist_ok=True)
    manifest = None
    for L in layers:
        t0 = time.monotonic()
        tensors, dtypes = _load_layer(ckpt, idx, L)
        if manifest is None:
            fields, rb = _fields(tensors, dtypes)
            n_experts = int(tensors[fields[0]["name"]].shape[0])
            manifest = {
                "record_bytes": rb,
                "n_experts": n_experts,
                "n_layers": int(tcfg["num_hidden_layers"]),
                "fields": fields,
                "projs": list(PROJS),
                "quant": {"bits": int(qcfg.get("bits", 4)),
                          "group_size": int(qcfg.get("group_size", 64)),
                          "mode": qcfg.get("mode", "affine")},
                "source": str(ckpt),
            }
            (store / MANIFEST).write_text(json.dumps(manifest, indent=1))
            print(f"manifest: {n_experts} experts/layer, record_bytes={rb:,} "
                  f"({rb/1e6:.3f} MB), {len(fields)} fields, "
                  f"quant={manifest['quant']}", flush=True)
        fields = manifest["fields"]
        n_experts = manifest["n_experts"]
        path = store / f"{L}.experts"
        tmp = path.with_suffix(".experts.partial")
        with open(tmp, "wb") as f:
            for e in range(n_experts):
                f.write(_record_bytes(tensors, fields, e))
        os.replace(tmp, path)  # a torn file must never look like a valid one
        sz = path.stat().st_size
        assert sz == manifest["record_bytes"] * n_experts, sz
        print(f"layer {L}: {sz/1e9:.2f} GB in {time.monotonic()-t0:.1f}s", flush=True)


def verify(ckpt: Path, store: Path, layers, k: int = 12):
    idx = _index(ckpt)
    manifest = json.loads((store / MANIFEST).read_text())
    rb, fields = manifest["record_bytes"], manifest["fields"]
    n_experts = manifest["n_experts"]
    bad = 0
    for L in layers:
        tensors, _ = _load_layer(ckpt, idx, L)
        with open(store / f"{L}.experts", "rb") as f:
            for e in random.sample(range(n_experts), min(k, n_experts)):
                f.seek(e * rb)
                if f.read(rb) != _record_bytes(tensors, fields, e):
                    bad += 1
                    print(f"  BYTE MISMATCH layer {L} expert {e}")
        print(f"layer {L}: {min(k, n_experts)} random records byte-checked", flush=True)
    print(f"VERIFY: {'PASS - byte-identical' if bad == 0 else f'FAIL ({bad} bad records)'}")
    return bad == 0


def bench(store: Path, layer: int, n: int = 96, top_k: int = 8):
    manifest = json.loads((store / MANIFEST).read_text())
    rb, n_experts = manifest["record_bytes"], manifest["n_experts"]
    n_layers = manifest["n_layers"]
    fd = os.open(store / f"{layer}.experts", os.O_RDONLY)
    try:
        import fcntl
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE: bypass the page cache, measure the SSD
    except OSError:
        pass
    experts = [random.randrange(n_experts) for _ in range(n)]
    t0 = time.monotonic()
    total = sum(len(os.pread(fd, rb, e * rb)) for e in experts)
    dt = time.monotonic() - t0
    os.close(fd)
    gbs = total / 1e9 / dt
    per_tok = top_k * n_layers * rb / 1e9
    print(f"BENCH layer {layer}: {n} random records ({total/1e9:.2f} GB) in {dt:.2f}s "
          f"= {gbs:.1f} GB/s (QD1, F_NOCACHE)")
    print(f"  cold bound: top-{top_k} x {n_layers} layers x {rb/1e6:.2f} MB = "
          f"{per_tok:.3f} GB/tok -> {per_tok/gbs*1000:.0f} ms/tok all-miss "
          f"({gbs/per_tok:.1f} t/s at this rate, zero cache)")


def parse_layers(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pack", "verify", "bench"])
    ap.add_argument("--ckpt", type=Path,
                    default=Path(os.environ.get("QMOE_CKPT", "")),
                    help="checkpoint dir (or $QMOE_CKPT)")
    ap.add_argument("--store", type=Path, default=None,
                    help="record store dir (default: <ckpt>/experts, or $QMOE_STORE)")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=8)
    a = ap.parse_args()

    store = a.store or Path(os.environ.get("QMOE_STORE") or (a.ckpt / "experts"))
    if a.mode == "pack":
        pack(a.ckpt, store, parse_layers(a.layers))
    elif a.mode == "verify":
        raise SystemExit(0 if verify(a.ckpt, store, parse_layers(a.layers)) else 1)
    else:
        bench(store, a.layer, top_k=a.top_k)


if __name__ == "__main__":
    main()
