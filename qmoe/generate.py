"""Generate text with the experts streaming off SSD.

    .venv/bin/python -m qmoe.generate --ckpt ~/models/mlx-community/Qwen3.6-35B-A3B-4bit \
        --cap 5000 --prompt "Write a haiku about SSDs" --tokens 128

`--cap` is the pool size in expert records. It is the main tuning knob: more
slots means a higher hit rate means fewer bytes off the SSD per token. Size it to
the RAM you can spare after the ~1.3 GB resident set, and never below
n_layers x experts_per_token (320 for Qwen3.6-35B-A3B), which is one token's
working set.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import mlx.core as mx

from . import pool as poolmod
from .loader import build
from .record import RecordReader
from .switch import install_streaming


def _install_signal_quiesce():
    """Join in-flight DMAs before a hard exit. Streaming file bytes into live
    Metal buffers while the process tears down is the documented way to provoke
    driver-level corruption; SIGTERM must drain first."""
    def handler(signum, _frame):
        poolmod.quiesce_all()
        os._exit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except ValueError:
            pass  # not on the main thread


def generate(model, tokenizer, prompt: str, n: int, pool=None, temp: float = 0.0,
             stream=sys.stdout):
    from mlx_lm.models.cache import make_prompt_cache

    ids = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)

    t0 = time.monotonic()
    logits = model(mx.array([ids]), cache=cache)
    mx.eval(logits)
    if pool is not None:
        pool.token_boundary()
    ttft = time.monotonic() - t0

    def pick(lg):
        if temp <= 0:
            return int(mx.argmax(lg))
        return int(mx.random.categorical(lg * (1 / temp)))

    out, tok = [], pick(logits[0, -1])
    t0 = time.monotonic()
    for _ in range(n):
        out.append(tok)
        if tokenizer.eos_token_id is not None and tok == tokenizer.eos_token_id:
            break
        logits = model(mx.array([[tok]]), cache=cache)
        mx.eval(logits)
        if pool is not None:
            pool.token_boundary()
        tok = pick(logits[0, -1])
        print(tokenizer.decode([out[-1]]), end="", flush=True, file=stream)
    dt = time.monotonic() - t0
    print(file=stream)
    return out, ttft, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path(os.environ.get("QMOE_CKPT", "")))
    ap.add_argument("--store", type=Path, default=None,
                    help="record store (default <ckpt>/experts, or $QMOE_STORE)")
    ap.add_argument("--cap", type=int, default=int(os.environ.get("QMOE_CAP", "0")),
                    help="pool size in expert records; 0 = no pool (slow but correct)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.0)
    a = ap.parse_args()

    _install_signal_quiesce()
    store = a.store or Path(os.environ.get("QMOE_STORE") or (a.ckpt / "experts"))
    reader = RecordReader(store)

    pool = None
    if a.cap:
        min_cap = reader.n_layers * 8
        if a.cap < min_cap:
            print(f"warning: cap {a.cap} is below one token's working set "
                  f"(~{min_cap}); expect forced evictions or an error", flush=True)
        pool = poolmod.SlotPool(reader, cap=a.cap)
        print(f"pool: {a.cap} slots = {pool.nbytes/1e9:.1f} GB  "
              f"(store {reader.n_layers * reader.n_experts * reader.rb / 1e9:.1f} GB, "
              f"coverage {a.cap / (reader.n_layers * reader.n_experts):.0%})", flush=True)
    print(f"transport: {'MTLIO' if poolmod.mtlio_enabled() else 'threaded pread'}",
          flush=True)

    model, tokenizer, _ = build(a.ckpt, skip_experts=True)
    if tokenizer is None:
        raise SystemExit(f"no tokenizer found in {a.ckpt}")
    swapped = install_streaming(model, reader, pool)
    print(f"streaming installed on {len(swapped)} layers\n", flush=True)

    try:
        out, ttft, dt = generate(model, tokenizer, a.prompt, a.tokens, pool, a.temp)
        print(f"\nprefill {ttft:.2f}s | decode {len(out)} tok in {dt:.2f}s "
              f"= {len(out)/dt:.2f} t/s")
        if pool is not None:
            st = pool.stats()
            print(f"pool: {st['hit_rate']:.1%} hits ({st['hits']}/"
                  f"{st['hits']+st['misses']}), forced syncs {st['forced_syncs']}")
            miss_gb = st["misses"] * reader.rb / 1e9
            print(f"bytes off SSD: {miss_gb:.2f} GB = {miss_gb/max(len(out),1)*1000:.0f} MB/tok")
    finally:
        poolmod.quiesce_all()


if __name__ == "__main__":
    main()
