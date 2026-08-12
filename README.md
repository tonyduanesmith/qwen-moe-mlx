# qwen-moe-mlx

Run **Qwen3.6-35B-A3B** on Apple Silicon with less RAM than the model needs, by
keeping the hot experts wired in memory and streaming the rest off SSD on demand.

The model is 19.4 GB at 4-bit. Only ~1.3 GB of that is attention, routers, shared
experts and the LM head — the other **18.1 GB is 10,240 routed experts**, of which
any single token touches just 320 (top-8 across 40 layers) for **566 MB**. So you
do not need to hold the model in RAM. You need to hold the *popular* experts in
RAM and fetch the rest, and on a 16 GB machine a ~10 GB pool covers over half the
store.

Derived from a DeepSeek-V4-Flash streaming engine, generalised: the record store,
slot pool and gather path are driven entirely by `manifest.json` and know nothing
about Qwen.

## Status

Working. Correctness gates pass end to end (9/9, bit-equal), and the engine runs
the real `mlx-community/Qwen3.6-35B-A3B-4bit` weights: **1.39 GB resident, 92%
pool hit rate, ~37 t/s on an M5 Pro** (see "Throughput" for why that number does
not transfer to a 16 GB machine).

Not yet built: an OpenAI-compatible server, layer-major prefill, MTP speculative
decoding.

## Requirements

- macOS on Apple Silicon
- `mlx-lm` ≥ 0.31.3 (ships `qwen3_5_moe`, which is what Qwen3.6-35B-A3B reports
  as its `model_type`)
- **Fast path only:** an MLX build exposing `_unsafe_writable_ptr` and,
  ideally, `mx.mtlio`.

That second requirement deserves an explanation, because it is the difference
between a usable engine and an unusable one. In stock MLX, `buffer[slot] = x` is
a *functional scatter*: it rebuilds the entire pool buffer graph on every
assignment, hundreds of times per token. Measured on the parent engine: **0.10
t/s**. The pool therefore writes through raw byte views into its own buffers,
which needs that primitive.

Without it the engine still runs and is still bit-exact — it just takes the
per-call mini-stack path instead of the pool (`--cap 0`), re-reading records
every time. Correct, considerably slower.

`mx.mtlio` (Apple's sanctioned file→GPU DMA) is the other big lever: one IO
command buffer per miss batch, landing bytes straight in the wired slot rows with
no pread and no numpy staging copy. Worth +34–51% decode on the parent engine.
Set `QMOE_MTLIO=0` to fall back to threaded preads.

## Setup

```bash
pip install "mlx-lm>=0.31.3"
```

```bash
hf download mlx-community/Qwen3.6-35B-A3B-4bit --local-dir ~/models/Qwen3.6-35B-A3B-4bit
```

Repack the routed experts into the record store (~18.1 GB, alongside the 19.4 GB
checkpoint — **budget ~38 GB of free disk**), then byte-verify it:

```bash
python -m qmoe.repack pack --ckpt ~/models/Qwen3.6-35B-A3B-4bit --layers 0-39
```

```bash
python -m qmoe.repack verify --ckpt ~/models/Qwen3.6-35B-A3B-4bit --layers 0-39
```

Verification is not ceremony. The record store *is* the model; a silent byte
error surfaces as mysterious quality loss a long way downstream.

Once verified, the checkpoint's expert shards are redundant — only the ~1.3 GB
non-expert weights and the tokenizer are still needed at load time.

## Run

```bash
python -m qmoe.generate --ckpt ~/models/Qwen3.6-35B-A3B-4bit --cap 5000 --tokens 128 --prompt "Explain MoE routing"
```

`--cap` is the pool size in expert records (1.77 MB each) and is the main knob:
more slots → higher hit rate → fewer bytes off the SSD per token.

| Machine | `--cap` | Pool | Coverage |
|---|---|---|---|
| 16 GB (M1 Pro / M3 Pro) | 4000–5000 | 7.1–8.8 GB | 39–49% |
| 24–48 GB | 5000 | 8.8 GB | 49% |
| 36 GB+ | — | just load it resident; you don't need this repo |

5000 is the measured knee on every machine with room for it — larger pools buy no
hit rate and eventually cost throughput (see "Throughput"). On 16 GB, drop to
~4000 if you see paging.

Never set `--cap` below `n_layers × experts_per_token` = **320**, one token's
working set. Below that the pool would have to recycle a slot claimed by the call
in flight; the engine raises rather than returning quietly wrong output.

Useful env vars: `QMOE_MTLIO=0` (pread transport), `QMOE_WIRED_GB` (wired limit —
worth setting so the pool is not paged out under streaming pressure),
`QMOE_MEMLIMIT_GB`, `QMOE_CACHE_GB`.

## Throughput

### Measured — M5 Pro (48 GB), MTLIO, 250-token steady windows

| cap | pool | coverage | hit rate | off-pool MB/tok | t/s |
|---|---|---|---|---|---|
| 2000 | 3.5 GB | 20% | 74.1% | 147 | 32.4 |
| **5000** | **8.8 GB** | **49%** | **92.3%** | **52** | **37.0 / 36.5 / 37.4** |
| 9000 | 15.9 GB | 88% | 91.0% | 51 | 31.3 |

Three things worth reading off that table.

**Hit rate saturates early.** 49% coverage already yields 92%; going to 88%
coverage buys 0.2pp. The cap curve is flat past ~5000, so that is the default.

**Bigger is worse past the knee.** cap 9000 is *slower* at the same hit rate — the
pool plus resident set plus transients start pressuring RAM, and the slot buffers
themselves begin to page. More cache is not monotonically better.

**The router is genuinely peaky.** 74% hits at only 20% coverage. This is the
property that makes the whole approach work, and it is a property of the model,
so it should transfer to other machines even though the timings will not.

### These numbers will not transfer to a 16 GB machine

On the 48 GB test machine, `RecordReader.resident_frac` measured **56.6% of the
18.1 GB store resident in the page cache** — about 10.2 GB of free extra caching
*on top of* the 8.8 GB wired pool. So most of that residual 52 MB/token was served
from RAM, not from the SSD.

A 16 GB machine has no such slack: after macOS (~3.5 GB), the 1.4 GB resident set
and an 8.8 GB pool, there is essentially nothing left for page cache, and the
residual really does come off the SSD. Measure on your own target; do not quote
the table above for it.

### Projection — 16 GB M1 Pro

Carrying across the two transferable quantities (92% hit rate, 52 MB/token
residual) and paying for them at real SSD speed:

- compute base ≈ 24 ms on M5 Pro → ~33–38 ms on M1 Pro (200 vs 307 GB/s, slower GPU)
- 52 MB at ~2.5–3.0 GB/s effective → ~17–21 ms
- **≈ 17–19 t/s**, and somewhat less if RAM pressure forces cap below 5000

Cold-record SSD throughput is the number to check first on any new machine:
`qmoe.repack bench` measured **5.3 GB/s QD1 F_NOCACHE** here, well under the
13.5 GB/s the same drive gives for the parent engine's 13.4 MB records. The small
record has a real cost; batched MTLIO recovers much of it.

### Regime

Unlike the parent engine (65% IO-bound), this is roughly compute/IO balanced —
visible in the table, where cutting miss bytes by 2.8× from cap 2000 to 5000 buys
only 14% throughput. So cap tuning saturates early and
**speculative decoding is the top remaining lever**; there is an
`mlx-community/Qwen3.6-35B-A3B-MTP-4bit` drafter built for exactly this.

## Correctness

```bash
python -m gates.run_gates
```

Builds a real (tiny) `qwen3_5_moe` checkpoint, quantises it through the loader's
own predicate, repacks it and asserts:

| Gate | Assertion |
|---|---|
| repack byte-identity | store bytes == checkpoint tensor bytes |
| store round-trip | `RecordReader` output == checkpoint tensors |
| streamed == resident | logits **bit-equal** to the fully resident model |
| pooled, thrashing == resident | bit-equal with `cap` far below the working set |
| warm pool hits == resident | bit-equal on the zero-copy hit path |
| pool byte-identity | slot contents == the record they claim to hold |
| undersized cap raises | fails loudly instead of corrupting silently |
| transport parity | MTLIO and pread arms agree bit-for-bit |

"Bit-equal", not "close". Streaming should be an implementation detail of where
weights live, never a numerical approximation — an engine that is merely
approximately right degrades in ways no benchmark will show you.

**Why it can be bit-exact:** the experts a call touches are gathered into a
mini-stack (or referenced in their pool slots) and the routing indices relabelled
into it. The relabelling comes from `np.unique`, whose output is ascending, so
old-id → new-id is strictly monotonic. `_gather_sort` sorts by index, and a
monotonic relabelling preserves that permutation exactly — identical operand
order, identical arithmetic.

## Safety invariants

Streaming file bytes into live Metal buffers at GB/s races the driver's wire
accounting. The defences here are carried over whole from the parent project,
where they were arrived at the hard way:

- `_INFLIGHT` registry so `quiesce()` can join **every** outstanding load on
  teardown or SIGTERM, before any buffer is reused
- per-slot `_pending` map, so eviction joins a slot's writer before handing it out
- `token_boundary()` sweeps once the stream has drained
- `quiesce_all()` on atexit and on SIGTERM/SIGINT before any hard exit

If you embed this in a server, wire `quiesce_all()` into your shutdown path
before `os._exit`.

## Next steps

1. Measure on the 16 GB target: `qmoe.repack bench` first for the cold SSD
   number, then a `--cap` sweep around 4000–5000.
2. MTP speculative decoding — the top lever in this regime.
3. An OpenAI-compatible server.
4. Layer-major prefill. Prefill is compute-dominated, so it will be the felt cost
   on an M1 Pro far more than on the machine these numbers came from.

## Layout

```
qmoe/record.py    packed per-layer expert store + manifest contract
qmoe/pool.py      wired slot-pool LRU, MTLIO/pread transport, guard stack
qmoe/switch.py    StreamingSwitchGLU — bit-exact drop-in for mlx-lm's SwitchGLU
qmoe/loader.py    build the model with experts left out
qmoe/repack.py    pack / verify / bench the record store
qmoe/generate.py  CLI
gates/            synthetic checkpoint + correctness gates
```
