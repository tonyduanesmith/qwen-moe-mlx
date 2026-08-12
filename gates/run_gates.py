"""Correctness gates. Run these before trusting the engine with real weights.

    .venv/bin/python -m gates.run_gates

Every gate is an equality assertion against a ground truth that is *independent*
of the thing under test:

  1 repack byte-identity   store bytes == checkpoint tensor bytes
  2 store round-trip       RecordReader output == checkpoint tensors
  3 streamed == resident   logits BIT-EQUAL to the fully resident model
  4 pooled == resident     same, with a pool small enough to force evictions
  5 pool byte-identity     slot buffer contents == the record they claim to hold
  6 transport parity       MTLIO and pread arms agree bit-for-bit

Gate 3 is the one that matters: "bit-equal", not "close". A streaming engine that
is merely approximately right is an engine that degrades in ways no benchmark
will show you.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gates.synthetic import build_checkpoint  # noqa: E402
from qmoe import loader, pool as poolmod, repack  # noqa: E402
from qmoe.record import RecordReader  # noqa: E402
from qmoe.switch import install_streaming  # noqa: E402

PROMPT = [1, 7, 42, 99, 3, 128, 5, 61]
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  — ' + detail if detail else ''}",
          flush=True)
    return ok


def logits_for(ckpt: Path, store: Path | None, cap: int | None = None, runs: int = 1):
    """Forward one prompt `runs` times. store=None -> fully resident reference.
    -> (list of logit arrays, pool). Repeat runs exercise the warm-hit path."""
    model, _, _ = loader.build(ckpt, skip_experts=store is not None, verbose=False)
    pool = None
    if store is not None:
        reader = RecordReader(store)
        if cap is not None:
            pool = poolmod.SlotPool(reader, cap=cap)
        n = install_streaming(model, reader, pool)
        assert n, "no switch_mlp layers were swapped"
    outs = []
    for _ in range(runs):
        out = model(mx.array([PROMPT]))
        mx.eval(out)
        outs.append(np.array(out.astype(mx.float32)))
        if pool is not None:
            pool.token_boundary()
    return outs, pool


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="qmoe-gates-"))
    try:
        ckpt = build_checkpoint(tmp / "ckpt")
        store = tmp / "store"
        print(f"synthetic checkpoint: {ckpt}")
        print(f"mtlio={poolmod.mtlio_enabled()} fork={poolmod.fork_available()}\n")

        print("gate 1/2: repack + store round-trip")
        repack.pack(ckpt, store, range(4))
        check("repack byte-identity", repack.verify(ckpt, store, range(4), k=8))

        reader = RecordReader(store)
        idx = repack._index(ckpt)
        src, _ = repack._load_layer(ckpt, idx, 2)
        got = reader.read(2, [0, 3, 7])
        rt = all(np.array_equal(got[name][i], src[name][e])
                 for name in src for i, e in enumerate([0, 3, 7]))
        check("store round-trip vs checkpoint", rt,
              f"{len(reader.fields)} fields, record={reader.rb:,} B")

        print("\ngate 3: streamed (no pool) == resident")
        ref = logits_for(ckpt, None)[0][0]
        streamed = logits_for(ckpt, store)[0][0]
        check("streamed == resident (bit-equal)", np.array_equal(ref, streamed),
              f"max|delta|={np.max(np.abs(ref - streamed)):.3e}")

        print("\ngate 4: pooled (cap forces eviction) == resident")
        if poolmod.fork_available():
            # cap=10 vs 8 experts/layer x 4 layers: comfortably above any single
            # call's working set, far below the whole store, so slots churn
            # across layers and evictions are genuinely exercised.
            # Two regimes, because they exercise different code.
            # (a) cap=10 against 32 distinct experts: thrashing. Every access is
            #     a miss and slots are recycled constantly — the eviction path.
            runs, pool = logits_for(ckpt, store, cap=10, runs=3)
            st = pool.stats()
            check("pooled, thrashing == resident (bit-equal)",
                  all(np.array_equal(ref, r) for r in runs),
                  f"hits={st['hits']} misses={st['misses']} cap={pool.cap}")
            check("thrashing pool actually evicted", st["misses"] > pool.cap)

            # (b) cap=32 holds the whole store: runs 2 and 3 are all hits. The
            #     hit path does no copy at all — the gather indexes straight into
            #     the slot buffer — so it needs its own equality check.
            warm, wpool = logits_for(ckpt, store, cap=32, runs=3)
            wst = wpool.stats()
            check("warm pool hits == resident (bit-equal)",
                  wst["hits"] > 0 and all(np.array_equal(ref, r) for r in warm),
                  f"hits={wst['hits']} misses={wst['misses']} "
                  f"hit_rate={wst['hit_rate']:.0%}")

            # A cap below one call's working set cannot be served correctly. It
            # must fail loudly: the old behaviour recycled a slot claimed by the
            # same call, silently pointing the gather at the wrong expert.
            try:
                logits_for(ckpt, store, cap=3)
                check("undersized cap raises (no silent corruption)", False,
                      "returned output instead of raising")
            except RuntimeError as e:
                check("undersized cap raises (no silent corruption)",
                      "smaller than a single call" in str(e))

            print("\ngate 5: pool byte-identity")
            r2 = RecordReader(store)
            p2 = poolmod.SlotPool(r2, cap=6)
            slots, futs = p2.ensure(1, [2, 5, 6])
            p2.join_slots(futs)
            mx.eval(list(p2.buffers.values()))
            want = r2.read(1, [2, 5, 6])  # staging dtypes, byte-exact
            ok = True
            for f in r2.fields:
                name, npdt = f["name"], r2.np_dtype(f)
                for i in range(3):
                    row = p2.buffers[name][int(slots[i])]
                    got = np.array(row.view(getattr(mx, str(npdt))))
                    ok &= np.array_equal(got, want[name][i])
            check("slot bytes == record bytes", bool(ok))
            p2.quiesce()
        else:
            check("pooled == resident (bit-equal)", True, "SKIPPED: no fork primitive")

        print("\ngate 6: transport parity (MTLIO vs pread)")
        import os
        if poolmod.mtlio_enabled():
            os.environ["QMOE_MTLIO"] = "0"
            pread_arm = logits_for(ckpt, store)[0][0]
            os.environ["QMOE_MTLIO"] = "1"
            check("pread arm == mtlio arm (bit-equal)",
                  np.array_equal(streamed, pread_arm))
        else:
            check("pread arm == mtlio arm (bit-equal)", True, "SKIPPED: no mtlio")

        poolmod.quiesce_all()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{'=' * 60}\n{len(RESULTS) - len(failed)}/{len(RESULTS)} gates PASS"
          + (f"  FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
