"""Wired slot-pool LRU over expert records, plus the transport that fills it.

Two hard-won invariants from the engine this is derived from, carried whole
rather than piecemeal — they are the difference between a fast engine and a
driver panic:

1. **Slot writes must be in-place.** `buffers[slot] = x` in stock MLX is a
   functional scatter that rebuilds the entire pool buffer graph per assignment.
   Measured on the parent engine: 0.10 t/s. The pool therefore writes through raw
   byte views obtained from `_unsafe_writable_ptr()`, which needs an MLX build
   carrying that primitive. Without it, `SlotPool` refuses to construct and the
   caller falls back to the pool-free path (correct, just slower).

2. **Nothing may still be landing in a buffer that is about to be reused.** File
   bytes streaming into live Metal buffers at GB/s raced the driver's wire
   accounting repeatedly on the parent project. The defences: an `_INFLIGHT`
   registry so `quiesce()` can enumerate and join *every* outstanding load on
   teardown/SIGTERM; a per-slot `_pending` map so eviction joins a slot's writer
   before handing the slot out; and `token_boundary()` sweeps once the stream has
   drained. `quiesce()` is registered atexit and should also be wired to your
   signal handler before any hard exit.
"""

from __future__ import annotations

import atexit
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import ctypes
import mlx.core as mx
import numpy as np

from .record import RecordReader

_HAS_MTLIO = hasattr(mx, "mtlio")


def mtlio_enabled() -> bool:
    """Apple's sanctioned file->GPU DMA. Default ON where available: one IO
    command buffer per miss batch lands record fields straight in the wired slot
    rows, with no pread and no numpy staging copy. Measured +34-51% decode over
    the threaded-pread path on the parent engine. QMOE_MTLIO=0 rolls back."""
    return _HAS_MTLIO and os.environ.get("QMOE_MTLIO", "1") not in ("0", "", "off")


def fork_available() -> bool:
    """Does this MLX build expose the in-place write primitive the pool needs?"""
    try:
        a = mx.zeros((2, 2), dtype=mx.uint8)
        mx.eval(a)
        return hasattr(a, "_unsafe_writable_ptr")
    except Exception:  # noqa: BLE001
        return False


# Global registry of loads in flight, across every pool and both transports.
_INFLIGHT: dict = {}
_INFLIGHT_LK = threading.Lock()


def _track(pending, refs):
    with _INFLIGHT_LK:
        _INFLIGHT[pending] = refs
    return pending


def _release(pending):
    with _INFLIGHT_LK:
        _INFLIGHT.pop(pending, None)


def _join(pending):
    """Wait a pending load: a Future (pread pool) or an MTLIO wait token."""
    if hasattr(pending, "result"):
        pending.result()
    else:
        mx.mtlio.wait(pending)
    _release(pending)


def _is_done(pending) -> bool:
    done = pending.done() if hasattr(pending, "done") else mx.mtlio.done(pending)
    if done:
        _release(pending)
    return done


def quiesce_all():
    """Join every outstanding load process-wide. Idempotent, cheap when idle."""
    with _INFLIGHT_LK:
        pending = list(_INFLIGHT)
    for p in pending:
        try:
            _join(p)
        except Exception as e:  # noqa: BLE001 — a failed load must not break teardown
            print(f"[quiesce] pending load failed: {e}", flush=True)


class SlotPool:
    """Fixed device buffers + slot-remapped indices. A warm hit costs zero
    copies: the gather reads the slot row where the record already sits.

    gid = layer * n_experts + expert.
    """

    def __init__(self, reader: RecordReader, cap: int, read_workers: int = 12):
        if not fork_available():
            raise RuntimeError(
                "SlotPool needs an MLX build exposing _unsafe_writable_ptr "
                "(see README: 'Fast path requirements'). Run without a pool to "
                "use the correct-but-slower per-call gather path."
            )
        self.reader = reader
        self.cap = cap
        self.n_experts = reader.n_experts
        self.buffers = {f["name"]: mx.zeros((cap, *f["shape"]),
                                            dtype=getattr(mx, f["dtype"]))
                        for f in reader.fields}
        mx.eval(list(self.buffers.values()))

        # Raw byte views over the slot buffers: loads memcpy/DMA straight into
        # slot rows with no mx graph ops. See invariant 1 in the module docstring.
        self._views = {}
        for name, buf in self.buffers.items():
            ptr = buf._unsafe_writable_ptr()
            flat = np.ctypeslib.as_array(
                ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ubyte)), shape=(buf.nbytes,))
            self._views[name] = flat.reshape(cap, -1)
        self._field_meta = [(f["name"], f["offset"], f["nbytes"]) for f in reader.fields]

        self._exec = ThreadPoolExecutor(max_workers=read_workers)  # demand pread QD
        self._spec_exec = ThreadPoolExecutor(max_workers=4)  # never steals demand QD
        self._fidx: dict[int, object] = {}
        self._inuse: set[int] = set()   # slots handed out since the last boundary
        self._pending: dict[int, object] = {}  # slot -> in-flight writer
        self.slot_of: dict[int, int] = {}
        self.lru: OrderedDict[int, int] = OrderedDict()  # slot -> gid
        self.free = list(range(cap))
        self.hits = self.misses = 0
        self.forced_syncs = 0
        self.pf_submitted = self.pf_joined_hits = 0
        atexit.register(self.quiesce)

    @property
    def nbytes(self) -> int:
        return self.cap * self.reader.rb

    def stats(self) -> dict:
        tot = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / tot) if tot else 0.0,
                "forced_syncs": self.forced_syncs,
                "pf_submitted": self.pf_submitted, "pf_joined": self.pf_joined_hits}

    # -- transport ----------------------------------------------------------

    def _mtlio_fidx(self, layer: int):
        f = self._fidx.get(layer)
        if f is None:
            f = self._fidx[layer] = mx.mtlio.open(str(self.reader.path(layer)))
        return f

    def _specs(self, layer: int, targets):
        """MTLIO load specs for [(expert, slot), ...]: one
        (dst, dst_off, size, fidx, src_off) per record field, landing in place."""
        fidx = self._mtlio_fidx(layer)
        rb = self.reader.rb
        specs = []
        for e, s in targets:
            base = e * rb
            for name, off, nb in self._field_meta:
                specs.append((self.buffers[name], s * nb, nb, fidx, base + off))
        return specs

    def _load_one(self, layer: int, e: int, s: int):
        """Threaded-pread fallback: one contiguous read, then field memcpys."""
        raw = self.reader.read_raw(layer, e)
        for name, off, nb in self._field_meta:
            self._views[name][s] = np.frombuffer(raw, dtype=np.uint8,
                                                 count=nb, offset=off)

    # -- lifecycle ----------------------------------------------------------

    def token_boundary(self):
        """Call after each mx.eval at a token boundary: the stream is drained, so
        every slot becomes safely evictable again. Also sweeps finished writers
        out of _pending (one done() poll per outstanding load)."""
        self._inuse.clear()
        if self._pending:
            self._pending = {s: f for s, f in self._pending.items() if not _is_done(f)}

    def quiesce(self):
        """Join EVERY outstanding load before state teardown. See invariant 2."""
        quiesce_all()
        self._pending.clear()

    # -- residency ----------------------------------------------------------

    def _evict(self, spec: bool = False, protect: frozenset[int] = frozenset()):
        """Prefer slots not handed out this token — nothing pending references
        them past the last boundary drain. If only in-use slots remain: the
        demand path pops the oldest and reports was_forced=True so the caller
        drains first; the speculative path pops nothing.

        `protect` holds slots claimed by the *current* ensure() call. Those can
        never be recycled: two experts sharing one slot makes the relabelling
        point at the wrong weights, and the result is silently wrong output
        rather than an error. Returning None lets the caller raise instead.
        """
        for s in self.lru:
            if s not in self._inuse and s not in self._pending and s not in protect:
                gid = self.lru.pop(s)
                del self.slot_of[gid]
                return s, False
        if spec:
            return None, True
        for s in list(self.lru):  # oldest first
            if s in protect:
                continue
            gid = self.lru.pop(s)
            del self.slot_of[gid]
            f = self._pending.pop(s, None)
            if f is not None:
                _join(f)  # never hand out a slot whose writer is still landing
            return s, True
        return None, True  # cap is smaller than this single call's working set

    def prefetch(self, layer: int, expert_ids):
        """Speculative loads: allocate and submit, never block, never force-evict.
        A mispredict costs slot lifetime only."""
        targets = []
        for e in expert_ids:
            gid = layer * self.n_experts + int(e)
            if gid in self.slot_of:
                continue
            if self.free:
                s = self.free.pop()
            else:
                s, _ = self._evict(spec=True)
                if s is None:  # only in-use slots left — never drain for speculation
                    break
            self.slot_of[gid] = s
            self.lru[s] = gid
            targets.append((int(e), s))
        if not targets:
            return
        if mtlio_enabled():
            tok = _track(mx.mtlio.load_batch(self._specs(layer, targets)),
                         list(self.buffers.values()))
            for _, s in targets:
                self._pending[s] = tok  # wait is idempotent; slots share the token
        else:
            for e, s in targets:
                self._pending[s] = _track(
                    self._spec_exec.submit(self._load_one, layer, e, s), None)
        self.pf_submitted += len(targets)

    def ensure(self, layer: int, expert_ids):
        """-> (np slot indices aligned with expert_ids, futures to join)."""
        slots = np.empty(len(expert_ids), dtype=np.uint32)
        missing = []
        forced = False
        claimed: set[int] = set()  # slots this call owns; never recyclable here
        for i, e in enumerate(expert_ids):
            gid = layer * self.n_experts + int(e)
            s = self.slot_of.get(gid)
            if s is None:
                self.misses += 1
                if self.free:
                    s = self.free.pop()
                else:
                    s, was_forced = self._evict(protect=frozenset(claimed))
                    if s is None:
                        raise RuntimeError(
                            f"pool cap={self.cap} is smaller than a single call's "
                            f"working set ({len(expert_ids)} experts on layer {layer}). "
                            f"Raise cap to at least n_layers x experts_per_token "
                            f"({self.reader.n_layers} x top_k) to keep a whole token "
                            f"resident without forced eviction."
                        )
                    forced = forced or was_forced
                self.slot_of[gid] = s
                self.lru[s] = gid
                missing.append((int(e), s))
            else:
                self.hits += 1
                self.lru.move_to_end(s)
            slots[i] = s
            claimed.add(int(s))
            self._inuse.add(int(s))

        if missing and forced:
            # We must overwrite a slot a still-pending gather may reference.
            # With cap comfortably above the per-token working set this is rare.
            self.forced_syncs += 1
            mx.synchronize()

        new_writers: set[int] = set()
        futs = []
        if missing and mtlio_enabled():
            tok = _track(mx.mtlio.load_batch(self._specs(layer, missing)),
                         list(self.buffers.values()))
            futs.append(tok)
            for _, s in missing:
                self._pending[s] = tok  # eviction/exception paths see the writer
                new_writers.add(s)
        else:
            for e, s in missing:
                f = _track(self._exec.submit(self._load_one, layer, e, s), None)
                futs.append(f)
                self._pending[s] = f
                new_writers.add(s)

        for s in slots:  # adopt in-flight prefetches this call depends on
            si = int(s)
            if si in new_writers:
                continue
            f = self._pending.get(si)
            if f is not None:
                futs.append(f)
                self.pf_joined_hits += 1
        return slots, futs

    @staticmethod
    def join_slots(futs):
        """Per-slot join: the gather must never read a half-written slot.
        Polymorphic over Futures and MTLIO tokens; shared tokens are deduped."""
        seen = set()
        for f in futs:
            key = f if isinstance(f, int) else id(f)
            if key in seen:
                continue
            seen.add(key)
            _join(f)
