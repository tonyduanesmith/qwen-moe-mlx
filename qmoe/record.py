"""Packed expert-record store: the on-disk contract and its reader.

One file per MoE layer, `<store>/<L>.experts`, holding `n_experts` fixed-stride
records at `e * record_bytes`. A record is the C-order concatenation of every
quantised tensor belonging to that one expert, so a single contiguous pread (or
one MTLIO DMA) delivers a whole expert. The alternative — one read per tensor —
costs 9 reads per expert here and was measured to be materially slower on the
engine this derives from.

`manifest.json` is the whole contract; nothing downstream hardcodes a shape, a
record size, or a quantisation mode. That is what lets the same reader, pool and
gather path serve an affine-4bit Qwen store and an mxfp4 DeepSeek store without
branching.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

MANIFEST = "manifest.json"


class RecordReader:
    """Reads expert records out of the packed per-layer files."""

    F_RDADVISE = 44  # darwin: async cluster-read a range into the page cache

    def __init__(self, store: str | Path):
        self.store = Path(store)
        m = json.loads((self.store / MANIFEST).read_text())
        self.manifest = m
        self.rb: int = m["record_bytes"]
        self.n_experts: int = m["n_experts"]
        self.n_layers: int = m["n_layers"]
        self.fields: list[dict] = m["fields"]  # name/shape/dtype/offset/nbytes
        self.quant: dict = m["quant"]          # bits/group_size/mode
        self._fds: dict[int, int] = {}
        self._mmaps: dict[int, tuple[int, int]] = {}
        self._page = os.sysconf("SC_PAGESIZE")
        self._libc = ctypes.CDLL(None)

    # -- paths / handles ----------------------------------------------------

    def path(self, layer: int) -> Path:
        return self.store / f"{layer}.experts"

    def _fd(self, layer: int) -> int:
        if layer not in self._fds:
            self._fds[layer] = os.open(self.path(layer), os.O_RDONLY)
        return self._fds[layer]

    def close(self):
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    # -- reads --------------------------------------------------------------

    def read_raw(self, layer: int, e: int) -> bytes:
        """One contiguous record as bytes."""
        return os.pread(self._fd(layer), self.rb, int(e) * self.rb)

    @staticmethod
    def np_dtype(f: dict) -> np.dtype:
        """The numpy type a field is staged through. Falls back to `dtype` for
        manifests written before the split (mxfp4 stores, where every field is
        already a numpy-expressible integer type)."""
        return np.dtype(f.get("np_dtype", f["dtype"]))

    def read(self, layer: int, expert_ids) -> dict[str, np.ndarray]:
        """-> {field: np stacked [len(ids), *shape]} in expert_ids order.

        Arrays carry the *staging* dtype, which is byte-identical to but may not
        equal the MLX dtype (numpy has no bfloat16). Use `read_mx` when you need
        arrays the kernels can consume.
        """
        fd = self._fd(layer)
        out = {f["name"]: np.empty((len(expert_ids), *f["shape"]),
                                   dtype=self.np_dtype(f)) for f in self.fields}
        for i, e in enumerate(expert_ids):
            rec = os.pread(fd, self.rb, int(e) * self.rb)
            for f in self.fields:
                dt = self.np_dtype(f)
                a = np.frombuffer(rec, dtype=dt, count=f["nbytes"] // dt.itemsize,
                                  offset=f["offset"]).reshape(f["shape"])
                out[f["name"]][i] = a
        return out

    def read_mx(self, layer: int, expert_ids) -> dict:
        """-> {field: mx array [len(ids), *shape]} in the field's true dtype."""
        import mlx.core as mx
        out = {}
        recs = self.read(layer, expert_ids)
        for f in self.fields:
            a = mx.array(recs[f["name"]])
            target = getattr(mx, f["dtype"])
            out[f["name"]] = a if a.dtype == target else a.view(target)
        return out

    # -- page-cache instrumentation ----------------------------------------
    # Not on any hot path. A soft page-cache tier *behind* the wired pool was
    # measured on the parent engine and falsified (1% hit rate, -22% t/s): spare
    # RAM belongs in the pool's capacity, not a second tier. These stay because
    # they are the cheap way to answer "was that read served from RAM?".

    def _mm(self, layer: int) -> tuple[int, int]:
        """Read-only mapping per layer file via raw libc.mmap (python's mmap
        refuses to expose a read-only buffer's address). NEVER read through it —
        only mincore()d for residency, so it costs address space, not RSS."""
        mm = self._mmaps.get(layer)
        if mm is None:
            fd = self._fd(layer)
            size = os.fstat(fd).st_size
            self._libc.mmap.restype = ctypes.c_void_p
            self._libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                        ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_longlong]
            base = self._libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
            if base in (None, ctypes.c_void_p(-1).value):
                raise OSError("mmap failed")
            self._mmaps[layer] = mm = (size, base)
        return mm

    def resident_frac(self, layer: int, e: int) -> float:
        """Fraction of a record's pages resident in the unified buffer cache
        (~30us: one mincore syscall)."""
        _, base = self._mm(layer)
        start = (e * self.rb) // self._page * self._page
        end = -(-(e * self.rb + self.rb) // self._page) * self._page
        n = (end - start) // self._page
        vec = (ctypes.c_ubyte * n)()
        if self._libc.mincore(ctypes.c_void_p(base + start),
                              ctypes.c_size_t(end - start), vec) != 0:
            return 0.0
        return sum(v & 1 for v in vec) / n

    def advise(self, layer: int, e: int):
        """F_RDADVISE a record into the page cache: advisory, async, kernel
        scheduled. A hint must never become an error."""
        import fcntl
        import struct
        try:
            fcntl.fcntl(self._fd(layer), self.F_RDADVISE,
                        struct.pack("=qi", e * self.rb, self.rb))
        except OSError:
            pass
