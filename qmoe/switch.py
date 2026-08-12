"""StreamingSwitchGLU: a drop-in for mlx-lm's SwitchGLU that reads its experts
from the packed record store instead of holding them resident.

Bit-exactness argument (why this is a *drop-in*, not an approximation): the
experts a call actually touches are gathered into a mini-stack (or referenced in
their pool slots), and the routing indices are relabelled into that stack. The
relabelling is built from `np.unique`, which returns ascending ids, so the map
old-id -> new-id is strictly monotonic. `_gather_sort` sorts by index, and a
monotonic relabelling preserves that permutation exactly — so the sorted path
produces the identical operand order, and therefore identical arithmetic, as
stock SwitchGLU over resident weights. `gates/gate_equivalence.py` asserts this
rather than trusting it.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwiGLU, _gather_sort, _scatter_unsort

from . import pool as poolmod
from .record import RecordReader

# Route batches larger than this through the stateless mini-stack path even when
# a pool exists. Prefill touches ~every expert and would evict the whole
# decode-warmed pool for a single pass; the pool's contents must survive prompt
# ingestion.
POOL_MAX_BATCH = 64


class StreamingSwitchGLU(nn.Module):
    """Drop-in for SwitchGLU: gather_qmm over records read on demand."""

    def __init__(self, layer_idx: int, reader: RecordReader,
                 pool: "poolmod.SlotPool | None" = None, projs=("gate_proj", "up_proj", "down_proj")):
        super().__init__()
        self.layer_idx = layer_idx
        self.reader = reader
        self.pool = pool
        self.projs = projs
        q = reader.quant
        self.group_size, self.bits, self.mode = q["group_size"], q["bits"], q["mode"]
        self.has_biases = any(f["name"].endswith("_b") for f in reader.fields)
        # Layer-major prefill may install a preloaded full-expert stack here.
        # Stack row == expert id, so indices pass through with no relabelling and
        # no mx.eval(indices) CPU sync — the whole layer stays lazy.
        self.fixed = None
        self.activation = SwiGLU()

    def _triples(self, arrays):
        """-> [(w, s, b_or_None), ...] in self.projs order."""
        out = []
        for p in self.projs:
            b = arrays[f"{p}_b"] if self.has_biases else None
            out.append((arrays[f"{p}_w"], arrays[f"{p}_s"], b))
        return out

    def _apply(self, x, idx, do_sort, triples):
        (gw, gs, gb), (uw, us, ub), (dw, ds, db) = triples

        def qmm(xx, w, s, b):
            return mx.gather_qmm(xx, w, s, b, rhs_indices=idx, transpose=True,
                                 group_size=self.group_size, bits=self.bits,
                                 mode=self.mode, sorted_indices=do_sort)

        x_up = qmm(x, uw, us, ub)
        x_gate = qmm(x, gw, gs, gb)
        return qmm(self.activation(x_up, x_gate), dw, ds, db)

    def __call__(self, x, indices):
        # -- fixed full-layer stack (layer-major prefill): no remap, no sync ---
        if self.fixed is not None:
            ridx = indices
            x = mx.expand_dims(x, (-2, -3))
            do_sort = ridx.size >= 64
            idx, inv_order = ridx, None
            if do_sort:
                x, idx, inv_order = _gather_sort(x, ridx)
            x = self._apply(x, idx, do_sort, self._triples(self.fixed))
            if do_sort:
                x = _scatter_unsort(x, inv_order, ridx.shape)
            return x.squeeze(-2)

        mx.eval(indices)
        np_inds = np.array(indices)
        uniq = np.unique(np_inds)  # ascending -> the relabelling is monotonic
        remap = np.zeros(self.reader.n_experts, dtype=np.uint32)

        use_pool = self.pool is not None and np_inds.size <= POOL_MAX_BATCH
        if use_pool:
            slots, futs = self.pool.ensure(self.layer_idx, uniq)
            remap[uniq] = slots
            ridx = mx.array(remap[np_inds])
            self.pool.join_slots(futs)
            arrays = self.pool.buffers
        else:
            remap[uniq] = np.arange(len(uniq), dtype=np.uint32)
            ridx = mx.array(remap[np_inds])
            arrays = self._ministack(uniq)

        x = mx.expand_dims(x, (-2, -3))
        do_sort = ridx.size >= 64  # stock threshold; monotone remap => same permutation
        idx, inv_order = ridx, None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, ridx)
        x = self._apply(x, idx, do_sort, self._triples(arrays))
        if do_sort:
            x = _scatter_unsort(x, inv_order, ridx.shape)
        return x.squeeze(-2)

    def _ministack(self, uniq):
        """Gather `uniq`'s records into fresh transient buffers."""
        flds = self.reader.fields
        if poolmod.mtlio_enabled():
            # One IO command buffer DMAs the whole batch straight into the
            # destination buffers: no pread threads, no numpy staging, no
            # host->device copy. _track pins them for the DMA's lifetime and we
            # join before the gather ever references them.
            rb = self.reader.rb
            bufs = {f["name"]: mx.zeros((len(uniq), *f["shape"]),
                                        dtype=getattr(mx, f["dtype"])) for f in flds}
            mx.eval(list(bufs.values()))  # materialize destinations before the DMA
            fidx = mx.mtlio.open(str(self.reader.path(self.layer_idx)))
            specs = []
            for i, e in enumerate(uniq):
                base = int(e) * rb
                for f in flds:
                    specs.append((bufs[f["name"]], i * f["nbytes"], f["nbytes"],
                                  fidx, base + f["offset"]))
            poolmod._join(poolmod._track(mx.mtlio.load_batch(specs),
                                         list(bufs.values())))
            return bufs
        return self.reader.read_mx(self.layer_idx, uniq)


def install_streaming(model, reader: RecordReader, pool=None):
    """Replace every resident SwitchGLU with a streaming one.

    Handles the two seam names in the wild: `layer.mlp.switch_mlp` (Qwen) and
    `layer.ffn.switch_mlp` (DeepSeek). Returns the layer indices swapped.
    """
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = inner.layers
    swapped = []
    for i, layer in enumerate(layers):
        for attr in ("mlp", "ffn"):
            block = getattr(layer, attr, None)
            if block is not None and hasattr(block, "switch_mlp"):
                block.switch_mlp = StreamingSwitchGLU(i, reader, pool)
                swapped.append(i)
                break
    return swapped
