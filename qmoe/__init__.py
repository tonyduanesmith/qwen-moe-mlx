"""qmoe — stream a sparse-MoE model's experts off SSD under MLX.

The engine is four pieces:

    record.RecordReader   the packed per-layer expert store and its manifest
    pool.SlotPool         a wired LRU of expert records + the MTLIO/pread transport
    switch.StreamingSwitchGLU   a bit-exact drop-in for mlx-lm's SwitchGLU
    loader.build          builds the model with the experts left out

Nothing here is Qwen-specific except `loader`; the store, pool and gather path
are driven entirely by `manifest.json`.
"""

from .record import RecordReader
from .pool import SlotPool, mtlio_enabled, fork_available, quiesce_all
from .switch import StreamingSwitchGLU, install_streaming

__all__ = ["RecordReader", "SlotPool", "StreamingSwitchGLU", "install_streaming",
           "mtlio_enabled", "fork_available", "quiesce_all"]
