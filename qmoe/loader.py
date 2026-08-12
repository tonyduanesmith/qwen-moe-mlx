"""Build the model with its routed experts left out.

The whole trick: quantise the module tree as normal, but never load or evaluate
the `switch_mlp` tensors. MLX keeps them as unevaluated lazy graphs, costing
nothing, and `install_streaming` then replaces the modules outright — so the
resident set is *everything but the experts* (~1.3 GB for Qwen3.6-35B-A3B at
4-bit, against 18.1 GB of experts that live on disk).

The vision tower of a multimodal checkpoint is dropped for free: mlx-lm's own
`sanitize` discards `vision_tower.*` / `model.visual.*`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

EXPERT_MARK = ".switch_mlp."


def _set_limits():
    mx.set_cache_limit(int(os.environ.get("QMOE_CACHE_GB", "2")) << 30)
    if (v := os.environ.get("QMOE_MEMLIMIT_GB")):
        mx.set_memory_limit(int(v) << 30)
    if (v := os.environ.get("QMOE_WIRED_GB")):
        try:
            mx.set_wired_limit(int(v) << 30)
        except Exception as e:  # noqa: BLE001
            print(f"set_wired_limit unavailable: {e}", flush=True)


def _quant_predicate(qcfg: dict, model):
    """Per-module quantisation parameters.

    The checkpoint's own `quantization` map wins where it names a path — it
    describes the bytes actually on disk. Where it is silent we defer to the
    architecture's `quant_predicate` (mlx-lm ships one for Qwen3.5/3.6, which
    puts the router gates at 8-bit), and only then to the global default.
    """
    arch = getattr(getattr(model, "language_model", model), "quant_predicate", None)

    def predicate(path: str, mod):
        if not hasattr(mod, "to_quantized"):
            return False
        for cand in (path, f"language_model.{path}",
                     path.replace("language_model.", "", 1)):
            if cand in qcfg:
                v = qcfg[cand]
                if v is False:
                    return False
                return v if isinstance(v, dict) else True
        if arch is not None:
            return arch(path, mod)
        return True

    return predicate


def build(ckpt: str | Path, *, skip_experts: bool = True, num_layers: int | None = None,
          verbose: bool = True):
    """-> (model, tokenizer, args). Install streaming before any forward pass
    when skip_experts=True: the expert graphs are unevaluated placeholders."""
    from mlx_lm.utils import load_tokenizer
    from mlx_lm.models import qwen3_5_moe

    ckpt = Path(ckpt)
    _set_limits()

    cfg = json.loads((ckpt / "config.json").read_text())
    if num_layers is not None:  # truncated dev slice
        cfg = dict(cfg)
        tc = dict(cfg.get("text_config", cfg))
        tc["num_hidden_layers"] = num_layers
        if "text_config" in cfg:
            cfg["text_config"] = tc
        else:
            cfg = tc
    qcfg = cfg.get("quantization", {})

    args = qwen3_5_moe.ModelArgs.from_dict(cfg)
    model = qwen3_5_moe.Model(args)
    n_layers = model.language_model.args.num_hidden_layers

    t0 = time.monotonic()
    idx = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]

    def wanted(k: str) -> bool:
        if k.startswith("vision_tower") or k.startswith("model.visual"):
            return False
        if skip_experts and EXPERT_MARK in k:
            return False
        if num_layers is not None and ".layers." in k:
            try:
                return int(k.split(".layers.")[1].split(".")[0]) < n_layers
            except (IndexError, ValueError):
                return True
        return True

    weights = {}
    for shard in sorted({idx[k] for k in idx if wanted(k)}):
        weights |= {k: v for k, v in mx.load(str(ckpt / shard)).items() if wanted(k)}
    weights = model.sanitize(weights)

    if qcfg:
        nn.quantize(model,
                    group_size=int(qcfg.get("group_size", 64)),
                    bits=int(qcfg.get("bits", 4)),
                    mode=qcfg.get("mode", "affine"),
                    class_predicate=_quant_predicate(qcfg, model))
    model.load_weights(list(weights.items()), strict=False)

    params = [v for k, v in tree_flatten(model.parameters())
              if not (skip_experts and EXPERT_MARK in k)]
    mx.eval(params)
    model.eval()

    if verbose:
        gb = sum(v.nbytes for v in params) / 1e9
        print(f"model: {n_layers} layers, {gb:.2f} GB resident"
              f"{' (experts streaming)' if skip_experts else ''}, "
              f"loaded in {time.monotonic()-t0:.1f}s", flush=True)

    # Synthetic gate checkpoints carry weights but no tokenizer; that is a
    # legitimate state, not an error, so don't make it fatal.
    has_tok = any((ckpt / f).exists()
                  for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json"))
    tokenizer = load_tokenizer(ckpt) if has_tok else None
    return model, tokenizer, args
