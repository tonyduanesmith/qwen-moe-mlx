"""Build a tiny, real Qwen3.5/3.6-MoE checkpoint for the correctness gates.

Not a mock: it is the actual `qwen3_5_moe` graph, actually quantised by
`nn.quantize`, actually written out as safetensors with a config and a weight
index. It is only *small* — 4 layers (which still covers 3 linear-attention
layers plus one full-attention layer, the architecture's repeating unit), 8
experts, hidden 128.

That matters because it makes the gates runnable in seconds with no download,
so streaming can be proven bit-equal to resident before anyone spends 20 GB and
an hour of repacking on the real weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

TEXT_CONFIG = {
    "model_type": "qwen3_5_moe",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 4,          # 3 linear-attn + 1 full-attn
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 512,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
    "full_attention_interval": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": True,
    "rope_parameters": {"type": "default", "rope_theta": 100000.0,
                        "partial_rotary_factor": 0.25},
}

QUANT = {"group_size": 64, "bits": 4, "mode": "affine"}


def build_checkpoint(out: str | Path, seed: int = 0) -> Path:
    """Write a quantised synthetic checkpoint to `out`. -> the path."""
    from mlx_lm.models import qwen3_5_moe

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)

    cfg = {"model_type": "qwen3_5_moe", "text_config": dict(TEXT_CONFIG)}
    args = qwen3_5_moe.ModelArgs.from_dict(cfg)
    model = qwen3_5_moe.Model(args)
    # Match real checkpoints: bf16 params mean bf16 quantisation scales/biases,
    # which numpy cannot represent. Leaving this at the float32 default let the
    # whole suite pass while the real weights failed to repack at all.
    model.set_dtype(mx.bfloat16)

    # Real random weights, then quantise through the *loader's own* predicate, so
    # the gate exercises the exact path that will read the real checkpoint rather
    # than a lookalike. (The bare arch predicate says "yes" to Conv1d, which has
    # no to_quantized; the loader's wrapper is what filters it.)
    from qmoe.loader import _quant_predicate
    nn.quantize(model, group_size=QUANT["group_size"], bits=QUANT["bits"],
                mode=QUANT["mode"],
                class_predicate=_quant_predicate(dict(QUANT), model))
    weights = dict(tree_flatten(model.parameters()))
    mx.eval(list(weights.values()))

    mx.save_safetensors(str(out / "model.safetensors"), weights)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.nbytes for v in weights.values())},
         "weight_map": {k: "model.safetensors" for k in weights}}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg | {"quantization": dict(QUANT)},
                                                indent=1))
    return out


if __name__ == "__main__":
    import sys
    p = build_checkpoint(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qmoe-synth")
    print(f"synthetic checkpoint -> {p}")
