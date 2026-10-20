"""Tiny's changed audio graphs, reusing the dense model's shared DiT operations."""

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MingTTS"))
from graphs import AudioAggregator, DiTBlock, FlowVelocity, RMSNorm, projection


class TinyFlowVelocity(FlowVelocity):
    """Raw conditional/unconditional velocities; Tiny guidance is applied by Swift."""

    def __init__(self, state, reduction_channels=0, normalization="scaled-fp16"):
        nn.Module.__init__(self)
        prefix = "flowloss.cfm.model."
        self.input = projection(state, prefix + "x_embedder", reduction_channels)
        self.condition = projection(state, prefix + "c_embedder.cond_embedder", reduction_channels)
        self.blocks = nn.ModuleList(
            DiTBlock(state, prefix + f"blocks.{index}.",
                     state[prefix + "rotary_embed.inv_freq"], 3,
                     reduction_channels, normalization)
            for index in range(16)
        )
        self.norm = RMSNorm(state[prefix + "final_layer.norm_final.weight"],
                            statistics_precision=normalization)
        self.output = projection(state, prefix + "final_layer.linear", reduction_channels)


def read_weights(checkpoint, prefixes):
    """Load only selected tensors, never materializing the language checkpoint."""
    import json
    from safetensors import safe_open
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {}
    for name, shard in index.items():
        if any(name.startswith(prefix) for prefix in prefixes):
            selected.setdefault(shard, []).append(name)
    state = {}
    for shard, names in selected.items():
        with safe_open(str(checkpoint / shard), framework="pt") as handle:
            for name in names:
                state[name] = handle.get_tensor(name).float()
    return state
