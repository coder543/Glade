"""Locate intermediate overflows against FP32 on saved split-editor states."""
import argparse
from pathlib import Path
import numpy as np
import torch

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from ane import EditorLayer
from common import load_editor_layers, psnr


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--hidden", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--layers", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(4)
    hidden = torch.from_numpy(np.load(args.hidden)).float()
    length = hidden.shape[-1]
    angle = torch.arange(length)[None, :] * (10000 ** (-2 * (torch.arange(128) % 64) / 128))[:, None]
    cos, sin = angle.cos()[None, :, None, :], angle.sin()[None, :, None, :]
    mask = torch.zeros(1, length, 1, length)
    for i in range(args.layers):
        sources, _ = load_editor_layers(args.checkpoint, i, i + 1)
        layer = EditorLayer(sources[0]).eval()
        layer.down.register_forward_pre_hook(lambda _, values: print("MLP product maximum", values[0].abs().max().item(), flush=True))
        expected = layer(hidden, cos, sin, mask).numpy()
        actual = np.load(args.outputs / f"editor_layer_{i + 1}.npy")
        print("Layer", i, "PSNR", psnr(actual, expected), "expected max", np.abs(expected).max(),
              "actual max", np.abs(actual).max(), "nonfinite", np.sum(~np.isfinite(actual)), flush=True)
        if not np.isfinite(actual).all():
            break
        hidden = torch.from_numpy(actual).float()


if __name__ == "__main__":
    main()
