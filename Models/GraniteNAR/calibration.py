"""Representative per-stage inputs from disjoint, pinned reference fixtures."""
import json

import numpy as np
import torch


def bc1s(value):
    return torch.from_numpy(np.ascontiguousarray(value.transpose(0, 2, 1)[:, :, None, :]))


def stage_inputs(name, template, directories):
    for directory in directories:
        info = json.loads((directory / "reference.json").read_text())
        inputs = {k: v.clone().float() for k, v in template.items()}
        if name == "encoder":
            values = bc1s(np.load(directory / "features.npy"))
            capacity, frames = inputs["features"].shape[-1], values.shape[-1]
            if frames > capacity:
                raise ValueError(f"Calibration fixture {directory} exceeds encoder capacity")
            inputs["features"][..., :frames] = values
            inputs["valid"] = (torch.arange(capacity) < frames).float().reshape(1, 1, 1, -1)
            inputs["attention_mask"] = ((1 - inputs["valid"].reshape(-1, 200, 1, 1)) * -40000).expand(-1, -1, 1, 200).contiguous()
        elif name == "projector":
            values = bc1s(np.load(directory / "encoder_multi.npy"))
            inputs["multi"][..., :values.shape[-1]] = values
            inputs["valid"][..., values.shape[-1]:] = 0
        elif name in ("ctc_head", "editor_head"):
            if name == "ctc_head":
                hidden = bc1s(np.load(directory / "encoder_pooled.npy"))
            else:
                hidden = bc1s(np.load(directory / "editor_40.npy")[:, info["audio_positions"]:])
            for start in range(0, hidden.shape[-1], inputs["hidden"].shape[-1]):
                part = hidden[..., start:start + inputs["hidden"].shape[-1]]
                padded = torch.zeros_like(inputs["hidden"])
                padded[..., :part.shape[-1]] = part
                yield dict(hidden=padded)
            continue
        else:
            start = int(name.removeprefix("editor_"))
            values = bc1s(np.load(directory / ("editor_input.npy" if start == 0 else f"editor_{start}.npy")))
            length, capacity = values.shape[-1], inputs["hidden"].shape[-1]
            if length > capacity:
                raise ValueError(f"Calibration fixture {directory} exceeds editor capacity")
            inputs["hidden"][..., :length] = values
            phase = torch.arange(capacity)[None, :] / (10000 ** (torch.arange(0, 128, 2)[:, None] / 128))
            phase = phase.repeat(2, 1)[None, :, None, :]
            inputs["cos"], inputs["sin"] = phase.cos(), phase.sin()
            inputs["mask"][:, length:] = -40000
        yield inputs
