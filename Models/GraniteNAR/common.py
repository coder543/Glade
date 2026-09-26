"""Pinned Granite NAR checkpoint access and reference utilities.

Run with the Python environment from Apple's coreai-models checkout. Downloads
and generated assets are deliberately outside the repository.
"""
from pathlib import Path
import importlib
import json

import numpy as np
import torch
from safetensors import safe_open
from transformers.dynamic_module_utils import get_class_from_dynamic_module

REPOSITORY = "ibm-granite/granite-speech-4.1-2b-nar"
REVISION = "a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2"


def source_types(checkpoint):
    cls = get_class_from_dynamic_module(
        "modeling_granite_speech_nar.GraniteSpeechNarForASR", str(checkpoint)
    )
    return importlib.import_module(cls.__module__), cls.config_class.from_pretrained(checkpoint)


def load_source(checkpoint, component, dtype=torch.float32):
    """Load only one component, without allocating another full checkpoint."""
    mod, config = source_types(checkpoint)
    config.text_config._attn_implementation = "eager"
    with torch.device("meta"):
        if component == "encoder":
            model = mod.GraniteSpeechNarCTCEncoder(config.encoder_config)
        elif component == "projector":
            model = mod.GraniteSpeechNarProjector(config.projector_config)
        elif component == "language_model.model":
            model = mod.GraniteSpeechNarModel(config.text_config)
        else:
            raise ValueError(component)
    prefix = component + "."
    with safe_open(str(Path(checkpoint) / "model.safetensors"), framework="pt") as f:
        state = {k[len(prefix):]: f.get_tensor(k).to(dtype) for k in f.keys() if k.startswith(prefix)}
    model.load_state_dict(state, assign=True, strict=True)
    # Rotary frequencies are non-persistent buffers, so initialize them outside meta.
    if component == "language_model.model":
        model.rotary_emb = mod.GraniteSpeechNarRotaryEmbedding(config.text_config)
    return model.eval(), config


def collapse(ids, blank=100257):
    previous = None
    result = []
    for token in ids:
        token = int(token)
        if token != previous and token != blank:
            result.append(token)
        previous = token
    return result


def load_editor_layers(checkpoint, start, end, dtype=torch.float32):
    mod, config = source_types(checkpoint)
    config.text_config._attn_implementation = "eager"
    layers = []
    with safe_open(str(Path(checkpoint) / "model.safetensors"), framework="pt") as f:
        for i in range(start, end):
            with torch.device("meta"):
                layer = mod.GraniteSpeechNarDecoderLayer(config.text_config, i)
            prefix = f"language_model.model.layers.{i}."
            state = {k[len(prefix):]: f.get_tensor(k).to(dtype) for k in f.keys() if k.startswith(prefix)}
            layer.load_state_dict(state, assign=True, strict=True)
            layers.append(layer.eval())
    return layers, config


def edit_slots(ids, blank=100257, minimum=8):
    slots = np.full(max(2 * len(ids) + 1, minimum), blank, dtype=np.int32)
    slots[1:2 * len(ids):2] = ids
    return slots


def psnr(actual, expected):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    error = np.mean((a - b) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(np.max(b * b) / error))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")
