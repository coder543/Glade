"""Classify checkpoint tensors using the original meta-device module registries."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys


def headers(directory):
    result = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 64 * 1024 * 1024:
                raise ValueError(f"Invalid header: {path}")
            result.update({k: v for k, v in json.loads(stream.read(length)).items()
                           if k != "__metadata__"})
    if not result:
        raise ValueError(f"No checkpoint headers in {directory}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tiny-checkpoint", type=Path, required=True)
    parser.add_argument("--dense-config", type=Path, required=True)
    parser.add_argument("--dense-header", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    from accelerate import init_empty_weights
    from ming_tiny.task_protocol import configure_release_environment
    configure_release_environment()
    from ming_tiny.configuration_lingv3_tts import LingV3TTSConfig
    from ming_tiny.modeling_lingv3_tts import LingV3TTSForConditionalGeneration
    from configuration_bailingmm import BailingMMConfig
    from modeling_bailingmm import BailingMMNativeForConditionalGeneration

    cases = [
        ("tiny", args.tiny_checkpoint / "config.json", headers(args.tiny_checkpoint),
         LingV3TTSConfig, LingV3TTSForConditionalGeneration),
        ("dense", args.dense_config, json.loads(args.dense_header.read_text()),
         BailingMMConfig, BailingMMNativeForConditionalGeneration),
    ]
    output = {}
    for label, config, tensors, configuration_type, model_type in cases:
        with init_empty_weights(include_buffers=True):
            model = model_type(configuration_type(**json.loads(config.read_text())))
        parameters = dict(model.named_parameters(remove_duplicate=False))
        buffers = dict(model.named_buffers(remove_duplicate=False))
        learned, registered_buffers, components = {}, {}, {}
        for name, tensor in tensors.items():
            if name == "__metadata__":
                continue
            shape = tensor["shape"]
            count = math.prod(shape)
            if name in parameters:
                assert list(parameters[name].shape) == shape
                learned[name] = count
                parts = name.split(".")
                group = ".".join(parts[:2]) if parts[0] == "audio" else parts[0]
                components[group] = components.get(group, 0) + count
            elif name in buffers:
                assert list(buffers[name].shape) == shape
                registered_buffers[name] = count
            else:
                raise ValueError(f"{label}: unclassified checkpoint tensor {name}")
        output[label] = dict(
            method="Original named_parameters/remove_duplicate=False and named_buffers/remove_duplicate=False; count only physical checkpoint keys.",
            total=sum(learned.values()), components=components,
            registered_checkpoint_buffers=registered_buffers,
            physical_elements=sum(learned.values()) + sum(registered_buffers.values()),
            source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        )
        del model
        print(label, json.dumps(output[label]), flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
