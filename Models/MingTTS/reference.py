"""Load the pinned Ming TTS source and emit deterministic component fixtures."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPOSITORY = "inclusionAI/Ming-3.0-tts-0.5B"
REVISION = "e5bd8da31ecf1b9276cdbdda821fa891068f1368"
SOURCE_REPOSITORY = "https://github.com/inclusionAI/Ming-3.0-tts"
SOURCE_REVISION = "e999c39fa676722aaa9ea29b5aa19a90525b271f"


def read_weights(checkpoint, prefixes):
    result = {}
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt") as handle:
        for name in handle.keys():
            if any(name.startswith(prefix) for prefix in prefixes):
                result[name] = handle.get_tensor(name).float()
    return result


def validate_source(source):
    """A mirror may omit .git; export requires its explicitly recorded revision."""
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
    else:
        revision = (source / "glade-source-revision.txt").read_text().strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Expected Ming source {SOURCE_REVISION}, found {revision}")


def install_source_path(source):
    validate_source(source)
    sys.path.insert(0, str(source))


def relative_rms(actual, expected):
    denominator = expected.float().square().mean().sqrt().clamp_min(1e-12)
    return float((actual.float() - expected.float()).square().mean().sqrt() / denominator)


def channels_first(value):
    return value.transpose(1, 2).unsqueeze(2)


def tokens_first(value):
    return value.squeeze(2).transpose(1, 2)


def write_fixture(directory, name, inputs, outputs):
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {**inputs, **outputs}
    save_file(
        {key: value.detach().cpu().contiguous() for key, value in arrays.items()},
        str(directory / (name + ".safetensors")),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--component", choices=("aggregator", "flow", "language", "codec", "encoder")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    install_source_path(args.source)
    from graphs import AudioAggregator, FlowVelocity, QwenGroup, flow_schedule, qwen_inputs, time_features

    config = json.loads((args.checkpoint / "config.json").read_text())
    components = [args.component] if args.component else ["aggregator", "flow", "language", "codec", "encoder"]
    rows = []
    for component in components:
        if component in ("aggregator", "flow"):
            from fm.dit import Aggregator, DiT

            prefix = "linear_proj_audio." if component == "aggregator" else "flowloss.cfm.model."
            state = read_weights(args.checkpoint, [prefix])
            if component == "aggregator":
                original = Aggregator(in_channels=64, llm_input_dim=896, **config["aggregator_config"]).eval()
                original.load_state_dict({key[len(prefix):]: value for key, value in state.items()})
                module = AudioAggregator(state).eval()
                latent = torch.randn(1, 1, 64)
                inputs = dict(latent=channels_first(latent))
                expected = channels_first(original(latent))
            else:
                original = DiT(in_channels=64, llm_cond_dim=896, **config["ditar_config"]).eval()
                original.load_state_dict({key[len(prefix):]: value for key, value in state.items()})
                module = FlowVelocity(state).eval()
                latent, history, condition = torch.randn(1, 1, 64), torch.randn(1, 1, 64), torch.randn(1, 1, 896)
                timestep = flow_schedule()[4]
                time = time_features(state, timestep[None])
                inputs = dict(noise=channels_first(latent), condition=channels_first(condition),
                              history=channels_first(history), time_features=time[:, :, None, None])
                expected = channels_first(original.forward_with_cfg(latent, timestep, condition, history, 1))
            actual = module(**inputs)
            error = relative_rms(actual, expected)
            if error > 2e-5:
                raise AssertionError(f"{component} FP32 relative RMS {error}")
            write_fixture(args.output, component, inputs, {"expected": expected})
            rows.append(dict(component=component, relative_rms=error))
            del state, original, module, inputs, expected, actual
            gc.collect()
            continue

        from transformers import Qwen2Config, Qwen2Model
        from transformers.cache_utils import DynamicCache

        if component == "language":
            prefix, qwen_config, window = "model.model", config["llm_config"], None
        elif component == "codec":
            prefix, qwen_config, window = "audio.decoder.decoder", config["audio_tokenizer_config"]["dec_kwargs"]["backbone"], 64
        else:
            prefix, qwen_config, window = "audio.encoder.encoder", config["audio_tokenizer_config"]["enc_kwargs"]["backbone"], 64
        # Two layers exercise cache/GQA/RoPE without retaining duplicate full models.
        count, positions, capacity, past = 2, 8, 64, 60
        qwen_config = dict(qwen_config, num_hidden_layers=count, vocab_size=1, _attn_implementation="eager")
        original = Qwen2Model(Qwen2Config.from_dict(qwen_config)).eval()
        state = read_weights(args.checkpoint, [prefix + f".layers.{i}." for i in range(count)] + [prefix + ".norm."])
        missing, unexpected = original.load_state_dict({key[len(prefix) + 1:]: value for key, value in state.items()}, strict=False)
        if missing != ["embed_tokens.weight"] or unexpected:
            raise AssertionError((missing, unexpected))
        module = QwenGroup(state, prefix, 0, count, final_norm=True).eval()
        inputs = qwen_inputs(positions, capacity, count, offset=past, past=past, window=window)
        inputs["hidden"] = torch.randn(1, 896, 1, positions)
        inputs["keys"] = torch.randn(1, count * 128, 1, capacity) * 0.1
        inputs["values"] = torch.randn(1, count * 128, 1, capacity) * 0.1
        cache = DynamicCache()
        for index in range(count):
            key = inputs["keys"][:, index * 128:(index + 1) * 128, 0, :past].reshape(1, 2, 64, past).transpose(2, 3)
            value = inputs["values"][:, index * 128:(index + 1) * 128, 0, :past].reshape(1, 2, 64, past).transpose(2, 3)
            cache.update(key, value, index)
        result = original(inputs_embeds=tokens_first(inputs["hidden"]), past_key_values=cache,
                          use_cache=True, position_ids=torch.arange(past, past + positions)[None])
        expected = channels_first(result.last_hidden_state)
        actual, next_keys, next_values = module(**inputs)
        expected_keys = torch.cat([k[:, :, -positions:].transpose(2, 3).reshape(1, 128, 1, positions)
                                   for k in result.past_key_values.key_cache], 1)
        expected_values = torch.cat([v[:, :, -positions:].transpose(2, 3).reshape(1, 128, 1, positions)
                                     for v in result.past_key_values.value_cache], 1)
        errors = dict(hidden=relative_rms(actual, expected),
                      keys=relative_rms(next_keys, expected_keys),
                      values=relative_rms(next_values, expected_values))
        if max(errors.values()) > 2e-5:
            raise AssertionError(f"{component} FP32 relative RMS {errors}")
        write_fixture(args.output, component, inputs, dict(expected=expected, expected_keys=expected_keys, expected_values=expected_values))
        rows.append(dict(component=component, relative_rms=errors))
        del state, original, module, inputs, expected, actual, cache, result
        gc.collect()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "numerical.json").write_text(
        json.dumps(dict(repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION, results=rows), indent=2) + "\n"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
