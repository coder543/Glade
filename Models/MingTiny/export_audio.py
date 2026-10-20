"""Export Tiny's changed Core AI audio graphs and reuse its identical AudioVAE."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from audio_graphs import AudioAggregator, TinyFlowVelocity, read_weights
from export import export_graph
from graphs import time_features
from qualification_fixtures import fixture_row
from reference import relative_rms, channels_first, validate_source


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "dense-bundle", "reuse-evidence", "output", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    validate_source(args.source)
    if args.output.exists():
        raise ValueError("Use a new output directory for each candidate")
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.source))
    from ming_tiny.aggregator import Aggregator
    from ming_tiny.dit import DiT
    from safetensors import safe_open

    config = json.loads((args.checkpoint / "config.json").read_text())
    dense = json.loads((args.dense_bundle / "metadata.json").read_text())
    dense_config = json.loads((args.dense_bundle / "upstream-config.json").read_text())
    spec = json.loads(Path(__file__).with_name("audio-metadata.draft.json").read_text())
    evidence = json.loads(args.reuse_evidence.read_text())
    # A prior bounded SHA pass proves all shared AudioVAE tensors identical.
    # Refuse reuse without complete coverage, not merely an architecture match.
    for component, count in (("audio.encoder", 348), ("audio.decoder", 295)):
        row = evidence["groups"][component]
        if (row["exact_equal"] != count or row["shared_count"] != count
                or row["mismatches"] or row["dense_only"] or row["tiny_only"]):
            raise ValueError(f"Incomplete AudioVAE identity evidence: {component}")
    for key in ("sample_rate", "patch_size"):
        assert config["audio_config"][key] == dense_config["audio_tokenizer_config"][key]
    for key in ("enc_kwargs", "dec_kwargs"):
        tiny_options = json.loads(json.dumps(config["audio_config"][key]))
        dense_options = json.loads(json.dumps(dense_config["audio_tokenizer_config"][key]))
        # These token IDs and serialization fields are unused by inputs_embeds
        # AudioVAE inference. Preserve and compare every numerical option.
        for options in (tiny_options, dense_options):
            backbone = options["backbone"]
            for field in ("bos_token_id", "eos_token_id", "transformers_version"):
                backbone.pop(field, None)
            if backbone.get("attn_implementation") is None:
                backbone.pop("attn_implementation", None)
        assert tiny_options == dense_options, f"AudioVAE operation config differs: {key}"
    for key in ("hidden_size", "layers", "attention_heads", "kv_heads", "head_dimension",
                "rope_theta", "rms_norm_epsilon", "codec_frame_capacity", "codec_cache_capacity",
                "codec_attention_window", "codec_upsample_factor", "codec_hop_length", "codec_fft_size",
                "codec_padding", "codec_upsample_align_corners", "codec_group_layers",
                "precision", "normalization", "attention", "projection_reduction_channels"):
        if dense[key] != spec[key]:
            raise ValueError(f"Reused graph contract differs: {key}")
    args.output.mkdir(parents=True)
    fixture = args.output / "fixture"
    fixture.mkdir()
    rows, parity = [], {}
    with safe_open(str(args.reference / "reference.safetensors"), framework="pt") as handle:
        latent = handle.get_tensor("step0.flow.latent.0").float()
        condition = handle.get_tensor("step0.flow.condition").float()
        history = handle.get_tensor("step0.flow.history").float()
        noise = handle.get_tensor("step0.flow.noise0").float().transpose(1, 2)
        schedule = torch.stack([
            handle.get_tensor(f"step0.flow.call{index}.input.1")[0].float()
            for index in range(10)] + [torch.tensor(1.0)])
        assert schedule[0] == 0 and bool(torch.all(schedule[1:] > schedule[:-1]))
    for component in ("aggregator", "flow"):
        prefix = "linear_proj_audio." if component == "aggregator" else "flowloss.cfm.model."
        state = read_weights(args.checkpoint, [prefix])
        if component == "aggregator":
            options = dict(config["aggregator_config"])
            options.pop("in_channels", None)
            options.pop("llm_input_dim", None)
            original = Aggregator(in_channels=64, llm_input_dim=1536, **options).eval()
            module = AudioAggregator(state, 256, "scaled-fp16").eval()
            inputs = dict(latent=channels_first(latent))
            output_name = "hidden"
        else:
            options = dict(config["flow_config"])
            for key in ("z_channels", "flow_model_type", "llm_cond_dim"):
                options.pop(key, None)
            original = DiT(in_channels=64, llm_cond_dim=1536, **options).eval()
            module = TinyFlowVelocity(state, 0, "scaled-fp16").eval()
            inputs = dict(noise=channels_first(noise), condition=channels_first(condition),
                          history=channels_first(history),
                          time_features=time_features(state, schedule[0:1])[:, :, None, None])
            output_name = "velocity"
        original.load_state_dict({key[len(prefix):]: value for key, value in state.items()}, strict=True)
        if component == "aggregator":
            expected = channels_first(original(latent))
        else:
            expected = channels_first(original.forward_with_cfg(
                noise, schedule[0], condition, 2.0, history, 1))
        actual = module(**inputs)
        parity[component] = relative_rms(actual, expected)
        if parity[component] > 2e-5:
            raise ValueError(f"{component} FP32 source/port mismatch: {parity[component]}")
        print(json.dumps(dict(component=component, source_port_fp32_relative_rms=parity[component])),
              flush=True)
        # Graph fixtures begin with the exact FP16-representable device inputs.
        inputs = {name: value.half().float() for name, value in inputs.items()}
        rows.append(fixture_row(fixture, component, "main", inputs,
                                {output_name: module(**inputs)}))
        del original, expected, actual
        gc.collect()
        asset = export_graph(module, [("main", inputs, [output_name])],
                             args.output, component, "w8a16")
        target = next(item for item in spec["assets"] if item["name"] == component)
        assert asset["functions"][0]["inputs"] == target["functions"][0]["inputs"]
        del state, module, inputs
        gc.collect()

    reuse = []
    for asset in spec["assets"]:
        if asset["name"] in ("aggregator", "flow"):
            continue
        source_asset = next(item for item in dense["assets"] if item["name"] == asset["name"])
        for key in ("family", "layer_start", "layers", "cache_capacity", "window"):
            assert source_asset[key] == asset[key]
        for source_function, target in zip(source_asset["functions"], asset["functions"], strict=True):
            for key in ("name", "inputs", "outputs"):
                assert source_function[key] == target[key]
        path = args.dense_bundle / (asset["name"] + ".aimodel")
        subprocess.run(["rsync", "-a", str(path), str(args.output) + "/"], check=True)
        reuse.append(dict(asset=asset["name"], source=str(path)))

    state = read_weights(args.checkpoint, [
        "audio.decoder.fc1.", "audio.decoder.head.istft.window", "audio.encoder.fc1.",
        "audio.encoder.fc2.", "audio.encoder.fc3.", "audio.encoder.cls_embed",
        "spk_head.", "stop_head.", "flowloss.cfm.model.t_embedder.",
    ])
    resources = {name: tensor for name, tensor in state.items() if not name.startswith("flowloss.")}
    resources["flow.time_features"] = time_features(state, schedule[:-1])
    # Preserve the actual source CUDA Float32 cosine schedule bit-for-bit.
    resources["flow.timesteps"] = schedule
    descriptor, offset = {}, 0
    with (args.output / "resources.f32").open("wb") as stream:
        for name, value in resources.items():
            array = value.contiguous().numpy().astype("<f4")
            descriptor[name] = dict(offset=offset, count=array.size, shape=list(array.shape))
            stream.write(array.tobytes())
            offset += array.size
    (args.output / "resources.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    (args.output / "metadata.json").write_text(json.dumps(spec, indent=2) + "\n")
    (args.output / "reference.json").write_text(json.dumps(dict(stages=rows), indent=2) + "\n")
    (args.output / "conversion.json").write_text(json.dumps(dict(
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        repository="inclusionAI/Ming-3.0-tts-tiny",
        revision="b170071302cb0b06435ea784787b119f40a08be8",
        original_reference_sha256=hashlib.sha256((args.reference / "reference.json").read_bytes()).hexdigest(),
        reuse_evidence_sha256=hashlib.sha256(args.reuse_evidence.read_bytes()).hexdigest(),
        source_port_fp32_relative_rms=parity, reused_assets=reuse,
        qualification="Authored candidate; native graph, full sampler, encoder and waveform parity are still required.",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
