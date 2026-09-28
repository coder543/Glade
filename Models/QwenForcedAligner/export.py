"""Export specialized Core AI graphs and portable runtime metadata.

Author source-identical FP32 math first, then measure native FP16/W8A16 separately.
Generated model assets and private fixtures must live outside this repository.
"""
import argparse
import copy
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table

from ane import Subsampling, AudioEncoder, TextStage, CachedTextStage, TimestampHead, compress
from reference import load, relative_rms, REPOSITORY, REVISION, TRANSFORMERS_REVISION


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--precision", choices=["fp16", "w8a16"], default="w8a16")
    p.add_argument("--text-capacities", type=int, nargs="+", default=[512, 1536])
    p.add_argument("--layers-per-stage", type=int, default=4)
    p.add_argument("--cnn-batch", type=int, default=8)
    p.add_argument("--prefill-capacity", type=int, default=0, help="Optional exact cached prefill for long inputs")
    p.add_argument("--context-capacity", type=int, default=8192)
    p.add_argument("--cached-only", action="store_true", help="Probe just a prefill graph; not a complete runtime bundle")
    p.add_argument("--cached-query-tile", type=int, default=0, help="Unqualified graph-probe experiment; requires --cached-only")
    p.add_argument("--batch-qk-norm", action="store_true", help="Unqualified experiment: normalize heads as independent batch members")
    p.add_argument("--stage", default="all", help="all, resources, subsampling, audio, head, text_N")
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    assert 28 % a.layers_per_stage == 0
    assert a.cnn_batch in [1, 2, 4, 8]
    assert a.text_capacities == sorted(set(a.text_capacities))
    assert all(32 <= n <= 8192 and n % 32 == 0 for n in a.text_capacities)
    assert a.prefill_capacity == 0 or (a.prefill_capacity >= 128 and a.prefill_capacity % 128 == 0
        and a.context_capacity <= 8192 and a.context_capacity % a.prefill_capacity == 0
        and a.context_capacity > a.prefill_capacity)
    assert not a.cached_only or a.prefill_capacity > 0
    assert a.cached_query_tile == 0 or (a.prefill_capacity > 0 and a.prefill_capacity % a.cached_query_tile == 0)
    assert a.cached_query_tile == 0 or a.cached_only
    fixture = json.loads((a.fixture / "fixture.json").read_text())
    text_stages = {"text_" + str(first // a.layers_per_stage): first
                   for first in range(0, 28, a.layers_per_stage)}
    if a.stage not in ["all", "resources", "subsampling", "audio", "head", *text_stages]:
        p.error("unknown export stage: " + a.stage)
    selected_stages = list(text_stages.values()) if a.stage == "all" else (
        [text_stages[a.stage]] if a.stage in text_stages else [])
    required = {"text-" + str(index) for first in selected_stages
                for index in (first, first + a.layers_per_stage)}
    missing = sorted(required - fixture["tensors"].keys())
    if missing:
        p.error("fixture is missing stage boundaries: " + ", ".join(missing) +
                "; capture them with fixture.py --text-boundaries")
    if selected_stages and a.prefill_capacity and len(fixture["input_ids"]) <= a.prefill_capacity:
        p.error("cached-prefill validation needs a nonempty second block: fixture has " +
                str(len(fixture["input_ids"])) + " positions, but must exceed " + str(a.prefill_capacity))
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    model, processor = load(a.checkpoint, dtype=torch.float32)

    def tensor(name):
        s = fixture["tensors"][name]
        return torch.from_numpy(np.fromfile(a.fixture / s["path"], dtype="float32").reshape(s["shape"]))

    def save(name, module, arguments, expected=None, active=None, outputs=("hidden",),
             shared_converter=None, shared_module=None, asset_name=None, function="main"):
        start = time.perf_counter()
        module.eval()
        result = module(**arguments)
        main_result = result[0] if isinstance(result, tuple) else result
        error = None
        if expected is not None:
            actual = main_result[..., :active] if active is not None else main_result
            error = relative_rms(actual, expected)
            print(name, "source FP32 relative RMS", error, flush=True)
            assert error < 1e-4, (name, error)
        if a.validate_only:
            return
        module = shared_module if shared_module is not None else compress(copy.deepcopy(module), arguments, a.precision)
        half = {k: v.half() for k, v in arguments.items()}
        ep = torch.export.export(module, tuple(half.values())).run_decompositions(get_decomp_table())
        converter = shared_converter if shared_converter is not None else TorchConverter()
        converter.add_exported_program(ep, entrypoint_name=function, input_names=list(half), output_names=list(outputs))
        if shared_converter is None:
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(a.output / (name + ".aimodel"))
        diag = a.output / "diagnostics"
        diag.mkdir(exist_ok=True)
        manifest = dict(asset=str((a.output / ((asset_name or name) + ".aimodel")).resolve()), function=function,
                        inputs={}, expected=name + "-expected.f32",
                        output_shape=list(main_result.shape), active_positions=active or main_result.shape[-1], output_name=outputs[0])
        main_result.float().numpy().tofile(diag / manifest["expected"])
        for k, v in half.items():
            path = name + "-" + k + ".f16"
            v.numpy().tofile(diag / path)
            manifest["inputs"][k] = dict(path=path, shape=list(v.shape))
        (diag / (name + ".json")).write_text(json.dumps(manifest, indent=2) + "\n")
        print("Saved", name, "seconds", time.perf_counter() - start, flush=True)

    metadata = dict(format="qwen3-forced-aligner-coreai-v1", repository=REPOSITORY, revision=REVISION,
        transformers_revision=TRANSFORMERS_REVISION, precision=a.precision,
        sample_rate=16000, minimum_audio_samples=8000, maximum_audio_seconds=300,
        mel_bins=128, fft_size=400, hop_samples=160, mel_chunk_frames=100,
        cnn_positions_per_chunk=13, cnn_batch=a.cnn_batch, audio_window_positions=104,
        audio_capacity=128, hidden_size=1024, text_capacities=a.text_capacities,
        text_stage_boundaries=list(range(0, 29, a.layers_per_stage)), causal_text_attention=True,
        text_prefill_capacity=a.prefill_capacity, text_context_capacity=a.context_capacity if a.prefill_capacity else max(a.text_capacities),
        head_capacity=128, timestamp_classes=5000, timestamp_milliseconds=80,
        timestamp_token_id=model.config.timestamp_token_id, audio_token_id=model.config.audio_token_id,
        audio_start_token_id=processor.tokenizer.convert_tokens_to_ids("<|audio_start|>"),
        audio_end_token_id=processor.tokenizer.convert_tokens_to_ids("<|audio_end|>"),
        vocabulary_size=model.config.text_config.vocab_size,
        supported_locales=["en", "zh", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"],
        rope_theta=model.config.text_config.rope_parameters["rope_theta"], head_dimension=128)
    if a.stage in ["all", "resources"]:
        processor.feature_extractor.mel_filters.T.astype("float32").tofile(a.output / "mel-filter.f32")
        torch.hann_window(400).numpy().tofile(a.output / "window.f32")
        model.model.language_model.embed_tokens.weight.detach().half().numpy().tofile(a.output / "embeddings.f16")
        shutil.copy2(a.checkpoint / "tokenizer.json", a.output / "tokenizer.json")
        (a.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if a.stage in ["all", "subsampling"]:
        module = Subsampling(model.model.audio_tower)
        mel = tensor("features")[0, :, :100*a.cnn_batch].reshape(128, a.cnn_batch, 100).permute(1, 0, 2).unsqueeze(1).contiguous()
        expected = tensor("audio-input")[:13*a.cnn_batch].T[None, :, None, :]
        save("subsampling", module, dict(mel=mel), expected)
        del module
    if a.stage in ["all", "audio"]:
        module = AudioEncoder(model.model.audio_tower, model.model.multi_modal_projector)
        active = min(104, tensor("audio-input").shape[0])
        hidden = torch.nn.functional.pad(tensor("audio-input")[:active].T[None, :, None, :], (0, 128-active))
        valid = (torch.arange(128) < active).float()[None, None, None, :]
        expected = tensor("audio-output")[:active].T[None, :, None, :]
        save("audio", module, dict(hidden=hidden, valid=valid), expected, active)
        del module
    text_count = len(fixture["input_ids"])
    # The source fixture is never shortened to fit an export shape. A smaller
    # shape checks the source's exact causal prefix, whose states are invariant.
    for first in range(0, 28, a.layers_per_stage):
        name = "text_" + str(first // a.layers_per_stage)
        if a.stage not in ["all", name]:
            continue
        module = TextStage(model.model.language_model.layers[first:first+a.layers_per_stage])
        for layer in module.layers:
            layer.cached_query_tile = a.cached_query_tile
            layer.batch_qk_norm = a.batch_qk_norm
        converter, compressed = TorchConverter(), None
        for capacity in ([] if a.cached_only else a.text_capacities):
            active = min(text_count, capacity)
            x = torch.nn.functional.pad(tensor("text-" + str(first))[:, :active].transpose(1, 2).unsqueeze(2), (0, capacity-active))
            cos, sin = model.model.language_model.rotary_emb(x, torch.arange(capacity)[None, :])
            # [key, query] convention, with only future keys masked. Padding
            # queries may execute but cannot affect earlier valid positions.
            causal = (torch.arange(capacity)[:, None] > torch.arange(capacity)[None, :]).float()[None, :, None, :] * -40000
            arguments = dict(hidden=x, cos=cos.transpose(1, 2).unsqueeze(2), sin=sin.transpose(1, 2).unsqueeze(2), mask=causal)
            expected = tensor("text-" + str(first+a.layers_per_stage))[:, :active].transpose(1, 2).unsqueeze(2)
            if not a.validate_only and compressed is None:
                compressed = compress(copy.deepcopy(module), arguments, a.precision)
            save(name + "_" + str(capacity), module, arguments, expected, active,
                 shared_converter=converter, shared_module=compressed, asset_name=name, function="positions_"+str(capacity))
        if a.prefill_capacity:
            width = a.prefill_capacity
            history = a.context_capacity - width
            cached = CachedTextStage(module)
            keys = torch.zeros(a.layers_per_stage, 1024, 1, history)
            values = keys.clone()
            # Validate two successive blocks against the source, exercising
            # nonempty history and original absolute rotary positions.
            for offset in [0, width]:
                active = min(width, max(0, text_count - offset))
                if not active: break
                x = torch.nn.functional.pad(tensor("text-"+str(first))[:, offset:offset+active].transpose(1,2).unsqueeze(2), (0,width-active))
                cos, sin = model.model.language_model.rotary_emb(x, torch.arange(offset,offset+width)[None,:])
                mask = torch.full((1,a.context_capacity,1,width),-40000.)
                mask[:,:offset] = 0
                mask[:,history:] = (torch.arange(width)[:,None] > torch.arange(width)[None,:]).float()[None,:,None,:] * -40000
                args = dict(hidden=x,cos=cos.transpose(1,2).unsqueeze(2),sin=sin.transpose(1,2).unsqueeze(2),mask=mask,keys=keys,values=values)
                result, new_k, new_v = cached(**args)
                expected = tensor("text-"+str(first+a.layers_per_stage))[:,offset:offset+active].transpose(1,2).unsqueeze(2)
                error = relative_rms(result[...,:active],expected)
                print(name, "cached offset", offset, "source FP32 relative RMS", error, flush=True)
                assert error < 1e-4
                if offset == 0:
                    keys = keys.clone(); values = values.clone()
                    keys[...,:width] = new_k; values[...,:width] = new_v
            save(name + "_prefill", cached, args, expected, active, outputs=("hidden","keys","values"),
                 shared_converter=converter,
                 shared_module=None if a.validate_only else compress(copy.deepcopy(cached), args, a.precision),
                 asset_name=name, function="prefill_"+str(width))
        if not a.validate_only:
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(a.output / (name + ".aimodel"))
        del module
        del compressed, converter
        gc.collect()
    if a.stage in ["all", "head"]:
        module = TimestampHead(model.model.language_model.norm, model.score)
        indices = fixture["timestamp_positions"][:128]
        active = len(indices)
        hidden = torch.nn.functional.pad(tensor("text-28")[:, indices].transpose(1, 2).unsqueeze(2), (0, 128-active))
        expected = tensor("timestamp-logits")[:active].T[None, :, None, :]
        # Retain the small classifier in FP16 even when backbone weights are W8.
        precision = a.precision
        a.precision = "fp16"
        save("head", module, dict(hidden=hidden), expected, active, outputs=("logits",))
        a.precision = precision


if __name__ == "__main__":
    main()
