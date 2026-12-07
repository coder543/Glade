"""Convert Cohere Transcribe 2 and Nano to public Core AI assets."""

import argparse
import gc
import json
import shutil
import time
from copy import deepcopy
from pathlib import Path

import soundfile
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from graphs import (
    BoundaryHead, CrossProjection, DecoderStep, EncoderBlock, EncoderStage,
    Subsampling, compress, convolution, rope_table, scaled_projection,
)

MODELS = {
    "full": ("CohereLabs/cohere-transcribe-2.0", "2562dea0dd1c526a942d5e5c2b53a2af53d8b401"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "f99c59783033a47d6258fc658ed64b6e5be9c2de"),
}
LANGUAGES = "ar de el en es fr it ja ko nl pl pt vi zh".split()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_asset(output, name, module, entries, outputs, precision):
    converter = TorchConverter()
    for entry, inputs in entries:
        # Quantizer preparation traces concrete shapes.
        graph = deepcopy(module) if len(entries) > 1 and precision != "fp16" else module
        graph = compress(graph.eval(), inputs, precision)
        program = torch.export.export(graph, tuple(x.half() for x in inputs.values()))
        program = program.run_decompositions(get_decomp_table())
        converter.add_exported_program(program, entrypoint_name=entry,
                                       input_names=list(inputs), output_names=outputs)
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(output / (name + ".aimodel"))
    print("Saved", name, flush=True)


def stage_boundaries(layer_count, stage_size, ctc_layer, boundary_layer):
    # The timing heads read block outputs before the final encoder norm.
    return sorted({*range(0, layer_count, stage_size), ctc_layer + 1, boundary_layer + 1, layer_count})


def check_close(name, candidate, reference):
    rms = float(torch.linalg.vector_norm(candidate - reference) / torch.linalg.vector_norm(reference))
    print(name, "FP32 relative RMS", rms, flush=True)
    if not torch.isfinite(candidate).all() or not rms < 0.0003:
        raise ValueError(f"{name} does not match Transformers: relative RMS {rms}")


def text_assets(args, model, processor, pcm, metadata):
    embeddings = model.model.decoder.embed_tokens.weight.detach().float().contiguous().numpy()
    embeddings.tofile(args.output / "embeddings.f32")
    write_json(args.output / "embeddings.json", {
        "embed_tokens.weight": {"offset": 0, "count": embeddings.size, "shape": list(embeddings.shape)}
    })
    tokens = processor.tokenizer
    write_json(args.output / "vocabulary.json", [tokens.convert_ids_to_tokens(i) for i in range(16384)])
    prompts = {}
    for mode in ("verbatim", "clean"):
        for language in [*LANGUAGES, "auto"]:
            request = processor.apply_transcription_request(
                pcm[:320], language=None if language == "auto" else language, transcript_mode=mode)
            prompts[f"{mode}/{language}"] = request["decoder_input_ids"][0].tolist()
    write_json(args.output / "prompts.json", prompts)
    processor.feature_extractor.mel_filters.numpy().tofile(args.output / "mel-filter.f32")
    torch.hann_window(400, periodic=False).numpy().tofile(args.output / "window.f32")
    shutil.copyfile(args.checkpoint / "alignment_tokenizer/tokenizer.json",
                    args.output / "alignment-tokenizer.json")
    shutil.copyfile(args.checkpoint / "tokenizer.json", args.output / "tokenizer.json")
    write_json(args.output / "metadata.json", metadata)


def export_encoder(args, model, processor, data, boundaries):
    encoder = model.model.encoder
    alignment = model.alignment_head
    frames = args.frames
    entry = f"frames_{frames}"
    def export(name, module, inputs, outputs=("hidden",), precision=None):
        if not args.only_asset or name in args.only_asset:
            save_asset(args.output, name, module, [(entry, inputs)], list(outputs),
                       precision or args.encoder_precision)

    raw = data["input_features"]
    valid_mel = int(data["attention_mask"].sum())
    count = (valid_mel + 7) // 8
    if raw.shape[1] > frames * 8:
        raise ValueError("Validation clip exceeds the export bucket")
    padded = torch.zeros(1, frames * 8, 128)
    padded[:, :valid_mel] = raw[:, :valid_mel]
    mel = padded.transpose(1, 2).unsqueeze(1).contiguous()
    mel_mask = torch.arange(frames * 8)[None] < valid_mel
    masks = [(torch.arange(frames * 8 // d) < (valid_mel + d - 1) // d).float()[None, None, :, None]
             for d in (2, 4, 8)]
    valid = (torch.arange(frames) < count).float()[None, None, None, :]
    source_hidden = encoder.subsampler(padded, mel_mask)
    subsampling = Subsampling(encoder.subsampler)
    actual = subsampling(mel, *masks)
    check_close("subsampling", actual[..., :count], source_hidden[:, :count].transpose(1, 2).unsqueeze(2))
    export("subsampling", subsampling, dict(mel=mel, mask1=masks[0], mask2=masks[1], mask3=masks[2]))
    encoder_config = model.config.encoder_config
    head_width = encoder_config.hidden_size // encoder_config.num_attention_heads
    theta = encoder_config.rope_parameters["rope_theta"]
    positions = encoder.rotary_emb(source_hidden, torch.arange(frames)[None])
    key_mask = valid.flatten().bool()[None, None, None, :]
    head_config = model.config.alignment_head_config
    # The larger checkpoint has a strong encoder outlier. Scale the timestamp
    # logits uniformly (Viterbi is invariant), and keep the boundary residual
    # scaled while preserving its GroupNorm and classifier outputs.
    timing_scale = 1 / 32 if args.model == "full" else 1.0
    for index, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        final = stop == len(encoder.layers)
        stage = EncoderStage(frames, head_width, theta,
                             encoder.out_norm if final else None,
                             model.model.multi_modal_projector.linear if final else None)
        hidden = source_hidden.transpose(1, 2).unsqueeze(2).contiguous()
        for layer_index in range(start, stop):
            source = encoder.layers[layer_index]
            block = EncoderBlock(source)
            rewritten = block(source_hidden.transpose(1, 2).unsqueeze(2), valid, stage.cos, stage.sin)
            source_hidden = source(source_hidden, attention_mask=key_mask, conv_mask=valid.bool(),
                                   position_embeddings=positions)
            expected = source_hidden[:, :count].transpose(1, 2).unsqueeze(2)
            check_close(f"block {layer_index + 1}", rewritten[..., :count], expected)
            if not args.only_asset or f"encoder_{index}" in args.only_asset:
                stage.layers.append(block)
        if not args.only_asset or f"encoder_{index}" in args.only_asset:
            save_asset(args.output, f"encoder_{index}", stage,
                       [(entry, dict(hidden=hidden, valid=valid))], ["hidden"], args.encoder_precision)
        layer_hidden = source_hidden.transpose(1, 2).unsqueeze(2).contiguous()
        if stop == head_config.word_timestamp_layer + 1:
            head = scaled_projection(
                convolution(alignment.word_timestamp_head[str(head_config.word_timestamp_layer)]),
                timing_scale,
            )
            export("word_timestamp", head, dict(input=layer_hidden), ("logits",), "fp16")
        if stop == head_config.word_boundary_layer + 1:
            boundary = BoundaryHead(alignment, timing_scale)
            boundary_input = dict(hidden=layer_hidden, mel=mel, mask=mel_mask.float()[:, None, None])
            expected = alignment.word_boundary_head(
                alignment.projector(source_hidden, padded), padding_mask=mel_mask)
            predicted = boundary(**boundary_input).squeeze(2).transpose(1, 2)
            check_close("word boundaries", predicted[:, :valid_mel], expected[:, :valid_mel])
            export("word_boundary", boundary, boundary_input, ("logits",), "fp16")
        del stage
        gc.collect()


def export_decoder(args, model):
    layers = len(model.model.decoder.layers)
    cross_entries = []
    step_entries = []
    scalar_caches = sorted({min(64, args.caches[0]), *args.caches})
    for batch in args.batches:
        cross_entries.append((f"batch_{batch}", dict(encoded=torch.zeros(1, 1024, batch, args.frames))))
        # All cache capacities in this batch use the same acoustic context.
        cross_shape = (1, layers * 1024, batch, args.frames)
        cross_keys, cross_values = torch.zeros(cross_shape), torch.zeros(cross_shape)
        caches = scalar_caches if batch == 1 else args.caches
        for cache in caches:
            key_shape = (1, layers * 512, batch, cache)
            step_entries.append((f"batch_{batch}_cache_{cache}", dict(
                embedding=torch.zeros(1, 1024, 1, batch), cross_keys=cross_keys,
                cross_values=cross_values, cross_mask=torch.zeros(1, args.frames, 1, batch),
                rope_cos=torch.ones(1, 64, 1, 1), rope_sin=torch.zeros(1, 64, 1, 1),
                self_mask=torch.zeros(1, cache, 1, 1), keys=torch.zeros(key_shape),
                values=torch.zeros(key_shape), write=torch.zeros(1, 1, 1, cache))))
    prompt_lengths = {len(ids) for ids in json.loads((args.output / "prompts.json").read_text()).values()}
    if len(prompt_lengths) != 1:
        raise ValueError("Scalar prefill requires a common prompt length across languages and styles")
    prompt = prompt_lengths.pop()
    if not 0 < prompt < scalar_caches[0]:
        raise ValueError("The prompt must fit in the initial scalar decoder cache")
    cross_shape = (1, layers * 1024, 1, args.frames)
    step_entries.append(("prefill_1", dict(
        embedding=torch.zeros(1, 1024, 1, prompt), cross_keys=torch.zeros(cross_shape),
        cross_values=torch.zeros(cross_shape), cross_mask=torch.zeros(1, args.frames, 1, 1),
        rope_cos=torch.ones(1, 64, 1, prompt), rope_sin=torch.zeros(1, 64, 1, prompt),
        self_mask=torch.zeros(1, prompt, 1, prompt))))
    for name, module, entries, outputs in [
        ("decoder_cross", CrossProjection, cross_entries, ["keys", "values"]),
        ("decoder_step", DecoderStep, step_entries, ["keys", "values", "decisions"]),
    ]:
        if not args.only_asset or name in args.only_asset:
            save_asset(args.output, name, module(model), entries, outputs, args.precision)
    write_json(args.output / "decoder-graph.json", dict(
        batches=args.batches, frames=args.frames, cache=args.caches[-1], cache_buckets=args.caches,
        scalar_cache_buckets=scalar_caches,
        precision=args.precision, cache_layout="time_contiguous", prefill_tokens=prompt, self_cache_channels=layers * 512,
        cross_cache_channels=layers * 1024, rope_theta=model.config.decoder_config.rope_parameters["rope_theta"],
    ))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=448)
    parser.add_argument("--layers-per-stage", type=int, default=8)
    parser.add_argument("--precision", choices=["w8a16", "fp16"], default="w8a16")
    parser.add_argument("--encoder-precision", choices=["w8a16", "fp16"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--caches", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--part", choices=["all", "encoder", "decoder"], default="all")
    parser.add_argument("--only-asset", action="append")
    args = parser.parse_args()
    if args.batches != sorted(set(args.batches)) or args.batches[0] != 1 or args.batches[-1] > 32:
        parser.error("decoder batches must start at 1 and increase to at most 32")
    if (args.caches != sorted(set(args.caches)) or args.caches[-1] != 512
            or any(size < 32 or size % 32 for size in args.caches)):
        parser.error("decoder caches must be increasing multiples of 32 ending at 512")
    args.encoder_precision = args.encoder_precision or ("fp16" if args.model == "full" else args.precision)
    torch.set_num_threads(4)
    start = time.perf_counter()
    model, info = CohereAsrV2ForConditionalGeneration.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
        output_loading_info=True, use_kernels=False,
    )
    if info["missing_keys"] or info["mismatched_keys"] or any(
        not k.startswith("preprocessor.") for k in info["unexpected_keys"]
    ):
        raise ValueError(f"Unexpected checkpoint state: {info}")
    model.eval()
    enc, dec, head = model.config.encoder_config, model.config.decoder_config, model.config.alignment_head_config
    expected = (1280, 48, 8) if args.model == "full" else (768, 24, 4)
    assert (enc.hidden_size, enc.num_hidden_layers, dec.num_hidden_layers) == expected
    assert (enc.num_attention_heads, enc.num_key_value_heads, enc.subsampling_factor) == (8, 8, 8)
    assert (dec.hidden_size, dec.vocab_size, dec.num_attention_heads, dec.num_key_value_heads) == (1024, 16384, 8, 4)
    assert model.proj_out.weight is model.model.decoder.embed_tokens.weight
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    pcm, rate = soundfile.read(args.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1
    data = processor.apply_transcription_request(pcm, language="en")
    boundaries = stage_boundaries(enc.num_hidden_layers, args.layers_per_stage,
                                  head.word_timestamp_layer, head.word_boundary_layer)
    repository, revision = MODELS[args.model]
    blank = processor.alignment_tokenizer.convert_tokens_to_ids("▁")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format="cohere-transcribe-coreai-v2", repository=repository, revision=revision,
        frame_buckets=[args.frames], stage_boundaries=boundaries, precision=args.encoder_precision,
        maximum_chunk_seconds=min(35, (args.frames * 8 - 1) / 100),
        dither=processor.feature_extractor.dither, encoder_width=enc.hidden_size,
        decoder_width=dec.hidden_size, decoder_layers=dec.num_hidden_layers, vocabulary_size=dec.vocab_size,
        eos_id=dec.eos_token_id, decoder_max_positions=args.caches[-1],
        generation=dict(sampler="greedy", provenance="upstream processor examples and qualification fixtures"),
        alignment=dict(timestamp_stage=boundaries.index(head.word_timestamp_layer + 1) - 1,
                       boundary_stage=boundaries.index(head.word_boundary_layer + 1) - 1,
                       classes=head.vocab_size, blank=blank, window=processor.word_boundary_window_frames,
                       penalty=processor.word_boundary_penalty, minimum_duration=processor.word_boundary_min_duration_frames),
    )
    text_assets(args, model, processor, pcm, metadata)
    if args.part != "decoder":
        export_encoder(args, model, processor, data, boundaries)
    if args.part != "encoder":
        export_decoder(args, model)
    print(f"Exported {args.model} in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
