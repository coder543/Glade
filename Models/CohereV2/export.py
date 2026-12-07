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
from coreai_torch import TorchConverter, get_decomp_table
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from graphs import (
    BoundaryHead, CrossProjection, DecoderStep, EncoderBlock, EncoderStage,
    Subsampling, compress, convolution, scaled_projection,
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


def stage_boundaries(layer_count, stage_size, ctc_layer, boundary_layer, split_at_taps=False):
    cuts = {*range(0, layer_count, stage_size), layer_count}
    if split_at_taps:
        cuts.update({ctc_layer + 1, boundary_layer + 1})
    return sorted(cuts)


def stage_for_layer(boundaries, layer_index):
    for stage, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        if start <= layer_index < stop:
            return stage
    raise ValueError(f"Layer {layer_index} outside stage boundaries {boundaries}")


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
    if not args.legacy_timestamp_asset:
        head_config = model.config.alignment_head_config
        timing_scale = 1 / 32 if args.model == "full" else 1.0
        ctc_head = model.alignment_head.word_timestamp_head[str(head_config.word_timestamp_layer)]
        weight = (ctc_head.weight.detach().squeeze(-1).float() * timing_scale).half().contiguous().numpy()
        weight.tofile(args.output / "word-timestamp.f16")
        if ctc_head.bias is not None:
            bias = (ctc_head.bias.detach().float() * timing_scale).contiguous().numpy()
        else:
            bias = torch.zeros(head_config.vocab_size, dtype=torch.float32).numpy()
        bias.tofile(args.output / "word-timestamp-bias.f32")
    write_json(args.output / "metadata.json", metadata)


def build_encoder_inputs(raw, valid_mel, frames):
    count = (valid_mel + 7) // 8
    padded = torch.zeros(1, frames * 8, 128)
    padded[:, :valid_mel] = raw[:, :valid_mel]
    mel = padded.transpose(1, 2).unsqueeze(1).contiguous()
    mel_mask = torch.arange(frames * 8)[None] < valid_mel
    masks = [(torch.arange(frames * 8 // d) < (valid_mel + d - 1) // d).float()[None, None, :, None]
             for d in (2, 4, 8)]
    valid = (torch.arange(frames) < count).float()[None, None, None, :]
    return padded, mel, mel_mask, masks, valid, count


def export_encoder(args, model, processor, data, boundaries):
    encoder = model.model.encoder
    alignment = model.alignment_head
    head_config = model.config.alignment_head_config
    encoder_config = model.config.encoder_config
    head_width = encoder_config.hidden_size // encoder_config.num_attention_heads
    theta = encoder_config.rope_parameters["rope_theta"]
    timing_scale = 1 / 32 if args.model == "full" else 1.0
    swiglu_scale = 1 / 64 if args.model == "full" and args.encoder_precision == "w8a16" else 1.0

    raw = data["input_features"]
    valid_mel = int(data["attention_mask"].sum())
    max_frames = args.frames[-1]
    if raw.shape[1] > args.frames[0] * 8:
        raise ValueError("Validation clip exceeds the smallest export bucket")

    def export(name, module, entries, outputs=("hidden",), precision=None):
        if not args.only_asset or name in args.only_asset:
            save_asset(args.output, name, module, entries, list(outputs),
                       precision or args.encoder_precision)

    # Subsampling across all frame buckets (weight-shared).
    subsampling = Subsampling(encoder.subsampler)
    sub_entries = []
    bucket_states = {}
    for frames in args.frames:
        padded, mel, mel_mask, masks, valid, count = build_encoder_inputs(raw, valid_mel, frames)
        source_hidden = encoder.subsampler(padded, mel_mask)
        actual = subsampling(mel, *masks)
        check_close(f"subsampling@{frames}", actual[..., :count], source_hidden[:, :count].transpose(1, 2).unsqueeze(2))
        sub_entries.append((f"frames_{frames}", dict(mel=mel, mask1=masks[0], mask2=masks[1], mask3=masks[2])))
        bucket_states[frames] = dict(
            padded=padded, mel=mel, mel_mask=mel_mask, valid=valid, count=count,
            key_mask=valid.flatten().bool()[None, None, None, :],
            positions=encoder.rotary_emb(source_hidden, torch.arange(frames)[None]),
            source_hidden=source_hidden,
        )
    export("subsampling", subsampling, sub_entries)

    ctc_layer = head_config.word_timestamp_layer
    boundary_layer = head_config.word_boundary_layer
    timestamp_entries = []
    boundary_entries = []

    for index, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        final = stop == len(encoder.layers)
        tap_layers = []
        outputs = ["hidden"]
        if start <= ctc_layer < stop and ctc_layer + 1 < stop:
            tap_layers.append(ctc_layer - start)
            outputs.append("timestamp_hidden")
        if start <= boundary_layer < stop and boundary_layer + 1 < stop:
            tap_layers.append(boundary_layer - start)
            outputs.append("boundary_hidden")

        stage = EncoderStage(
            max_frames, head_width, theta,
            encoder.out_norm if final else None,
            model.model.multi_modal_projector.linear if final else None,
            tap_layers=tap_layers,
        )
        stage_entries = []
        for frames in args.frames:
            st = bucket_states[frames]
            st["stage_input"] = st["source_hidden"].transpose(1, 2).unsqueeze(2).contiguous()
            stage_entries.append((f"frames_{frames}", dict(hidden=st["stage_input"], valid=st["valid"])))

        for layer_index in range(start, stop):
            source = encoder.layers[layer_index]
            block = EncoderBlock(source, swiglu_scale=swiglu_scale)
            for frames in args.frames:
                st = bucket_states[frames]
                count = st["count"]
                cos = stage.cos[..., :frames]
                sin = stage.sin[..., :frames]
                rewritten = block(st["source_hidden"].transpose(1, 2).unsqueeze(2), st["valid"], cos, sin)
                st["source_hidden"] = source(
                    st["source_hidden"], attention_mask=st["key_mask"],
                    conv_mask=st["valid"].bool(), position_embeddings=st["positions"],
                )
                expected = st["source_hidden"][:, :count].transpose(1, 2).unsqueeze(2)
                if frames == args.frames[0]:
                    check_close(f"block {layer_index + 1}", rewritten[..., :count], expected)
                if layer_index == ctc_layer:
                    st["ctc_hidden"] = st["source_hidden"].transpose(1, 2).unsqueeze(2).contiguous()
                if layer_index == boundary_layer:
                    st["boundary_source"] = st["source_hidden"].clone()
                    st["boundary_hidden"] = st["source_hidden"].transpose(1, 2).unsqueeze(2).contiguous()
            if not args.only_asset or f"encoder_{index}" in args.only_asset:
                stage.layers.append(block)

        if not args.only_asset or f"encoder_{index}" in args.only_asset:
            save_asset(args.output, f"encoder_{index}", stage, stage_entries, outputs, args.encoder_precision)

        if start <= ctc_layer < stop and args.legacy_timestamp_asset:
            for frames in args.frames:
                timestamp_entries.append((f"frames_{frames}", dict(input=bucket_states[frames]["ctc_hidden"])))
        if start <= boundary_layer < stop:
            for frames in args.frames:
                st = bucket_states[frames]
                boundary_entries.append((
                    f"frames_{frames}",
                    dict(hidden=st["boundary_hidden"], mel=st["mel"], mask=st["mel_mask"].float()[:, None, None]),
                ))
        del stage
        gc.collect()

    if args.legacy_timestamp_asset:
        head = scaled_projection(
            convolution(alignment.word_timestamp_head[str(ctc_layer)]),
            timing_scale,
        )
        export("word_timestamp", head, timestamp_entries, ("logits",), "fp16")

    boundary = BoundaryHead(alignment, timing_scale)
    for frames, b_input in zip(args.frames, [e[1] for e in boundary_entries]):
        st = bucket_states[frames]
        expected = alignment.word_boundary_head(
            alignment.projector(st["boundary_source"], st["padded"]), padding_mask=st["mel_mask"])
        predicted = boundary(**b_input).squeeze(2).transpose(1, 2)
        check_close(f"word boundaries@{frames}", predicted[:, :valid_mel], expected[:, :valid_mel])
    export("word_boundary", boundary, boundary_entries, ("logits",), "fp16")


def caches_for_frame(frames, base_caches):
    if frames <= 256:
        return sorted({min(64, base_caches[0]), *base_caches})
    return list(base_caches)


def export_decoder(args, model):
    layers = len(model.model.decoder.layers)
    cross_entries = []
    step_entries = []
    scalar_caches = list(args.scalar_caches or args.caches)
    prompt_lengths = {len(ids) for ids in json.loads((args.output / "prompts.json").read_text()).values()}
    if len(prompt_lengths) != 1:
        raise ValueError("Scalar prefill requires a common prompt length across languages and styles")
    prompt = prompt_lengths.pop()
    if not 0 < prompt < scalar_caches[0]:
        raise ValueError("The prompt must fit in the initial scalar decoder cache")

    max_frames = args.frames[-1]
    frame_batches = {}
    frame_cache_buckets = {}
    for frames in args.frames:
        prefix = "" if frames == max_frames else f"frames_{frames}_"
        batches = args.batches if (frames == max_frames or args.batched_all_frames) else [1]
        frame_batches[str(frames)] = batches
        shared_caches = caches_for_frame(frames, args.caches)
        frame_cache_buckets[str(frames)] = shared_caches
        for batch in batches:
            cross_entries.append((f"{prefix}batch_{batch}", dict(encoded=torch.zeros(1, 1024, batch, frames))))
            cross_shape = (1, layers * 1024, batch, frames)
            cross_keys, cross_values = torch.zeros(cross_shape), torch.zeros(cross_shape)
            caches = scalar_caches if batch == 1 else shared_caches
            ctrl_b = batch if args.per_lane_controls else 1
            for cache in caches:
                key_shape = (1, layers * 512, batch, cache)
                step_entries.append((f"{prefix}batch_{batch}_cache_{cache}", dict(
                    embedding=torch.zeros(1, 1024, 1, batch), cross_keys=cross_keys,
                    cross_values=cross_values, cross_mask=torch.zeros(1, frames, 1, batch),
                    rope_cos=torch.ones(1, 64, 1, ctrl_b), rope_sin=torch.zeros(1, 64, 1, ctrl_b),
                    self_mask=torch.zeros(1, cache, 1, ctrl_b), keys=torch.zeros(key_shape),
                    values=torch.zeros(key_shape), write=torch.zeros(1, 1, ctrl_b, cache))))
        cross_shape = (1, layers * 1024, 1, frames)
        step_entries.append((f"{prefix}prefill_1", dict(
            embedding=torch.zeros(1, 1024, 1, prompt), cross_keys=torch.zeros(cross_shape),
            cross_values=torch.zeros(cross_shape), cross_mask=torch.zeros(1, frames, 1, 1),
            rope_cos=torch.ones(1, 64, 1, prompt), rope_sin=torch.zeros(1, 64, 1, prompt),
            self_mask=torch.zeros(1, prompt, 1, prompt))))

    for name, module, entries, outputs in [
        ("decoder_cross", CrossProjection, cross_entries, ["keys", "values"]),
        ("decoder_step", DecoderStep, step_entries, ["keys", "values", "decisions"]),
    ]:
        if not args.only_asset or name in args.only_asset:
            save_asset(args.output, name, module(model), entries, outputs, args.precision)

    config = dict(
        batches=args.batches, frames=max_frames, cache=args.caches[-1], cache_buckets=args.caches,
        scalar_cache_buckets=scalar_caches, precision=args.precision, cache_layout="time_contiguous",
        prefill_tokens=prompt, self_cache_channels=layers * 512,
        cross_cache_channels=layers * 1024, rope_theta=model.config.decoder_config.rope_parameters["rope_theta"],
        per_lane_controls=args.per_lane_controls,
    )
    if len(args.frames) > 1:
        config["frame_buckets"] = args.frames
        config["frame_batches"] = frame_batches
        config["frame_cache_buckets"] = frame_cache_buckets
    write_json(args.output / "decoder-graph.json", config)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--frames", nargs="+", type=int)
    parser.add_argument("--layers-per-stage", type=int)
    parser.add_argument("--split-at-taps", action="store_true")
    parser.add_argument("--legacy-timestamp-asset", action="store_true")
    parser.add_argument("--no-per-lane-controls", dest="per_lane_controls", action="store_false")
    parser.add_argument("--batched-all-frames", action="store_true")
    parser.set_defaults(per_lane_controls=True)
    parser.add_argument("--precision", choices=["w8a16", "fp16"], default="w8a16")
    parser.add_argument("--encoder-precision", choices=["w8a16", "fp16"])
    parser.add_argument("--batches", nargs="+", type=int)
    parser.add_argument("--caches", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--scalar-caches", nargs="+", type=int)
    parser.add_argument("--part", choices=["all", "encoder", "decoder"], default="all")
    parser.add_argument("--only-asset", action="append")
    args = parser.parse_args()
    args.frames = args.frames or [448]
    args.batches = args.batches or [1, 4, 16]
    args.layers_per_stage = args.layers_per_stage or (24 if args.model == "nano" else 16)
    if args.frames != sorted(set(args.frames)) or any(f <= 0 or f > 448 or f % 32 for f in args.frames):
        parser.error("frames must be increasing multiples of 32 in 32..448")
    if args.batches != sorted(set(args.batches)) or args.batches[0] != 1 or args.batches[-1] > 32:
        parser.error("decoder batches must start at 1 and increase to at most 32")
    if (args.caches != sorted(set(args.caches)) or args.caches[-1] != 512
            or any(size < 32 or size % 32 for size in args.caches)):
        parser.error("decoder caches must be increasing multiples of 32 ending at 512")
    args.encoder_precision = args.encoder_precision or args.precision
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
    boundaries = stage_boundaries(
        enc.num_hidden_layers, args.layers_per_stage,
        head.word_timestamp_layer, head.word_boundary_layer,
        split_at_taps=args.split_at_taps,
    )
    ts_stage = stage_for_layer(boundaries, head.word_timestamp_layer)
    bd_stage = stage_for_layer(boundaries, head.word_boundary_layer)
    ts_output = "timestamp_hidden" if head.word_timestamp_layer + 1 < boundaries[ts_stage + 1] else "hidden"
    bd_output = "boundary_hidden" if head.word_boundary_layer + 1 < boundaries[bd_stage + 1] else "hidden"
    repository, revision = MODELS[args.model]
    blank = processor.alignment_tokenizer.convert_tokens_to_ids("▁")
    args.output.mkdir(parents=True, exist_ok=True)
    alignment_meta = dict(
        timestamp_stage=ts_stage,
        boundary_stage=bd_stage,
        classes=head.vocab_size, blank=blank, window=processor.word_boundary_window_frames,
        penalty=processor.word_boundary_penalty, minimum_duration=processor.word_boundary_min_duration_frames,
    )
    if ts_output != "hidden":
        alignment_meta["timestamp_output"] = ts_output
    if bd_output != "hidden":
        alignment_meta["boundary_output"] = bd_output
    if not args.legacy_timestamp_asset:
        alignment_meta["timestamp_projection"] = "host_f16"
    metadata = dict(
        format="cohere-transcribe-coreai-v2", repository=repository, revision=revision,
        frame_buckets=args.frames, stage_boundaries=boundaries, precision=args.encoder_precision,
        maximum_chunk_seconds=min(35, (args.frames[-1] * 8 - 1) / 100),
        dither=processor.feature_extractor.dither, encoder_width=enc.hidden_size,
        decoder_width=dec.hidden_size, decoder_layers=dec.num_hidden_layers, vocabulary_size=dec.vocab_size,
        eos_id=dec.eos_token_id, decoder_max_positions=args.caches[-1],
        generation=dict(sampler="greedy", provenance="upstream processor examples and qualification fixtures"),
        alignment=alignment_meta,
    )
    text_assets(args, model, processor, pcm, metadata)
    if args.part != "decoder":
        export_encoder(args, model, processor, data, boundaries)
    if args.part != "encoder":
        export_decoder(args, model)
    print(f"Exported {args.model} in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
