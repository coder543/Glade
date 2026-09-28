"""Qualify against the pinned source, then export one native diarization policy.

Run with the isolated Transformers source path recorded in README.md. Fixtures
exercise warmup, FIFO overflow and speaker-cache compression with real audio.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import soundfile as sf
import torch
from torch.nn import functional as F

from ane import Encoder, compress, linear
from reference import load, audio_chunks, REPOSITORY, REVISION, TRANSFORMERS_COMMIT, PROFILES


def rms(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-12))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='fp16')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--query-tile', type=int, default=0)
    parser.add_argument('--fused-qkv', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, processor = load(args.checkpoint, args.profile)
    pcm, rate = sf.read(args.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:round(args.seconds*rate)]
    new_frames = PROFILES[args.profile]
    capacity = ((264+40+new_frames+4+31)//32)*32
    assert args.query_tile >= 0
    module = Encoder(model, capacity, args.query_tile, args.fused_qkv).eval()
    project = linear(model.model.audio_tower.embedder.projection).eval()
    captures = []
    def capture(module, inputs, kwargs, output):
        captures.append((kwargs['inputs_embeds'].detach().clone(), output.last_hidden_state.detach().clone()))
    hook = model.model.register_forward_hook(capture, with_kwargs=True)
    cache = None
    fixtures = []
    all_logits = []
    for index, inputs in enumerate(audio_chunks(processor, pcm)):
        output = model(**inputs, speaker_cache=cache)
        cache = output.speaker_cache
        # A short first-and-last input selects the official offline path. The
        # same profile is configured there; it still emits exactly one call.
        assert len(captures) == 1, (index, len(captures))
        hidden, source_hidden = captures.pop()
        expected = model.classifier(source_hidden)
        valid_count = hidden.shape[1]
        x = F.pad(hidden.transpose(1, 2).unsqueeze(2), (0, capacity-valid_count))
        valid = torch.zeros(1, 1, 1, capacity); valid[..., :valid_count] = 1
        actual = module(x, valid).permute(0, 3, 2, 1).reshape(1, capacity*8, 8)[:, :valid_count*8]
        error = rms(actual, expected)
        assert error < 1e-4, (index, error)
        mel = inputs.input_features
        stack = F.pad(mel, (0, 0, 0, -mel.shape[1] % 8)).reshape(1, -1, 1024)
        projected = project(stack.transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)
        projection_error = rms(projected, model.model.audio_tower.embedder(mel))
        assert projection_error < 1e-5
        # Keep a small but diverse set for native numerical replay.
        if index in [0, 1, 2, 4, 8, 12, 16, 20]:
            x.half().numpy().tofile(args.output/f'hidden-{index}.f16')
            expected.numpy().tofile(args.output/f'expected-{index}.f32')
            fixtures.append(dict(index=index, valid_positions=valid_count,
                source_relative_rms=error, compressed=cache.is_compressed if cache else False))
        all_logits.append(output.logits)
        print('Source/authoring', index, valid_count, 'relative RMS', error,
              'compressed', cache.is_compressed if cache else False, flush=True)
    hook.remove()
    joined = torch.cat(all_logits, 1)
    joined.numpy().tofile(args.output/'reference-logits.f32')
    processor.feature_extractor.mel_filters.numpy().tofile(args.output/'mel-filter.f32')
    torch.hann_window(400, periodic=False).numpy().tofile(args.output/'window.f32')
    model.silence_embeds.float().numpy().tofile(args.output/'silence.f32')
    metadata = dict(format='nemotron3-diarization-coreai-v1', repository=REPOSITORY,
        revision=REVISION, transformers_commit=TRANSFORMERS_COMMIT, profile=args.profile,
        precision=args.precision, chunk_frames=new_frames, right_context_frames=4,
        speaker_cache_frames=264, fifo_frames=40, cache_update_frames=40,
        encoder_capacity=capacity, embedding_capacity=new_frames+4,
        hidden_size=512, speakers=8, subsampling_factor=8, sample_rate=16000,
        hop_samples=160, prediction_score_threshold=0.25, latest_frames_score_boost=0.05,
        strong_boost_rate=0.75, weak_boost_rate=1.5, min_positive_scores_rate=0.5,
        silence_frames_per_speaker=1, query_tile=args.query_tile, fused_qkv=args.fused_qkv)
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'reference.json').write_text(json.dumps(dict(samples=len(pcm),
        frames=joined.shape[1], fixtures=fixtures, segments=processor.extract_speaker_dict(joined),
        cache_compressed=cache.is_compressed if cache else False), indent=2)+'\n')
    if args.validate_only:
        return
    from coreai_torch import TorchConverter, get_decomp_table
    module = compress(copy.deepcopy(module), (x, valid), args.precision)
    start = time.perf_counter()
    inputs = (x.half(), valid.half())
    exported = torch.export.export(module, inputs).run_decompositions(get_decomp_table())
    converter = TorchConverter()
    converter.add_exported_program(exported, input_names=['hidden', 'valid'], output_names=['logits'])
    program = converter.to_coreai(); program.optimize(); program.save_asset(args.output/'encoder.aimodel')
    print('Saved encoder, authoring seconds', time.perf_counter()-start, flush=True)
    project.half()
    stacked = torch.zeros(1, 1024, 1, new_frames+4, dtype=torch.float16)
    exported = torch.export.export(project, (stacked,)).run_decompositions(get_decomp_table())
    converter = TorchConverter()
    converter.add_exported_program(exported, input_names=['stacked'], output_names=['hidden'])
    program = converter.to_coreai(); program.optimize(); program.save_asset(args.output/'embedding.aimodel')
    print('Saved embedding', flush=True)


if __name__ == '__main__':
    main()
