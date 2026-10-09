"""Budgeted long-text MOSS synthesis with batched GPU language generation.

Waveform decoding can use the qualified GPU control or public Core AI assets.
All outputs and retry evidence are written to the explicitly supplied directory.
"""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Models/MOSS'))
from budget import BudgetPolicy, Planner, kv_cache_bytes


async def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--text-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--language', default='English')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=5000)
    parser.add_argument('--target-seconds', type=float, default=300)
    parser.add_argument('--max-kv-gib', type=float, default=2)
    parser.add_argument('--memory-limit-gib', type=float, default=10)
    parser.add_argument('--codec', type=Path, help='Use these ANE assets instead of the GPU codec')
    parser.add_argument('--memory-library', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.text_file.read_text()
    policy = BudgetPolicy(max_new_tokens=args.max_tokens, target_seconds=args.target_seconds)
    planner = Planner([source], policy)
    initial = planner.next_batch(args.batch_size)
    if not initial:
        raise ValueError('Input contains no text')
    plan = dict(policy=asdict(policy), initial_units=[dict(order=u.order, text=u.text) for u in planner.pending])
    (args.output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print('Initial plan:', len(planner.pending), 'units; target', policy.target_positions,
          'positions; hard generation limit', policy.max_new_tokens, flush=True)
    if args.plan_only:
        return

    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.models.moss_tts.processor import apply_de_delay_pattern
    from batched_mlx import generate_batch
    from optimized_mlx import optimize
    from text import load_processor, prompt_for_text
    from mlx_control import load_control, decode_wave

    memory_limit = int(args.memory_limit_gib * 1024 ** 3)
    mx.set_memory_limit(memory_limit)
    mx.set_cache_limit(128 * 1024 ** 2)
    sampler = None
    if args.memory_library:
        from memory import MemorySampler
        sampler = MemorySampler(args.memory_library)
    start = time.perf_counter()
    model, gpu_codec = load_control(args.model, 'rescaled-fp16', with_codec=args.codec is None)
    heads = optimize(model, 'rescaled-fp16')
    processor = load_processor(args.model)
    decoder = None
    if args.codec:
        from codec_coreai import Decoder
        decoder = Decoder(args.codec)
        await decoder.prepare()
    preparation = time.perf_counter() - start
    mx.clear_cache()
    mx.random.seed(args.seed)
    print('Prepared in', round(preparation, 2), 'seconds', flush=True)
    started = time.perf_counter()
    units, batches = [], []
    prompt_cache = {}
    while planner.pending:
        batch = planner.next_batch(args.batch_size)
        for unit in batch:
            prompt_cache.setdefault(unit.order, prompt_for_text(processor, unit.text, args.language))
        prompts = [prompt_cache[u.order] for u in batch]
        limits = [policy.generation_limit(u.text) for u in batch]
        if any(p.shape[0] + n > model.language_model.args.max_position_embeddings for p, n in zip(prompts, limits)):
            for unit, prompt, limit in zip(batch, prompts, limits):
                if prompt.shape[0] + limit > model.language_model.args.max_position_embeddings:
                    planner.split(unit)
                    prompt_cache.pop(unit.order, None)
            continue
        # Account for the widest rectangular cache, including prompt padding.
        # Leave workspace beyond model allocations; no full checkpoint copies.
        allowed = min(int(args.max_kv_gib * 1024 ** 3),
                      memory_limit - mx.get_active_memory() - 512 * 1024 ** 2)
        while kv_cache_bytes([p.shape[0] for p in prompts], limits) > allowed:
            if len(batch) == 1:
                raise MemoryError('One MOSS unit exceeds the configured KV allocation budget')
            batch, prompts, limits = batch[:-1], prompts[:-1], limits[:-1]
        cache_bound = kv_cache_bytes([p.shape[0] for p in prompts], limits)
        print('Batch', len(batches), 'lanes', len(batch), 'prompt lengths', [p.shape[0] for p in prompts],
              'KV upper bound MiB', round(cache_bound / 1024 ** 2), flush=True)
        result = generate_batch(model, heads, prompts, limits,
                                progress=lambda step, lanes, seconds: print(
                                    'Position', step, 'active lanes', lanes,
                                    'last step ms', round(seconds * 1000, 1), flush=True))
        row = dict(lanes=len(batch), orders=[u.order for u in batch],
                   prompt_positions=[p.shape[0] for p in prompts], generation_limits=limits,
                   kv_cache_upper_bound_bytes=cache_bound, prefill_seconds=result.prefill_seconds,
                   decode_seconds=result.decode_seconds, active_lanes=result.active_lanes,
                   step_seconds=result.step_seconds,
                   positions=[g.generated_positions for g in result.generations],
                   completed=[g.completed for g in result.generations])
        batches.append(row)
        for unit, generated in zip(batch, result.generations):
            if generated.completed:
                codes = np.array(apply_de_delay_pattern(generated.sequence[:, 1:]))
                codes = codes[np.any(codes != 1024, axis=1)].astype(np.int32)
                if codes.size == 0 or np.any((codes < 0) | (codes >= 1024)):
                    raise RuntimeError('Completed MOSS output contains invalid audio codes')
                name = 'unit-' + '-'.join(map(str, unit.order))
                np.save(args.output / (name + '-codes.npy'), codes)
                codec_start = time.perf_counter()
                if decoder:
                    waveform, _ = await decoder.decode(codes)
                else:
                    waveform = np.array(decode_wave(gpu_codec, mx.array(codes), 'fp16'))
                codec_seconds = time.perf_counter() - codec_start
                sf.write(args.output / (name + '.wav'), waveform, 24000, subtype='FLOAT')
                units.append(dict(order=unit.order, text=unit.text, file=name + '.wav',
                                  positions=generated.generated_positions, audio_seconds=len(waveform) / 24000,
                                  codec_seconds=codec_seconds))
            planner.record(unit, generated.generated_positions, generated.completed)
            if generated.completed or unit not in planner.pending:
                prompt_cache.pop(unit.order, None)
        del result
        mx.clear_cache()
        (args.output / 'progress.json').write_text(json.dumps(dict(units=units, batches=batches,
                                                                  events=planner.events), indent=2) + '\n')
    synthesis = time.perf_counter() - started
    units.sort(key=lambda unit: unit['order'])
    if ''.join(unit['text'] for unit in units) != source:
        raise AssertionError('MOSS synthesis did not preserve the complete source text')
    # Stream concatenation to disk instead of retaining all waveform copies.
    with sf.SoundFile(args.output / 'generated.wav', 'w', samplerate=24000, channels=1, subtype='FLOAT') as output:
        for unit in units:
            for block in sf.blocks(args.output / unit['file'], blocksize=24000 * 8, dtype='float32'):
                output.write(block)
    duration = sum(u['audio_seconds'] for u in units)
    report = dict(policy=asdict(policy), batch_size=args.batch_size, codec='ane' if decoder else 'gpu',
                  preparation_seconds=preparation, synthesis_seconds=synthesis, audio_seconds=duration,
                  rtfx=duration / synthesis, source_characters=len(source), units=units, batches=batches,
                  events=planner.events, peak_mlx_allocated_bytes=mx.get_peak_memory())
    if sampler:
        report['memory_peak'] = sampler.finish()
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('units', 'batches', 'events')}, indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(run())
