"""Exact-work decode scaling and ragged-batch numerical qualification."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Models/MOSS'))


def main():
    import mlx.core as mx
    import numpy as np
    from batched_mlx import merge_caches, prefill
    from mlx_control import load_control
    from optimized_mlx import optimize
    from text import load_processor, prompt_for_text
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--long-fixture', type=Path, required=True)
    parser.add_argument('--codes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--memory-library', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mx.set_memory_limit(9 * 1024 ** 3)
    mx.set_cache_limit(128 * 1024 ** 2)
    sampler = None
    if args.memory_library:
        from memory import MemorySampler
        sampler = MemorySampler(args.memory_library)
    started = time.perf_counter()
    model, _ = load_control(args.model, 'rescaled-fp16', with_codec=False)
    heads = optimize(model, 'rescaled-fp16')
    load_seconds = time.perf_counter() - started
    print('Loaded language model in', round(load_seconds, 2), 'seconds', flush=True)
    processor = load_processor(args.model)
    long_prompt = mx.array(np.load(args.long_fixture / 'prompt-ids.npy')[0])
    short_prompt = mx.array(np.load(args.fixture / 'prompt-ids.npy')[0])
    text = json.loads((args.long_fixture / 'provenance.json').read_text())['text']
    encoded = prompt_for_text(processor, text)
    if not np.array_equal(np.array(encoded), np.array(long_prompt)):
        raise AssertionError('Text frontend changed the original prompt')
    codes = np.load(args.codes)
    teacher = np.full((args.steps, 33), 1024, dtype=np.int32)
    teacher[:, 0] = model.config.audio_assistant_gen_slot_token_id
    teacher[0, 0] = model.config.audio_start_token_id
    for step in range(1, args.steps):
        for codebook in range(32):
            frame = step - codebook - 1
            if 0 <= frame < len(codes):
                teacher[step, codebook + 1] = codes[frame, codebook]
    teacher = mx.array(teacher)
    serial = []
    for prompt in (short_prompt, long_prompt):
        _, cache = prefill(model, prompt)
        values = []
        for row in teacher[:16]:
            current = row[None, None]
            hidden = model.language_model(mx.zeros((1, 1), dtype=mx.int32), cache=cache,
                                          input_embeddings=model._build_inputs_embeds(current))
            mx.eval(hidden)
            values.append(np.array(hidden.astype(mx.float32)))
        serial.append(np.concatenate(values, axis=1))
    cache = merge_caches([prefill(model, prompt)[1] for prompt in (short_prompt, long_prompt)])
    values = []
    for row in teacher[:16]:
        current = mx.broadcast_to(row[None, None], (2, 1, 33))
        hidden = model.language_model(mx.zeros((2, 1), dtype=mx.int32), cache=cache,
                                      input_embeddings=model._build_inputs_embeds(current))
        mx.eval(hidden)
        values.append(np.array(hidden.astype(mx.float32)))
    expected = np.concatenate(serial, axis=0)
    actual = np.concatenate(values, axis=1)
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    if not np.isfinite(actual).all() or error > 0.02:
        raise AssertionError(f'Ragged batch changed hidden states: {error}')
    print('Unequal-prompt hidden relative RMS:', error, flush=True)
    del cache, hidden, actual, expected, values, serial
    mx.clear_cache()
    rows = []
    for batch_size in args.batch_sizes:
        start = time.perf_counter()
        cache = merge_caches([prefill(model, long_prompt)[1] for _ in range(batch_size)])
        mx.eval([state.state for state in cache])
        prefill_seconds = time.perf_counter() - start
        times = []
        for step, row in enumerate(teacher):
            current = mx.broadcast_to(row[None, None], (batch_size, 1, 33))
            start = time.perf_counter()
            hidden = model.language_model(mx.zeros((batch_size, 1), dtype=mx.int32), cache=cache,
                                          input_embeddings=model._build_inputs_embeds(current))
            # Include both active head projections, as production decoding does.
            audio, control = heads.audio(hidden), heads.control(hidden)
            mx.eval(audio, control)
            times.append(time.perf_counter() - start)
        seconds = sum(times)
        row = dict(batch_size=batch_size, steps=args.steps, prefill_seconds=prefill_seconds,
                   seconds=seconds, median_step_seconds=statistics.median(times),
                   positions_per_second=batch_size * args.steps / seconds,
                   steady_audio_rtfx=batch_size * args.steps / 12.5 / seconds,
                   note='Teacher-forced language and head projections; excludes sampling and waveform codec')
        rows.append(row)
        print(json.dumps(row), flush=True)
        del cache, hidden, audio, control
        mx.clear_cache()
    result = dict(load_seconds=load_seconds, native_prompt_exact=True,
                  ragged_hidden_relative_rms=error, comparisons=rows,
                  peak_mlx_allocated_bytes=mx.get_peak_memory())
    if sampler:
        result['memory_peak'] = sampler.finish()
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
