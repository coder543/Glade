"""Batched MOSS decoding with independent delay state and bounded KV history.

Each text unit has its own prompt, attention history and stopping condition.
Prefill is chunked without resetting context; decode shares weight reads across
units. Finished lanes leave the batch immediately. This is dynamic compaction,
not continuous admission of new requests into a running batch.
"""
from dataclasses import dataclass
import time

import mlx.core as mx
from mlx_audio.lm.models.cache import BatchKVCache
from mlx_audio.tts.models.moss_tts.sampling import sample_token


@dataclass
class Generation:
    prefix_positions: int
    sequence: mx.array
    generated_positions: int
    completed: bool


@dataclass
class BatchResult:
    generations: list[Generation]
    prefill_seconds: float
    decode_seconds: float
    step_seconds: list[float]
    active_lanes: list[int]


def prefill(model, prompt, chunk_size=128):
    if chunk_size < 1:
        raise ValueError("Prefill chunk size must be positive")
    cache = model.make_cache()
    for start in range(0, prompt.shape[0], chunk_size):
        current = prompt[None, start:start + chunk_size]
        embedding = model._build_inputs_embeds(current)
        hidden = model.language_model(mx.zeros(current.shape[:2], dtype=mx.int32),
                                      cache=cache, input_embeddings=embedding)
        mx.eval(hidden, [state.state for state in cache])
    return hidden[:, -1:], cache


def merge_caches(caches):
    if len(caches) == 1:
        return caches[0]
    return [BatchKVCache.merge(list(layer)) for layer in zip(*caches)]


def compact_cache(cache, indices):
    for state in cache:
        state.filter(mx.array(indices, dtype=mx.int32))
    if len(indices) == 1:
        # Return to the ordinary single-lane attention kernel for the tail.
        return [state.extract(0) for state in cache]
    return cache


def generate_batch(model, heads, prompts, max_new_tokens=5000, *, prefill_chunk_size=128,
                   progress=None, do_sample=True):
    if not prompts:
        raise ValueError("MOSS needs at least one prompt")
    limits = ([int(max_new_tokens)] * len(prompts) if isinstance(max_new_tokens, int)
              else list(max_new_tokens))
    if len(limits) != len(prompts) or any(n <= 0 for n in limits):
        raise ValueError("Each MOSS lane needs a positive generation budget")
    context = model.language_model.args.max_position_embeddings
    if any(p.shape[0] + n > context for p, n in zip(prompts, limits)):
        raise ValueError("MOSS prompt plus generation budget exceeds native context")
    c = model.config
    nq = c.n_vq
    states = []
    for prompt in prompts:
        if prompt.ndim != 2 or prompt.shape[0] == 0 or prompt.shape[1] != nq + 1:
            raise ValueError("MOSS prompts must have shape [positions, 33]")
        text = prompt[:, 0].tolist()
        starts = [i for i, token in enumerate(text) if token == c.audio_start_token_id]
        in_audio = bool(starts and text[-1] in (c.audio_start_token_id, c.audio_assistant_gen_slot_token_id))
        begin = max((i for i, token in enumerate(text) if token == c.im_start_token_id),
                    default=len(text) - 3) + 3
        states.append(dict(audio_length=len(text) - starts[-1] if in_audio else 0,
                           delay=None, in_audio=in_audio, begin=begin, rows=[], completed=False))

    start = time.perf_counter()
    prefills = [prefill(model, p, prefill_chunk_size) for p in prompts]
    hidden = mx.concatenate([h for h, _ in prefills], axis=0)
    cache = merge_caches([state for _, state in prefills])
    mx.eval(hidden, [state.state for state in cache])
    del prefills
    prefill_seconds = time.perf_counter() - start
    active = list(range(len(prompts)))
    timings = []
    active_counts = []
    decode_start = time.perf_counter()
    while active:
        step_start = time.perf_counter()
        active_counts.append(len(active))
        text_tokens = [None] * len(active)
        control_lanes, text_lanes = [], []
        for lane, original in enumerate(active):
            state = states[original]
            delay = state['delay']
            if delay is not None and delay < nq:
                text_tokens[lane] = c.audio_assistant_delay_slot_token_id
            elif delay == nq:
                text_tokens[lane] = c.audio_end_token_id
                state['in_audio'] = False
            elif state['in_audio']:
                control_lanes.append(lane)
            else:
                text_lanes.append(lane)
        if control_lanes:
            logits = heads.control(hidden[mx.array(control_lanes)])[:, 0] / 1.5
            for index, lane in enumerate(control_lanes):
                if not states[active[lane]]['rows']:
                    logits = logits.at[index, 1].add(-mx.inf)
            selected = sample_token(logits, top_p=1.0, top_k=50, do_sample=do_sample).tolist()
            for lane, token in zip(control_lanes, selected):
                text_tokens[lane] = (c.audio_assistant_gen_slot_token_id,
                                     c.audio_assistant_delay_slot_token_id)[token]
        if text_lanes:
            logits = heads.full_text(hidden[mx.array(text_lanes)])[:, 0] / 1.5
            blocked = [c.pad_token_id, c.audio_assistant_gen_slot_token_id,
                       c.audio_assistant_delay_slot_token_id, c.audio_end_token_id]
            logits = model._set_logits_to_neg_inf(logits, blocked)
            for index, lane in enumerate(text_lanes):
                if len(states[active[lane]]['rows']) <= nq:
                    logits = logits.at[index, c.im_end_token_id].add(-mx.inf)
            selected = sample_token(logits, top_p=1.0, top_k=50, do_sample=do_sample).tolist()
            for lane, token in zip(text_lanes, selected):
                text_tokens[lane] = token

        lane_indices, code_indices = [], []
        for lane, original in enumerate(active):
            state = states[original]
            for codebook in range(nq):
                if state['audio_length'] > codebook and (state['delay'] is None or codebook >= state['delay']):
                    lane_indices.append(lane)
                    code_indices.append(codebook)
        audio = mx.full((len(active), nq), c.audio_pad_code, dtype=mx.int32)
        if lane_indices:
            logits = heads.audio(hidden)[:, 0].reshape(len(active), nq, c.audio_vocab_size + 1)
            lanes, codes = mx.array(lane_indices), mx.array(code_indices)
            selected = sample_token(logits[lanes, codes, :c.audio_vocab_size] / 1.7,
                                    top_p=0.8, top_k=25, do_sample=do_sample)
            audio = audio.at[lanes, codes].add(selected - c.audio_pad_code)
        current = mx.concatenate([mx.array(text_tokens, dtype=mx.int32)[:, None], audio], axis=1)[:, None]
        mx.eval(current)
        remaining = []
        for lane, original in enumerate(active):
            state = states[original]
            token = text_tokens[lane]
            state['rows'].append(current[lane])
            if token == c.audio_start_token_id:
                state['in_audio'] = True
            if token in (c.audio_start_token_id, c.audio_assistant_gen_slot_token_id,
                         c.audio_assistant_delay_slot_token_id):
                state['audio_length'] += 1
            if token == c.audio_end_token_id:
                state['audio_length'] = 0
            if state['delay'] is None and token == c.audio_assistant_delay_slot_token_id:
                state['delay'] = 0
            if state['delay'] is not None:
                state['delay'] += 1
                if state['delay'] > nq:
                    state['delay'] = None
            state['completed'] = token == c.im_end_token_id
            if not state['completed'] and len(state['rows']) < limits[original]:
                remaining.append(lane)
        if remaining:
            if len(remaining) < len(active):
                cache = compact_cache(cache, remaining)
                current = current[mx.array(remaining)]
            active = [active[i] for i in remaining]
            embedding = model._build_inputs_embeds(current)
            hidden = model.language_model(mx.zeros(current.shape[:2], dtype=mx.int32),
                                          cache=cache, input_embeddings=embedding)[:, -1:]
            mx.eval(hidden)
        else:
            active = []
        timings.append(time.perf_counter() - step_start)
        if progress and (len(timings) % 100 == 0 or not active):
            progress(len(timings), len(active), timings[-1])
    decode_seconds = time.perf_counter() - decode_start
    results = []
    for prompt, state in zip(prompts, states):
        sequence = mx.concatenate([prompt[state['begin']:], *state['rows']], axis=0)
        results.append(Generation(prompt.shape[0] - state['begin'], sequence,
                                  len(state['rows']), state['completed']))
    mx.eval([r.sequence for r in results])
    return BatchResult(results, prefill_seconds, decode_seconds, timings, active_counts)
