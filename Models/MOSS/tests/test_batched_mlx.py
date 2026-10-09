"""Small, model-free checks for padding, cache compaction and delay state."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx_audio.lm.models.cache import KVCache, make_prompt_cache
from mlx_audio.lm.models.qwen3 import ModelArgs, Qwen3Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batched_mlx import compact_cache, generate_batch, merge_caches, prefill


class SmallModel:
    def __init__(self):
        self.language_model = Qwen3Model(ModelArgs(
            model_type='qwen3', hidden_size=64, num_hidden_layers=2, intermediate_size=128,
            num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=64,
            num_key_value_heads=2, max_position_embeddings=40960, rope_theta=1000000,
            head_dim=16, tie_word_embeddings=False))

    def make_cache(self):
        return make_prompt_cache(self.language_model)

    def _build_inputs_embeds(self, ids):
        return self.language_model.embed_tokens(ids[..., 0])


class ScriptedLanguage:
    args = SimpleNamespace(max_position_embeddings=40960)

    def __call__(self, inputs, cache, input_embeddings):
        keys, _ = cache[0].update_and_fetch(input_embeddings[:, None], input_embeddings[:, None])
        tokens = keys[:, 0, :, 0]
        count = mx.sum(tokens == 6, axis=-1)
        marker = mx.max(tokens, axis=-1)
        last = input_embeddings[:, -1, 0]
        return mx.stack([last, count, marker], axis=-1)[:, None].astype(mx.float32)


class ScriptedModel:
    language_model = ScriptedLanguage()
    config = SimpleNamespace(n_vq=2, audio_vocab_size=4, audio_pad_code=4,
                             pad_token_id=0, im_start_token_id=1, im_end_token_id=2,
                             audio_start_token_id=5, audio_assistant_gen_slot_token_id=6,
                             audio_assistant_delay_slot_token_id=7, audio_end_token_id=8)

    def make_cache(self):
        return [KVCache()]

    def _build_inputs_embeds(self, ids):
        return ids[..., :1].astype(mx.float32)

    def _set_logits_to_neg_inf(self, logits, blocked):
        mask = mx.any(mx.arange(logits.shape[-1])[:, None] == mx.array(blocked), axis=-1)
        return mx.where(mask, -mx.inf, logits)


class ScriptedHeads:
    def control(self, hidden):
        delayed = hidden[..., 1] >= hidden[..., 2] - 100
        return mx.stack([~delayed, delayed], axis=-1).astype(mx.float32) * 10

    def full_text(self, hidden):
        token = mx.where(hidden[..., 0] == 8, 2, 5)
        return (mx.arange(110) == token[..., None]).astype(mx.float32) * 10

    def audio(self, hidden):
        return mx.broadcast_to(mx.array([0., 10., 0., 0., -mx.inf] * 2), (*hidden.shape[:2], 10))


class BatchTests(unittest.TestCase):
    def test_ragged_cache_matches_independent_rope_positions(self):
        mx.random.seed(12)
        model = SmallModel()
        prompts = [mx.array([[1], [2], [3]]), mx.array([[4], [5], [6], [7], [8], [9]])]
        prefills = [prefill(model, p, chunk_size=2) for p in prompts]
        merged = merge_caches([p[1] for p in prefills])
        ids = mx.array([[[10]], [[11]]])
        embed = model._build_inputs_embeds(ids)
        actual = model.language_model(ids[..., 0], cache=merged, input_embeddings=embed)
        expected = mx.concatenate([model.language_model(ids[i:i+1, ..., 0], cache=p[1],
                                                        input_embeddings=embed[i:i+1])
                                   for i, p in enumerate(prefills)])
        mx.eval(actual, expected)
        self.assertLess(float(mx.max(mx.abs(actual - expected)).item()), 1e-5)
        compacted = compact_cache(merged, [1])
        next_ids = mx.array([[[12]]])
        next_embed = model._build_inputs_embeds(next_ids)
        actual = model.language_model(next_ids[..., 0], cache=compacted, input_embeddings=next_embed)
        expected = model.language_model(next_ids[..., 0], cache=prefills[1][1], input_embeddings=next_embed)
        self.assertLess(float(mx.max(mx.abs(actual - expected)).item()), 1e-5)

    def test_finished_lane_is_removed_without_changing_other_lane(self):
        model, heads = ScriptedModel(), ScriptedHeads()
        prompts = [mx.array([[101, 4, 4]]), mx.array([[0, 4, 4], [0, 4, 4], [104, 4, 4]])]
        together = generate_batch(model, heads, prompts, 40, do_sample=False)
        separate = [generate_batch(model, heads, [p], 40, do_sample=False) for p in prompts]
        self.assertTrue(all(g.completed for g in together.generations))
        self.assertIn(1, together.active_lanes)
        self.assertIn(2, together.active_lanes)
        for actual, expected in zip(together.generations, separate):
            self.assertEqual(actual.sequence.tolist(), expected.generations[0].sequence.tolist())

    def test_budget_failure_is_per_lane_and_partial_output_is_marked(self):
        prompts = [mx.array([[101, 4, 4]]), mx.array([[104, 4, 4]])]
        result = generate_batch(ScriptedModel(), ScriptedHeads(), prompts, [4, 40], do_sample=False)
        self.assertFalse(result.generations[0].completed)
        self.assertEqual(result.generations[0].generated_positions, 4)
        self.assertTrue(result.generations[1].completed)


if __name__ == '__main__':
    unittest.main()
