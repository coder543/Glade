import unittest
from run_device import validate_qwen_calls


class QwenTraceCallTests(unittest.TestCase):
    def test_unexpected_stage_is_rejected(self):
        with self.assertRaises(AssertionError):
            validate_qwen_calls({'context_capacity': 1024},
                {'text_0/prefill': [1]},
                {'text_0 prefill': {'calls': 1}, 'unknown graph': {'calls': 1}})

    def test_regular_entries_remain_separate(self):
        validate_qwen_calls({'context_capacity': 1024},
            {'text_0/prefill': [1], 'text_0/decode_1_context_512': [1]*3},
            {'text_0 prefill': {'calls': 1}, 'text_0 decode_1_context_512': {'calls': 3}})

    def test_shared_prefill_and_decode_include_both_cache_buckets(self):
        metadata = {'text_block_size': 64, 'decoder_context_buckets': [512,1024], 'context_capacity': 1024}
        timings = {'text_0/prefill': [1]*5, 'text_0/decode': [1]*43}
        observed = {'text_0 context_512': {'calls': 40}, 'text_0 context_1024': {'calls': 8}}
        validate_qwen_calls(metadata, timings, observed)
        observed['text_0 context_1024']['calls'] -= 1
        with self.assertRaises(AssertionError):
            validate_qwen_calls(metadata, timings, observed)

    def test_shared_batched_decoder_is_independent(self):
        metadata = {'text_block_size': 64, 'decoder_context_buckets': [512,1024], 'context_capacity': 1024}
        timings = {'text_0/prefill': [1]*5, 'text_0/decode_8_context_512': [1]*43, 'head/batch_8': [1]*44}
        observed = {'text_0 context_512': {'calls': 5}, 'text_0 decode_8_context_512': {'calls': 43}, 'head batch_8': {'calls': 44}}
        validate_qwen_calls(metadata, timings, observed)
        observed['text_0 decode_8_context_512']['calls'] = 42
        with self.assertRaises(AssertionError):
            validate_qwen_calls(metadata, timings, observed)


if __name__ == '__main__':
    unittest.main()
