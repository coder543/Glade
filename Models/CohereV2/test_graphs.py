import unittest

import torch

from graphs import attend, sequence_attention


class SequenceAttentionTests(unittest.TestCase):
    def test_causal_and_acoustic_masks_match_scalar_steps(self):
        generator = torch.Generator().manual_seed(318)
        positions = 6
        query = torch.randn(1, 64, 1, positions, generator=generator)
        for heads, frames in [(4, positions), (8, 17)]:
            with self.subTest(kv_heads=heads):
                key = torch.randn(1, heads * 8, 1, frames, generator=generator)
                value = torch.randn(1, heads * 8, 1, frames, generator=generator)
                keys = torch.arange(frames)[:, None]
                allowed = (keys <= torch.arange(positions) if frames == positions
                           else keys < frames - 3)
                mask = ((~allowed).float() * -40000)[None, :, None, :]
                result = sequence_attention(query, key, value, mask, heads)
                expected = []
                for i in range(positions):
                    step_mask = mask[..., i:i + 1] if frames == positions else mask
                    expected.append(attend(query[..., i:i + 1], key, value, step_mask, 8, heads))
                torch.testing.assert_close(result, torch.cat(expected, dim=-1))
