import unittest

import torch

from graphs import SwiGLU, attend, rotary, sequence_attention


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

    def test_per_lane_controls_match_independent_scalar_lanes(self):
        generator = torch.Generator().manual_seed(42)
        lanes, cache = 4, 16
        steps = [0, 3, 7, 12]
        query = torch.randn(1, 64, 1, lanes, generator=generator)
        k_new = torch.randn(1, 32, 1, lanes, generator=generator)
        v_new = torch.randn(1, 32, 1, lanes, generator=generator)
        key_cache = torch.randn(1, 32, lanes, cache, generator=generator)
        val_cache = torch.randn(1, 32, lanes, cache, generator=generator)
        cos = torch.randn(1, 1, 4, 1, lanes, generator=generator)
        sin = torch.randn(1, 1, 4, 1, lanes, generator=generator)
        write = torch.zeros(1, 1, lanes, cache)
        mask = torch.full((1, cache, 1, lanes), -40000.0)
        for lane, step in enumerate(steps):
            write[0, 0, lane, step] = 1.0
            mask[0, :step + 1, 0, lane] = 0.0

        q_rot = rotary(query, cos, sin, 8)
        k_rot = rotary(k_new, cos, sin, 4)
        k_batched = key_cache * (1 - write) + k_rot.transpose(2, 3) * write
        v_batched = val_cache * (1 - write) + v_new.transpose(2, 3) * write
        out_batched = attend(q_rot, k_batched, v_batched, mask, 8, 4)

        for lane, step in enumerate(steps):
            q_s = rotary(query[..., lane:lane + 1], cos[..., lane:lane + 1], sin[..., lane:lane + 1], 8)
            k_s = rotary(k_new[..., lane:lane + 1], cos[..., lane:lane + 1], sin[..., lane:lane + 1], 4)
            w_s = write[:, :, lane:lane + 1, :]
            k_c = key_cache[:, :, lane:lane + 1, :] * (1 - w_s) + k_s.transpose(2, 3) * w_s
            v_c = val_cache[:, :, lane:lane + 1, :] * (1 - w_s) + v_new[..., lane:lane + 1].transpose(2, 3) * w_s
            out_s = attend(q_s, k_c, v_c, mask[..., lane:lane + 1], 8, 4)
            torch.testing.assert_close(out_batched[..., lane:lane + 1], out_s)
            torch.testing.assert_close(k_batched[:, :, lane:lane + 1, :], k_c)
            torch.testing.assert_close(v_batched[:, :, lane:lane + 1, :], v_c)

    def test_swiglu_power_of_two_rescale_matches_unscaled(self):
        class Source(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = torch.nn.Linear(16, 32, bias=False)
                self.up_proj = torch.nn.Linear(16, 32, bias=False)
                self.down_proj = torch.nn.Linear(32, 16, bias=True)

        class Norm:
            variance_epsilon = 1e-5
            weight = torch.ones(16)

        torch.manual_seed(7)
        source = Source()
        x = torch.randn(1, 16, 1, 8)
        unscaled = SwiGLU(source, Norm(), scale=1.0)
        rescaled = SwiGLU(source, Norm(), scale=1 / 64)
        torch.testing.assert_close(rescaled(x), unscaled(x), atol=1e-5, rtol=1e-5)
