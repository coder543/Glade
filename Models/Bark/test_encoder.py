import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Parakeet'))
from ane import Convolution
from .encoder import MaskedConvolution


class BarkConvolutionTests(unittest.TestCase):
    def test_pre_glu_mask_preserves_all_outputs_for_binary_masks(self):
        torch.set_num_threads(2)
        torch.manual_seed(421)
        channels = 16
        source = SimpleNamespace(
            pointwise_conv1=nn.Conv1d(channels, channels * 2, 1, bias=False),
            depthwise_conv=nn.Conv1d(channels, channels, 9, padding=4, groups=channels),
            pointwise_conv2=nn.Conv1d(channels, channels, 1),
            norm=nn.BatchNorm1d(channels))
        norm = nn.LayerNorm(channels)
        with torch.no_grad():
            norm.bias.uniform_(-1, 1)
        original = Convolution(source, norm).eval()
        x = torch.randn(1, channels, 1, 48)
        with torch.inference_mode():
            for explicit_depthwise in [False, True]:
                masked = MaskedConvolution(source, norm, explicit_depthwise).eval()
                for length in [0, 1, 23, 47, 48]:
                    with self.subTest(explicit_depthwise=explicit_depthwise, length=length):
                        valid = (torch.arange(48) < length).float()[None, None, None, :]
                        torch.testing.assert_close(masked(x, valid), original(x, valid), rtol=1e-6, atol=1e-6)

    def test_biased_projection_is_rejected(self):
        source = SimpleNamespace(
            pointwise_conv1=nn.Conv1d(4, 8, 1),
            depthwise_conv=nn.Conv1d(4, 4, 9, padding=4, groups=4),
            pointwise_conv2=nn.Conv1d(4, 4, 1), norm=nn.BatchNorm1d(4))
        with self.assertRaisesRegex(ValueError, 'bias-free'):
            MaskedConvolution(source, nn.LayerNorm(4))


if __name__ == '__main__':
    unittest.main()
