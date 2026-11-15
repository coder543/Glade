"""Model-free finite-input and optional clean-style algebra checks."""
import unittest
import json
from pathlib import Path
import tempfile
import torch
from FluidSpeech.reference import FrameCleaner, fold_clean_mode
from FluidSpeech.encoder import FrameCleaner as ANEFrameCleaner
from Parakeet.reference import nemo_parameter_name
from Parakeet.reference import subsample
from Parakeet.ane import Subsampling
from FluidSpeech.source import checkpoint_mode


class FluidSpeechTests(unittest.TestCase):
    def test_mode_selection_preserves_checkpoint_and_removes_temporary_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            spec = dict(repository='FluidVoice-Labs/fluid-speech-pro', revision='test', mode='verbatim')
            marker = root / 'fluid-source.json'
            marker.write_text(json.dumps(spec))
            weights = root / 'weights'
            weights.write_bytes(b'checkpoint')
            with checkpoint_mode(root, 'verbatim') as original:
                self.assertEqual(original, root.resolve())
            with checkpoint_mode(root, 'clean') as view:
                self.assertNotEqual(view, root)
                self.assertEqual((view / 'weights').resolve(), weights)
                self.assertEqual(json.loads((view / marker.name).read_text())['mode'], 'clean')
                self.assertEqual(json.loads(marker.read_text()), spec)
            self.assertFalse(view.exists())
            self.assertEqual(weights.read_bytes(), b'checkpoint')
            with self.assertRaises(ValueError), checkpoint_mode(root, 'unknown'):
                pass

    def test_extra_padded_mel_frame_survives_subsampling_before_cleaning(self):
        from types import SimpleNamespace
        from transformers import ParakeetEncoderConfig
        from transformers.models.parakeet.modeling_parakeet import ParakeetEncoderSubsamplingConv2D
        torch.manual_seed(11)
        torch.set_num_threads(2)
        sub = ParakeetEncoderSubsamplingConv2D(ParakeetEncoderConfig(num_mel_bins=128))
        source = SimpleNamespace(encoder=SimpleNamespace(subsampling=sub, frame_cleaner=FrameCleaner()),
                                 mask_subsampling_all=True)
        with torch.no_grad():
            mel = torch.randn(1, 9, 128)
            mel[:, -1] = 0  # Eight valid frames plus NeMo's padded ninth frame.
            expected = subsample(source, mel, torch.ones(1, 8))
            self.assertEqual(expected.shape[1], 2)
            padded = torch.zeros(1, 1, 128, 32 * 8)
            padded[..., :9] = mel.transpose(1, 2).unsqueeze(1)
            masks = [(torch.arange(32 * 8 // d) < (8 + d - 1) // d).float()[None, None, :, None]
                     for d in [2, 4, 8]]
            module = Subsampling(source).eval()
            physical = (torch.arange(32) < 2).float()[None, None, None, :]
            actual = module(padded, *masks, physical).squeeze(2).transpose(1, 2)
            torch.testing.assert_close(actual[:, :1], expected[:, :1], rtol=1e-5, atol=2e-6)
            wrong = module(padded, *masks, (torch.arange(32) < 1).float()[None, None, None, :])
            self.assertGreater(float((wrong[..., :1] - actual[:, :1].transpose(1, 2).unsqueeze(2)).abs().max()), 1e-5)

    def test_finite_mask_preserves_every_endpoint_residue(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        source = FrameCleaner().eval()
        with torch.no_grad():
            source.down.bias.fill_(3)
            module = ANEFrameCleaner(source).eval()
            for length in [1, 2, 7, 8, 9, 15, 16, 23]:
                # Nonzero padding deliberately exposes a missing/misplaced mask.
                x = torch.randn(1, 24, 1024)
                expected = source(x[:, :length])
                mask = (torch.arange(24) < length).float()[None, None, None, :]
                actual = module(x.transpose(1, 2).unsqueeze(2), mask)
                actual = actual.squeeze(2).transpose(1, 2)[:, :length]
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    def test_clean_fold_matches_explicit_updates_without_mutation(self):
        lstm = 'decoder.prediction.dec_rnn.lstm'
        state = {lstm + '.weight_ih_l0': torch.ones(4, 2), lstm + '.bias_ih_l0': torch.zeros(4),
                 'joint.pred.bias': torch.ones(2), 'encoder.layer.weight': torch.zeros(2, 2)}
        adapter = {'decoder_input': torch.tensor([1., 2.]), 'joint_hidden': torch.tensor([3., 4.]),
                   'layer.A': torch.tensor([[1., 2.]]), 'layer.B': torch.tensor([[3.], [4.]])}
        result = fold_clean_mode(state, adapter, 2)
        torch.testing.assert_close(result[lstm + '.bias_ih_l0'], torch.full((4,), 3.))
        torch.testing.assert_close(result['joint.pred.bias'], torch.tensor([4., 5.]))
        torch.testing.assert_close(result['encoder.layer.weight'], torch.tensor([[6., 12.], [8., 16.]]))
        self.assertEqual(len(adapter), 4)
        self.assertTrue(torch.equal(state['encoder.layer.weight'], torch.zeros(2, 2)))

    def test_shared_name_mapping_keeps_extra_block_explicit(self):
        self.assertEqual(nemo_parameter_name('encoder.pre_encode.out.weight'), 'encoder.subsampling.linear.weight')
        self.assertEqual(nemo_parameter_name('encoder.fv_insert.mix.weight'), 'encoder.fv_insert.mix.weight')


if __name__ == '__main__':
    unittest.main()
