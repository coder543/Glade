import unittest
import torch
from .palette import RowPalette


class BarkPaletteTests(unittest.TestCase):
    def test_seven_distinct_values_per_row_remain_bit_identical(self):
        torch.set_num_threads(2)
        for group in [2, 8]:
            source = torch.tensor([0, .125, -.125, .5, -.5, 2, -2], dtype=torch.float16)
            weight = torch.stack([source * (row + 1) for row in range(16)])[:, :, None, None]
            palette = RowPalette(weight, group)
            self.assertTrue(torch.equal(palette(weight), weight))
            self.assertEqual(palette(weight).numpy().tobytes(), weight.numpy().tobytes())

    def test_non_native_values_are_rejected_instead_of_requantized(self):
        weight = torch.arange(16).half().reshape(2, 8, 1, 1)
        with self.assertRaises(ValueError):
            RowPalette(weight, 2)
        with self.assertRaises(ValueError):
            RowPalette(weight, 4)

    def test_positive_and_negative_zero_remain_distinct(self):
        row = torch.tensor([0., -0., .25, -.25, 1., -1., 2.], dtype=torch.float16)
        weight = torch.stack([row, row])[:, :, None, None]
        restored = RowPalette(weight, 2)(weight)
        self.assertEqual(restored.numpy().tobytes(), weight.numpy().tobytes())


if __name__ == '__main__':
    unittest.main()
