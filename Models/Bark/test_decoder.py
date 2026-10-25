import unittest
import numpy as np
from .decoder import pack_int6


class DecoderStorageTests(unittest.TestCase):
    def test_original_int5_and_int6_codes_keep_row_scales_and_partial_group(self):
        codes = np.array([[-31, -15, -1], [0, 1, 15], [31, -3, 7]], np.int32)
        scales = np.array([.1, .3, 2], dtype='<f2')
        raw = pack_int6(codes, scales)
        packed_count = ((codes.size + 3) // 4) * 3
        actual = []
        for index in range(codes.size):
            group = int.from_bytes(raw[index // 4 * 3:index // 4 * 3 + 3], 'little')
            actual.append(((group >> (index % 4 * 6)) & 63) - 32)
        self.assertEqual(actual, codes.reshape(-1).tolist())
        self.assertEqual(raw[packed_count:], scales.tobytes())

    def test_out_of_range_integer_is_not_silently_truncated(self):
        for value in [-33, 32]:
            with self.assertRaises(ValueError):
                pack_int6(np.array([[value]], np.int32), np.array([1], np.float16))


if __name__ == '__main__':
    unittest.main()
