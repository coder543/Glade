"""Tiny synthetic wire fixtures; no model downloads or inference."""
import io
import json
import lzma
import unittest
import numpy as np
import constriction
from .container import header, tensor, categorical


class BarkContainerTests(unittest.TestCase):
    def test_signed_palettes_column_classes_and_odd_column_count(self):
        rows, columns, levels = 2, 19, 3
        palette = np.array([[.25, .5, 2], [.125, 1, 4]], dtype='<f2')
        codes = (np.arange(rows * columns).reshape(rows, columns) % 7).astype(np.uint8)
        classes = np.arange(columns, dtype=np.uint8) % 16
        packed = np.zeros((columns + 1) // 2, np.uint8)
        for index, value in enumerate(classes):
            packed[index // 2] |= value << (4 if index % 2 == 0 else 0)
        counts = np.full((16, 7), 3, dtype='<u4')
        coder = constriction.stream.stack.AnsCoder()
        for group in reversed(range(16)):
            selected = np.flatnonzero(classes == group)
            coder.encode_reverse(codes[:, selected].T.reshape(-1).astype(np.int32), categorical(counts[group]))
        lev = lzma.compress(palette.tobytes())
        meta = packed.tobytes() + counts.tobytes()
        symbols = coder.get_compressed().astype('<u4').tobytes()
        entry = dict(n='weight', k='levels2', K=levels, shape=[rows, columns],
                     lev=len(lev), zl=True, meta=len(meta), b=len(symbols))
        actual = tensor(io.BytesIO(lev + meta + symbols), entry)
        expected = np.array([[0, .25, .5, 2, -.25, -.5, -2][x] for x in codes[0]] +
                            [[0, .125, 1, 4, -.125, -1, -4][x] for x in codes[1]], np.float32)
        self.assertEqual(actual.tobytes(), expected.reshape(rows, columns).tobytes())
        with self.assertRaises(ValueError):
            tensor(io.BytesIO(lev + meta + symbols[:-1]), entry)

    def test_integer_codes_restore_original_fp32_products(self):
        for bits in [5, 6]:
            bound = 2 ** (bits - 1) - 1
            signed = np.array([-bound, -1, 0, 1, bound, 3], np.int32)
            scale = np.array([.1, .3], dtype='<f2')
            counts = np.ones(2 ** bits - 1, dtype='<u4')
            coder = constriction.stream.stack.AnsCoder()
            coder.encode_reverse(signed + bound, categorical(counts))
            scales = lzma.compress(scale.tobytes())
            payload = coder.get_compressed().astype('<u4').tobytes()
            entry = dict(n='weight', k=f'ansint{bits}', shape=[2, 3], s=len(scales), zs=True,
                         meta=counts.nbytes, b=len(payload))
            actual = tensor(io.BytesIO(scales + counts.tobytes() + payload), entry)
            expected = signed.astype(np.float32).reshape(2, 3) * scale.astype(np.float32)[:, None]
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_raw_counter_and_corrupt_header(self):
        counter = tensor(io.BytesIO((7).to_bytes(8, 'little')),
                         dict(n='counter', k='raw', dtype='torch.int64', shape=[], b=8))
        self.assertEqual(int(counter), 7)
        manifest = json.dumps(dict(format='bark-levels-v3', index=[dict(n='a'), dict(n='a')])).encode()
        with self.assertRaises(ValueError):
            header(io.BytesIO(len(manifest).to_bytes(8, 'little') + manifest))
        for payload in [b'', b'\xff' * 8, (20).to_bytes(8, 'little') + b'{}']:
            with self.assertRaises(ValueError):
                header(io.BytesIO(payload))


if __name__ == '__main__':
    unittest.main()
