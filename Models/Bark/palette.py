"""Exact grouped-row palettes; never fit new centroids to Bark's learned values."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from coreai_torch._compression.custom_layers import lut_to_dense


class RowPalette(nn.Module):
    def __init__(self, weight, group_size):
        super().__init__()
        if weight.ndim != 4 or tuple(weight.shape[2:]) != (1, 1) or group_size not in (2, 8):
            raise ValueError('unsupported Bark palette layout')
        source = weight.detach().half().numpy()[:, :, 0, 0]
        rows, columns = source.shape
        if rows % group_size:
            raise ValueError('incomplete Bark palette row group')
        entries = 16 if group_size == 2 else 64
        indices = np.empty((rows, columns), np.uint8)
        palettes = np.zeros((rows // group_size, entries), np.float16)
        for row in range(rows):
            # Numeric equality merges +0 and -0. Preserve the actual FP16 bits,
            # including a learned value that underflows to signed zero.
            bits, codes = np.unique(source[row].view(np.uint16), return_inverse=True)
            values = bits.view(np.float16)
            if len(values) > 7:
                raise ValueError('Bark projection has more than seven learned values per row')
            offset = (row % group_size) * 8
            palettes[row // group_size, offset:offset + len(values)] = values
            indices[row] = codes + offset
            if palettes[row // group_size, indices[row]].tobytes() != source[row].tobytes():
                raise ValueError('Bark palette changed weights')
        self.register_buffer('indices', torch.from_numpy(indices[:, :, None, None]))
        self.register_buffer('lut', torch.from_numpy(palettes[:, None, None, None, :, None]))

    def forward(self, unused):
        return lut_to_dense(self.indices, self.lut, 0)


def palettize(module, group_size=2):
    module = module.half().eval()
    changed = 0
    for name, child in list(module.named_modules()):
        # Fourier-relative projections are transformed tables, so they stay
        # FP16. All original pointwise projections retain exact row palettes.
        if not name.startswith('blocks.') or '.relative' in name:
            continue
        if not isinstance(child, nn.Conv2d) or child.kernel_size != (1, 1):
            continue
        before = child.weight.detach().numpy().tobytes()
        parametrize.register_parametrization(child, 'weight', RowPalette(child.weight, group_size), unsafe=True)
        if before != child.weight.detach().numpy().tobytes():
            raise ValueError(f'Bark palette changed {name}')
        changed += 1
    if not changed:
        raise ValueError('no Bark projections palettized')
    print(f'Preserved {changed} exact row palettes ({group_size} rows per group)', flush=True)
    return module
