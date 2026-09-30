"""Lossless grouped palettes for Phonon-2's five learned values per row."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from coreai_torch._compression.custom_layers import lut_to_dense
from coreai_opt.palettization import (
    KMeansPalettizer, KMeansPalettizerConfig, ModuleKMeansPalettizerConfig, PalettizationSpec)
from coreai_opt.palettization.spec.granularity import PerGroupedChannelGranularity


class ExactVectorPalette(nn.Module):
    """Enumerate existing pairs, without fitting or rounding any centroids."""
    def __init__(self, weight, group_size):
        super().__init__()
        assert weight.ndim == 4 and tuple(weight.shape[2:]) == (1,1)
        assert group_size in (2,4,8) and weight.shape[0] % group_size == 0
        entries = 64 if group_size <= 4 else 256
        source = weight.detach().half().numpy()[:,:,0,0]
        indices, palettes = [], []
        for start in range(0,len(source),group_size):
            block = source[start:start+group_size].reshape(group_size//2,2,-1).transpose(0,2,1)
            unique, inverse = np.unique(block.reshape(-1,2),axis=0,return_inverse=True)
            assert len(unique) <= entries, len(unique)
            lut = np.zeros((entries,2),dtype=np.float16)
            lut[:len(unique)] = unique
            restored = lut[inverse].reshape(block.shape)
            assert restored.tobytes() == block.tobytes()
            indices.append(inverse.astype(np.uint8).reshape(group_size//2,-1))
            palettes.append(lut)
        self.register_buffer('indices',torch.from_numpy(np.concatenate(indices)[:,:,None,None]))
        self.register_buffer('lut',torch.from_numpy(np.stack(palettes)[:,None,None,None,:,:]))

    def forward(self, _):
        return lut_to_dense(self.indices,self.lut,0)


class ExactRowPalette(nn.Module):
    """Give each row consecutive codes inside the same ANE-supported palette.

    Repeated palette values are intentional: row-local codes make the packed
    index stream easier to compress, without changing the palette group size.
    """
    def __init__(self,weight,group_size):
        super().__init__()
        assert weight.ndim == 4 and tuple(weight.shape[2:]) == (1,1)
        assert group_size in (1,2,4,8) and weight.shape[0] % group_size == 0
        entries=16 if group_size <= 2 else 64
        source=weight.detach().half().numpy()[:,:,0,0]
        indices=np.empty(source.shape,dtype=np.uint8)
        palettes=np.zeros((len(source)//group_size,entries),dtype=np.float16)
        for row in range(len(source)):
            unique,inverse=np.unique(source[row],return_inverse=True)
            assert len(unique) <= 5
            offset=(row % group_size)*8
            palettes[row//group_size,offset:offset+len(unique)]=unique
            indices[row]=inverse+offset
            assert palettes[row//group_size,indices[row]].tobytes()==source[row].tobytes()
        self.register_buffer('indices',torch.from_numpy(indices[:,:,None,None]))
        self.register_buffer('lut',torch.from_numpy(palettes[:,None,None,None,:,None]))

    def forward(self,_):
        return lut_to_dense(self.indices,self.lut,0)


def palettize_exact(module, group_size, palette_type):
    fingerprints = {}
    for name,child in list(module.named_modules()):
        if not isinstance(child,nn.Conv2d) or not name.startswith('blocks.'):
            continue
        if '.relative' in name or child.kernel_size != (1,1):
            continue
        original = child.weight.detach().half()
        fingerprints[name] = hashlib.sha256(original.numpy().tobytes()).digest()
        parametrize.register_parametrization(child,'weight',palette_type(original,group_size),unsafe=True)
        assert hashlib.sha256(child.weight.detach().numpy().tobytes()).digest() == fingerprints[name], name
    print(f'{palette_type.__name__}: {len(fingerprints)} projections; reconstructed weights are byte-identical',flush=True)
    return module


def palettize(module, inputs, group_size=1, vector_size=1, relative_group_size=0, row_local=False):
    assert group_size in (1, 2, 4, 8)
    assert vector_size in (1, 2)
    assert group_size % vector_size == 0
    if vector_size == 2 or row_local:
        assert relative_group_size == 0, 'Pair and relative palette composition is not implemented yet'
        assert not (vector_size == 2 and row_local)
        return palettize_exact(module.half().eval(),group_size,
            ExactVectorPalette if vector_size == 2 else ExactRowPalette)
    bits = 4 if group_size <= 2 else 6
    config = KMeansPalettizerConfig(global_config=None)
    spec = ModuleKMeansPalettizerConfig(op_state_spec={'weight': PalettizationSpec(
        n_bits=bits,
        granularity=PerGroupedChannelGranularity(axis=0, group_size=group_size))},
        rounding_precision=10)
    assert relative_group_size in (0, 1, 2, 4, 8)
    relative_spec = ModuleKMeansPalettizerConfig(op_state_spec={'weight': PalettizationSpec(
        n_bits=4 if relative_group_size <= 2 else 6,
        granularity=PerGroupedChannelGranularity(axis=1, group_size=relative_group_size or 1))},
        rounding_precision=10)
    fingerprints = {}
    for name, child in module.named_modules():
        # The relative-position basis is transformed FP32 data, not five-level
        # checkpoint weights. Subsampling, depthwise filters and the final
        # encoder projection also retain their existing FP16 representation.
        if not isinstance(child, nn.Conv2d) or not name.startswith('blocks.'):
            continue
        if child.kernel_size != (1,1):
            continue
        relative = '.relative' in name
        if relative and (not relative_group_size or not name.endswith('.project')):
            continue
        axis = 1 if relative else 0
        values = child.weight.detach().movedim(axis,0).flatten(1).sort(dim=1).values
        distinct = 1 + (values[:, 1:] != values[:, :-1]).sum(dim=1)
        assert int(distinct.max()) <= 5, (name, int(distinct.max()))
        config.set_module_name(name, relative_spec if relative else spec)
        fingerprints[name] = hashlib.sha256(child.weight.detach().half().numpy().tobytes()).digest()
    if not fingerprints:
        return module.half().eval()
    palettizer = KMeansPalettizer(module, config)
    palettizer.prepare(tuple(inputs.values()))
    result = palettizer.finalize().half().eval()
    for name, expected in fingerprints.items():
        restored = result.get_submodule(name).weight.detach().numpy().tobytes()
        assert hashlib.sha256(restored).digest() == expected, f'palette changed weights: {name}'
    print(f'Palettized {len(fingerprints)} projections; every reconstructed FP16 weight is byte-identical', flush=True)
    return result
