"""Experimental missing uint3 packing for coreai-torch 0.4.2's LUT converter.

Core AI's authoring schema and converter type map already include uint3, but
the Python sub-byte packing helper omits it. This supplies packed constant
bytes during authoring only; the exported asset uses ordinary Core AI ops.
No device runtime or private Apple framework API is involved.
"""
from contextlib import contextmanager
import numpy as np
import torch
from coreai_torch._compression import utils


def pack_uint3(values):
    flat = values.detach().cpu().numpy().reshape(-1).astype(np.uint8)
    assert np.all(flat < 8)
    bits = ((flat[:,None] >> np.arange(3,dtype=np.uint8)) & 1).reshape(-1)
    packed = np.packbits(bits,bitorder='little')
    restored_bits = np.unpackbits(packed,bitorder='little')[:len(flat)*3].reshape(-1,3)
    restored = (restored_bits * np.array([1,2,4],dtype=np.uint8)).sum(axis=1).astype(np.uint8)
    assert restored.tobytes() == flat.tobytes()
    return torch.from_numpy(packed)


@contextmanager
def uint3_constants():
    original = utils.UintxTensor

    class Packing:
        @staticmethod
        def from_unpacked(values,nbits):
            if nbits != 3:
                return original.from_unpacked(values,nbits)
            result = values.detach().clone()
            # _constant_from_tensor uses the logical shape plus future_dtype,
            # and .elem for bit-packed bytes, just as its standard wrappers do.
            result.future_dtype = torch.uint3
            result.elem = pack_uint3(result)
            return result

    utils.UintxTensor = Packing
    try:
        yield
    finally:
        utils.UintxTensor = original
