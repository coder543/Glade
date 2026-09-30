"""Strict Phonon-2 loader for the independent Transformers TDT reference."""
import hashlib
import re
from pathlib import Path
import numpy as np
import torch
from transformers import ParakeetTDTConfig, ParakeetForTDT, ParakeetFeatureExtractor, GenerationConfig
from .container import read_container

REPOSITORY = 'FermionResearch/Phonon-2'
REVISION = '9c7fef3584499a88fe8d394427f45851bbb8b446'
CONTAINER_SHA256 = '4b6bfa3a12cc3c4e0a54f2ab3ec4ca7a842b09e5c7ecfc8e7ca0ac6cc8c11468'


def load(directory):
    directory = Path(directory)
    container = directory/'model.fermion'
    with container.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == CONTAINER_SHA256
    config = ParakeetTDTConfig.from_pretrained(directory/'base', local_files_only=True)
    assert (config.vocab_size, config.blank_token_id, config.decoder_hidden_size,
        config.num_decoder_layers, config.durations, config.max_symbols_per_step) == (8193, 8192, 640, 2, [0,1,2,3,4], 10)
    ec = config.encoder_config
    assert (ec.hidden_size, ec.intermediate_size, ec.num_hidden_layers, ec.num_attention_heads,
        ec.num_mel_bins, ec.conv_kernel_size, ec.scale_input) == (1024,4096,24,8,128,9,False)
    assert not ec.attention_bias and not ec.convolution_bias
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = ParakeetForTDT(config)
    tensors, index = read_container(container)
    state = {}
    # Release each expanded NumPy tensor as its FP32 replacement is created.
    # Avoid holding both a fully initialized model and a second state dict.
    for name in list(tensors):
        value = tensors.pop(name)
        if name.endswith('num_batches_tracked'):
            counter = float(value.reshape(-1)[0])
            state[name] = torch.tensor(int(counter) if np.isfinite(counter) else 0, dtype=torch.int64)
        else:
            value = np.ascontiguousarray(value, dtype=np.float32)
            if value.ndim == 2 and re.search(r'\.conv\.pointwise_conv[12]\.weight$', name):
                value = value[:, :, None]
            state[name] = torch.from_numpy(value)
    model.load_state_dict(state, strict=True, assign=True)
    assert len(index) == len(model.state_dict()) == 723
    model.encoder.encode_positions.inv_freq = 1 / (10000 ** (torch.arange(0,1024,2).float()/1024))
    model.generation_config = GenerationConfig.from_pretrained(directory/'base', local_files_only=True)
    model.source_identity = (REPOSITORY, REVISION)
    model.mask_subsampling_all = True
    model.eval()
    fe = ParakeetFeatureExtractor(feature_size=128)
    frontend = {'preprocessor.featurizer.fb': fe.mel_filters,
        'preprocessor.featurizer.window': torch.hann_window(400, periodic=False)}
    return model, frontend
