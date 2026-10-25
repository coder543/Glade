"""Pinned Bark 3.0 checkpoints through the unmodified Transformers reference."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from transformers import ParakeetTDTConfig, ParakeetForTDT, ParakeetFeatureExtractor, GenerationConfig
from .container import header, read_tensors

SOURCES = {
    'plus': ('ConwayResearch/Underdog-Bark-3.0-Plus', 'd4fab2f8b95681e5ad3cfb4e8c5f4e0c009b3deb',
             'model.bark', 'fdd9f1052e4fdead07d71e8cd2138813eb0c209fd6ff8b1b6f47737e1e501857'),
    'pro': ('ConwayResearch/Underdog-Bark-3.0-Pro', '4b5c51e04aa8d16dda9ecdff71bc29f7360149e4',
            'model.safetensors', '6f84b33e63ebd1851e910e8b2fe299d29f5e0efc6f57e84d92d2f79af464e0e5'),
}


def source(directory):
    spec = json.loads((Path(directory)/'bark-source.json').read_text())
    expected = SOURCES[spec['variant']]
    if (spec['repository'], spec['revision']) != expected[:2]:
        raise ValueError('unsupported Bark source identity')
    return expected


def load(directory):
    directory = Path(directory)
    repo, revision, filename, expected_hash = source(directory)
    with (directory/filename).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected_hash:
            raise ValueError('Bark checkpoint does not match its pinned source')
    if filename.endswith('.bark'):
        with (directory/filename).open('rb') as stream:
            config = ParakeetTDTConfig.from_dict(json.loads(header(stream)['config']))
        tensors = read_tensors(directory/filename)
    else:
        from safetensors.torch import load_file
        config = ParakeetTDTConfig.from_dict(json.loads((directory/'config.json').read_text()))
        tensors = load_file(directory/filename).items()
    ec = config.encoder_config
    assert (config.vocab_size, config.blank_token_id, config.decoder_hidden_size,
            config.num_decoder_layers, config.durations, config.max_symbols_per_step) == (
            8193, 8192, 640, 2, [0, 1, 2, 3, 4], 10)
    assert (ec.hidden_size, ec.intermediate_size, ec.num_hidden_layers, ec.num_attention_heads,
            ec.num_mel_bins, ec.conv_kernel_size, ec.scale_input) == (1024, 4096, 24, 8, 128, 9, False)
    assert not ec.attention_bias and not ec.convolution_bias
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = ParakeetForTDT(config)
    state = {}
    for name, value in tensors:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        state[name] = value.to(torch.int64 if name.endswith('num_batches_tracked') else torch.float32)
    # The BF16 checkpoint omits training-only batch counters. Inference uses the
    # published running means/variances; never substitute any learned parameter.
    for name, value in model.state_dict().items():
        if name.endswith('num_batches_tracked') and name not in state:
            state[name] = torch.zeros(value.shape, dtype=torch.int64)
    model.load_state_dict(state, strict=True, assign=True)
    model.encoder.encode_positions.inv_freq = 1 / (10000 ** (torch.arange(0, 1024, 2).float()/1024))
    model.source_identity = (repo, revision)
    model.mask_subsampling_all = True
    model.leading_silence_samples = 4000
    if (directory/'generation_config.json').exists():
        model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    model.eval()
    frontend = ParakeetFeatureExtractor(feature_size=128)
    return model, {'preprocessor.featurizer.fb': frontend.mel_filters,
                   'preprocessor.featurizer.window': torch.hann_window(400, periodic=False)}
