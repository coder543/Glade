"""Full Fluid Speech Pro: original NeMo tensors, including its FrameCleaner.

Transformers/GGUF exports omit that block and cannot be a full-model oracle.
The independent Torch formulation is checked against the publisher's MLX path.
"""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import ParakeetEncoderConfig, ParakeetTDTConfig, ParakeetForTDT
from Parakeet.reference import nemo_parameter_name


class FrameCleaner(nn.Module):
    def __init__(self, width=1024, hidden=1024, kernel=15):
        super().__init__()
        self.ln = nn.LayerNorm(width)
        self.down = nn.Linear(width, hidden)
        self.mix = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
        self.up = nn.Linear(hidden, width)

    def forward(self, x):
        h = self.down(self.ln(x)).transpose(1, 2)
        return x + self.up(F.gelu(self.mix(h)).transpose(1, 2))


def fold_clean_mode(state, adapter, scale):
    """Exact published optional LoRA merge, performed before graph authoring."""
    state = dict(state)
    adapter = dict(adapter)
    decoder_input = adapter.pop('decoder_input')
    joint_hidden = adapter.pop('joint_hidden')
    lstm = 'decoder.prediction.dec_rnn.lstm'
    state[lstm + '.bias_ih_l0'] = state[lstm + '.bias_ih_l0'] + state[lstm + '.weight_ih_l0'] @ decoder_input
    state['joint.pred.bias'] = state['joint.pred.bias'] + joint_hidden
    for name in sorted({key.rsplit('.', 1)[0] for key in adapter}):
        key = 'encoder.' + name + '.weight'
        a, b = adapter[name + '.A'], adapter[name + '.B']
        delta = scale * (b @ a)
        state[key] = state[key] + delta.reshape_as(state[key]).to(state[key].dtype)
    return state


def load(directory, *, memory_map=True):
    directory = Path(directory)
    spec = json.loads((directory / 'fluid-source.json').read_text())
    if spec['repository'] != 'FluidVoice-Labs/fluid-speech-pro' or spec['mode'] not in ('verbatim', 'clean'):
        raise ValueError('unsupported Fluid Speech source')
    import yaml
    cfg = yaml.safe_load((directory / 'model_config.yaml').read_text())
    e, f = cfg['encoder'], cfg['fluid_speech']
    assert (e['n_layers'], e['d_model'], e['n_heads'], e['feat_in'], e['conv_kernel_size']) == (24, 1024, 8, 128, 9)
    assert e['self_attention_model'] == 'rel_pos' and e['att_context_size'] == [-1, -1]
    assert e['subsampling_factor'] == 8 and e['subsampling'] == 'dw_striding'
    assert not e['use_bias'] and not e['xscaling']
    assert f['insert'] == 'pre' and f['insert_dim'] == 1024 and f['insert_kernel'] == 15
    assert cfg['decoder']['vocab_size'] == 8192 and cfg['decoder']['blank_as_pad']
    assert cfg['decoding']['greedy']['max_symbols'] == 10
    state = torch.load(directory / 'model_weights.ckpt', map_location='cpu', weights_only=True, mmap=memory_map)
    clean = {key.removeprefix('clean_mode.'): value for key, value in state.items() if key.startswith('clean_mode.')}
    state = {key: value for key, value in state.items() if not key.startswith('clean_mode.')}
    if spec['mode'] == 'clean':
        assert f['clean_mode']['rank'] == 32 and f['clean_mode']['alpha'] == 64
        state = fold_clean_mode(state, clean, 2.0)
    config = ParakeetTDTConfig(encoder_config=ParakeetEncoderConfig(
        num_mel_bins=128, hidden_size=1024, intermediate_size=4096,
        num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=8,
        subsampling_factor=8, subsampling_conv_channels=256, conv_kernel_size=9,
        attention_bias=False, convolution_bias=False, scale_input=False),
        vocab_size=8193, blank_token_id=8192, pad_token_id=8192, decoder_start_token_id=8192)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = ParakeetForTDT(config)
        model.encoder.frame_cleaner = FrameCleaner()
    mapped = {}
    for name, value in state.items():
        if name.startswith('preprocessor.'):
            continue
        key = nemo_parameter_name(name).replace('encoder.fv_insert.', 'encoder.frame_cleaner.')
        assert key not in mapped, key
        mapped[key] = value
    model.load_state_dict(mapped, strict=True, assign=True)
    model.encoder.encode_positions.inv_freq = 1 / (10000 ** (torch.arange(0, 1024, 2).float() / 1024))
    model.source_identity = (spec['repository'], spec['revision'])
    model.mask_subsampling_all = True
    model.transcription_style = spec['mode']
    model.eval()
    frontend = {key: value.squeeze(0) if key.endswith('.fb') else value
                for key, value in state.items() if key.startswith('preprocessor.')}
    return model, frontend
