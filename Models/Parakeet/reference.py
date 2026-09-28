"""Pinned NVIDIA V2/V3 weights with the independent Transformers Parakeet reference.

No FluidAudio code or model internals are used. The original NeMo checkpoint is
loaded with weights_only=True. Every model parameter must map exactly.
"""
from pathlib import Path
import re
import numpy as np
import torch
from transformers import ParakeetEncoderConfig, ParakeetTDTConfig, ParakeetForTDT

REPOSITORY = 'nvidia/parakeet-tdt-0.6b-v2'
REVISION = 'ae9ad07059c7c739ffaf932226a8fe64ae2620b0'
IDENTITIES = {1025: (REPOSITORY, REVISION),
    8193: ('nvidia/parakeet-tdt-0.6b-v3', '541d1f99c6b0c3cd0b11a95167540bb8edefd82b')}

def identity(model):
    return IDENTITIES[model.config.vocab_size]


def load(directory, *, memory_map=True):
    directory = Path(directory)
    state = torch.load(directory/'model_weights.ckpt', map_location='cpu', weights_only=True, mmap=memory_map)
    size = state['decoder.prediction.embed.weight'].shape[0]
    assert size in IDENTITIES, ('unsupported vocabulary', size)
    assert state['joint.joint_net.2.weight'].shape == (size+5, 640)
    assert vocabulary(directory).get_piece_size() == size-1
    configuration = directory/'model_config.yaml'
    if configuration.exists():
        import yaml
        original = yaml.safe_load(configuration.read_text())
        expected_encoder = dict(feat_in=128, n_layers=24, d_model=1024, use_bias=False,
            subsampling='dw_striding', subsampling_factor=8, subsampling_conv_channels=256,
            causal_downsampling=False, ff_expansion_factor=4, self_attention_model='rel_pos',
            n_heads=8, att_context_size=[-1, -1], xscaling=False, conv_kernel_size=9,
            conv_norm_type='batch_norm')
        for key, value in expected_encoder.items():
            assert original['encoder'][key] == value, (key, original['encoder'][key])
        assert original['decoder']['vocab_size'] == size-1
        assert original['decoder']['blank_as_pad']
        assert original['decoder']['prednet']['pred_hidden'] == 640
        assert original['decoder']['prednet']['pred_rnn_layers'] == 2
        assert original['joint']['jointnet']['activation'] == 'relu'
        assert original['model_defaults']['tdt_durations'] == [0, 1, 2, 3, 4]
        assert original['decoding']['greedy']['max_symbols'] == 10
    encoder = ParakeetEncoderConfig(num_mel_bins=128, attention_bias=False,
        convolution_bias=False, scale_input=False)
    config = ParakeetTDTConfig(encoder_config=encoder, vocab_size=size,
        blank_token_id=size-1, pad_token_id=size-1, decoder_start_token_id=size-1)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = ParakeetForTDT(config)
    mapped = {}
    for name, value in state.items():
        if name.startswith('preprocessor.'):
            continue
        name = name.replace('encoder.pre_encode.conv.', 'encoder.subsampling.layers.')
        name = name.replace('encoder.pre_encode.out.', 'encoder.subsampling.linear.')
        name = name.replace('.conv.batch_norm.', '.conv.norm.')
        for old, new in [('linear_q','q_proj'), ('linear_k','k_proj'), ('linear_v','v_proj'),
                         ('linear_out','o_proj'), ('linear_pos','relative_k_proj'),
                         ('pos_bias_u','bias_u'), ('pos_bias_v','bias_v')]:
            name = name.replace('.self_attn.'+old, '.self_attn.'+new)
        name = name.replace('decoder.prediction.embed.', 'decoder.embedding.')
        name = name.replace('decoder.prediction.dec_rnn.lstm.', 'decoder.lstm.')
        name = name.replace('joint.pred.', 'decoder.decoder_projector.')
        name = name.replace('joint.enc.', 'encoder_projector.')
        name = name.replace('joint.joint_net.2.', 'joint.head.')
        assert name not in mapped, name
        mapped[name] = value
    model.load_state_dict(mapped, strict=True, assign=True)
    # Nonpersistent positional buffer was initialized on meta.
    model.encoder.encode_positions.inv_freq = 1 / (10000 ** (torch.arange(0, 1024, 2).float()/1024))
    model.eval()
    return model, state


def encode(model, mel, valid):
    # NeMo's ConvSubsampling does not mask intermediate activations. HF's
    # subsampling helper does, so call its weight-identical layers directly.
    x = mel.unsqueeze(1)
    for layer in model.encoder.subsampling.layers:
        x = layer(x)
    x = x.transpose(1, 2).flatten(2)
    x = model.encoder.subsampling.linear(x)
    length = (int(valid.sum())+7)//8
    mask = torch.arange(x.shape[1])[None, :] < length
    full_mask = mask[:, None, :, None] & mask[:, None, None, :]
    pos = model.encoder.encode_positions(x)
    for layer in model.encoder.layers:
        x = layer(x, attention_mask=full_mask, position_embeddings=pos)
    return model.encoder_projector(x)[:, :length]


def features(pcm, state):
    """Deterministic inference frontend; training dither is disabled."""
    x = torch.as_tensor(pcm, dtype=torch.float32).reshape(1, -1)
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97*x[:, :-1]], -1)
    spectrum = torch.stft(x, 512, hop_length=160, win_length=400,
        window=state['preprocessor.featurizer.window'], return_complex=True, pad_mode='constant')
    magnitude = torch.view_as_real(spectrum).square().sum(-1).sqrt().square()
    mel = torch.log(state['preprocessor.featurizer.fb'] @ magnitude + 2**-24).transpose(1, 2)
    length = len(pcm)//160
    assert length > 1
    valid = torch.arange(mel.shape[1])[None, :] < length
    mean = mel[:, :length].mean(1, keepdim=True)
    std = mel[:, :length].std(1, keepdim=True)
    return (mel-mean)/(std+1e-5)*valid[..., None], valid


@torch.inference_mode()
def decode(model, encoded, return_durations=False):
    """Single-utterance greedy TDT: cache the predictor across blank emissions."""
    h = torch.zeros(2, 1, 640)
    c = torch.zeros_like(h)
    size = model.config.vocab_size
    blank = size-1
    previous = blank
    predicted = None
    frame = 0
    tokens, times, durations = [], [], []
    at_frame = 0
    while frame < encoded.shape[1]:
        if predicted is None or previous != blank:
            embedding = model.decoder.embedding(torch.tensor([[previous]]))
            y, (h, c) = model.decoder.lstm(embedding, (h, c))
            predicted = model.decoder.decoder_projector(y)
        logits = model.joint(predicted, encoded[:, frame:frame+1])[0, 0]
        previous = int(logits[:size].argmax())
        duration = int(logits[size:].argmax())
        if previous != blank:
            tokens.append(previous)
            times.append(frame)
            durations.append(duration)
        elif duration == 0:
            duration = 1
        at_frame += 1
        if at_frame >= 10 and duration == 0:
            duration = 1
        if duration:
            at_frame = 0
        frame += duration
    return (tokens, times, durations) if return_durations else (tokens, times)


def vocabulary(directory):
    import sentencepiece as spm
    tokenizer = spm.SentencePieceProcessor(model_file=str(next(Path(directory).glob('*tokenizer.model'))))
    return tokenizer
