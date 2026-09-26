"""Pinned NVIDIA V2 weights with the independent Transformers Parakeet reference.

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


def load(directory):
    directory = Path(directory)
    state = torch.load(directory/'model_weights.ckpt', map_location='cpu', weights_only=True, mmap=True)
    encoder = ParakeetEncoderConfig(num_mel_bins=128, attention_bias=False,
        convolution_bias=False, scale_input=False)
    config = ParakeetTDTConfig(encoder_config=encoder, vocab_size=1025,
        blank_token_id=1024, pad_token_id=1024, decoder_start_token_id=1024)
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
def decode(model, encoded):
    """Single-utterance greedy TDT: cache the predictor across blank emissions."""
    h = torch.zeros(2, 1, 640)
    c = torch.zeros_like(h)
    previous = 1024
    predicted = None
    frame = 0
    tokens, times = [], []
    at_frame = 0
    while frame < encoded.shape[1]:
        if predicted is None or previous != 1024:
            embedding = model.decoder.embedding(torch.tensor([[previous]]))
            y, (h, c) = model.decoder.lstm(embedding, (h, c))
            predicted = model.decoder.decoder_projector(y)
        logits = model.joint(predicted, encoded[:, frame:frame+1])[0, 0]
        previous = int(logits[:1025].argmax())
        duration = int(logits[1025:].argmax())
        if previous != 1024:
            tokens.append(previous)
            times.append(frame)
        elif duration == 0:
            duration = 1
        at_frame += 1
        if at_frame >= 10 and duration == 0:
            duration = 1
        if duration:
            at_frame = 0
        frame += duration
    return tokens, times


def vocabulary(directory):
    import sentencepiece as spm
    tokenizer = spm.SentencePieceProcessor(model_file=str(next(Path(directory).glob('*tokenizer.model'))))
    return tokenizer
