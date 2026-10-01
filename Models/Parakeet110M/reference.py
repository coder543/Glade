"""Strict original NeMo checkpoint mapping to Transformers' independent model."""
from pathlib import Path
import sys
import torch
from torch import nn
from transformers import ParakeetEncoderConfig, ParakeetTDTConfig, ParakeetForTDT
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Parakeet.reference import features, vocabulary

REPOSITORY = 'nvidia/parakeet-tdt_ctc-110m'
REVISION = '431a349f3051ab85c22b9b7a2741b5fe77065665'


def load(directory):
    import yaml
    directory = Path(directory)
    config = yaml.safe_load((directory/'model_config.yaml').read_text())
    for key, expected in dict(feat_in=80, n_layers=17, d_model=512,
        subsampling='dw_striding', subsampling_factor=8, subsampling_conv_channels=256,
        causal_downsampling=False, ff_expansion_factor=4, self_attention_model='rel_pos',
        n_heads=8, att_context_size=[-1,-1], xscaling=False, conv_kernel_size=9,
        conv_norm_type='batch_norm').items():
        assert config['encoder'][key] == expected, key
    assert config['decoder']['prednet']['pred_hidden'] == 640
    assert config['decoder']['prednet']['pred_rnn_layers'] == 1
    assert config['decoder']['vocab_size'] == 1024 and config['decoder']['blank_as_pad']
    assert config['decoding']['durations'] == [0,1,2,3,4]
    assert config['decoding']['greedy']['max_symbols'] == 10
    state = torch.load(directory/'model_weights.ckpt',map_location='cpu',weights_only=True,mmap=True)
    ec = ParakeetEncoderConfig(num_mel_bins=80, hidden_size=512, intermediate_size=2048,
        num_hidden_layers=17, num_attention_heads=8, attention_bias=True,
        convolution_bias=True, scale_input=False)
    tc = ParakeetTDTConfig(encoder_config=ec, vocab_size=1025, blank_token_id=1024,
        pad_token_id=1024, decoder_start_token_id=1024, num_decoder_layers=1)
    tc._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = ParakeetForTDT(tc)
    mapped = {}
    for key, value in state.items():
        if key.startswith(('preprocessor.', 'ctc_decoder.')): continue
        key = key.replace('encoder.pre_encode.conv.', 'encoder.subsampling.layers.')
        key = key.replace('encoder.pre_encode.out.', 'encoder.subsampling.linear.')
        key = key.replace('.conv.batch_norm.', '.conv.norm.')
        for old,new in [('linear_q','q_proj'),('linear_k','k_proj'),('linear_v','v_proj'),
            ('linear_out','o_proj'),('linear_pos','relative_k_proj'),('pos_bias_u','bias_u'),('pos_bias_v','bias_v')]:
            key = key.replace('.self_attn.'+old,'.self_attn.'+new)
        key=key.replace('decoder.prediction.embed.','decoder.embedding.').replace('decoder.prediction.dec_rnn.lstm.','decoder.lstm.')
        key=key.replace('joint.pred.','decoder.decoder_projector.').replace('joint.enc.','encoder_projector.').replace('joint.joint_net.2.','joint.head.')
        assert key not in mapped
        mapped[key]=value
    model.load_state_dict(mapped,strict=True,assign=True)
    model.encoder.encode_positions.inv_freq=1/(10000**(torch.arange(0,512,2).float()/512))
    model.ctc_head=nn.Linear(512,1025)
    model.ctc_head.weight=nn.Parameter(state['ctc_decoder.decoder_layers.0.weight'].squeeze(-1))
    model.ctc_head.bias=nn.Parameter(state['ctc_decoder.decoder_layers.0.bias'])
    assert vocabulary(directory).get_piece_size()==1024
    return model.eval(),state


def encode(model,mel,valid):
    x=mel.unsqueeze(1)
    for layer in model.encoder.subsampling.layers: x=layer(x)
    x=model.encoder.subsampling.linear(x.transpose(1,2).flatten(2))
    length=(int(valid.sum())+7)//8
    mask=torch.arange(x.shape[1])[None,:]<length
    mask=mask[:,None,:,None]&mask[:,None,None,:]
    pos=model.encoder.encode_positions(x)
    for layer in model.encoder.layers: x=layer(x,attention_mask=mask,position_embeddings=pos)
    return x[:,:length]


def ctc(model,hidden):
    frames=model.ctc_head(hidden).argmax(-1)[0].tolist()
    tokens=[]; starts=[]; ends=[]; previous=None
    for t,token in enumerate(frames):
        if token!=1024:
            if token!=previous: tokens.append(token); starts.append(t); ends.append(t+1)
            else: ends[-1]=t+1
        previous=token
    return tokens,starts,ends


def tdt(model,hidden):
    encoded=model.encoder_projector(hidden)
    h=torch.zeros(1,1,640); c=torch.zeros_like(h)
    previous=1024; predicted=None; frame=0; at_frame=0
    tokens=[]; starts=[]; ends=[]
    while frame<encoded.shape[1]:
        if predicted is None or previous!=1024:
            y,(h,c)=model.decoder.lstm(model.decoder.embedding(torch.tensor([[previous]])),(h,c))
            predicted=model.decoder.decoder_projector(y)
        logits=model.joint(predicted,encoded[:,frame:frame+1])[0,0]
        previous=int(logits[:1025].argmax()); duration=int(logits[1025:].argmax())
        if previous!=1024: tokens.append(previous); starts.append(frame); ends.append(frame+duration)
        elif duration==0: duration=1
        at_frame+=1
        if at_frame>=10 and duration==0: duration=1
        if duration: at_frame=0
        frame+=duration
    return tokens,starts,ends
