"""Released Paradee weights with the author's exact classes and phase filter.

Upstream source and model assets live outside Git. Importing only definitions
from the exporter avoids executing its training-data/export command at import.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from unittest.mock import patch

REPOSITORY = 'sahilmahendrakar/Paradee-8M-v1.0'
REVISION = 'f662642d44c03c17588e4176469c54d462c0b623'
SOURCE_REVISION = '9c8b4d7504cbee7e64de2d0341bb690f0b0ab708'
HEAD_METADATA = dict(architecture='istft_phase_corrected', source_hop=300,
                     fft_size=20, hop_size=5,
                     phase_lock=dict(fft_size=1024, hop_size=256, smoothing_frames=33,
                                     lower_bin=86, upper_bin_exclusive=342, voiced_threshold=60))


def load(checkpoint, source):
    # Register only the permissively licensed neural package, without its
    # pipeline initializer or GPL-backed pronunciation backend.
    path = Path(__file__).resolve().parents[1]/'Kokoro/upstream.py'
    spec = importlib.util.spec_from_file_location('paradee_v1_kokoro_upstream', path)
    upstream = importlib.util.module_from_spec(spec); spec.loader.exec_module(upstream)
    upstream.model_class()
    scripts = Path(source)/'training/scripts'
    sys.path.insert(0, str(scripts))
    from student import TextStudent
    from student_decoder import StudentDecoder
    text = TextStudent('s+mlp').eval()
    text.load_state_dict(torch.load(Path(checkpoint)/'pytorch/text_side.pt', weights_only=True, map_location='cpu')['model'], strict=True)
    decoder = StudentDecoder('A', style_dim=16, disable_complex=False).eval()
    decoder.load_state_dict(torch.load(Path(checkpoint)/'pytorch/decoder.pt', weights_only=True, map_location='cpu')['model'], strict=True)
    from reference import parameter_audit
    audit = parameter_audit(text, decoder)
    audit['architecture']['head'] = HEAD_METADATA
    for module in [text, decoder]:
        for child in module.modules():
            if hasattr(child, 'weight_g'): torch.nn.utils.remove_weight_norm(child)
            elif hasattr(child, 'parametrizations') and 'weight' in child.parametrizations:
                torch.nn.utils.parametrize.remove_parametrizations(child,'weight',leave_parametrized=True)
    tree = ast.parse((scripts/'export_paradee.py').read_text())
    definitions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.ClassDef)
                                  and node.name in ['Lock','ConvSTFT','Paradee']], type_ignores=[])
    bins = torch.arange(513)[(torch.arange(513)*24000/1024 >= 2000) & (torch.arange(513)*24000/1024 < 8000)]
    namespace = dict(torch=torch, nn=nn, F=F, BINS=bins, N_FFT=1024, HOP=256, SR=24000)
    exec(compile(definitions, str(scripts/'export_paradee.py'),'exec'), namespace)
    model = namespace['Paradee'](text, decoder, 33).eval()
    model.parameter_audit = audit
    return model


@torch.no_grad()
def stages(model, phonemes, vocabulary, seed=42):
    ids = torch.tensor([[0,*[vocabulary[c] for c in phonemes],0]])
    text, decoder = model.ts, model.ds
    bert = text.bert_encoder(text.bert(ids, attention_mask=torch.ones_like(ids))).transpose(1,2)
    d, raw_dur, asr_tokens = model.text(ids)
    dur = raw_dur.round().clamp(min=1).long()
    index = torch.repeat_interleave(torch.arange(ids.shape[1]),dur)
    shared = text.predictor.shared(d[:,index])[0]
    f0, noise = text.predictor.F0Ntrain(d[:,index].transpose(1,2),text.style)
    cnn = text.text_encoder.embedding(ids).transpose(1,2)
    for block in text.text_encoder.cnn: cnn = block(cnn)
    text_lstm = text.text_encoder.lstm(cnn.transpose(1,2))[0]
    asr = asr_tokens[:,:,index]
    latent = decoder.encode(torch.cat([asr,decoder.F0_conv(f0[:,None]),decoder.N_conv(noise[:,None])],1),decoder.style)
    residual = decoder.asr_res(asr)
    for block in decoder.decode:
        latent = block(torch.cat([latent,residual,decoder.F0_conv(f0[:,None]),decoder.N_conv(noise[:,None])],1),decoder.style)
    generator = decoder.generator
    normals = {}; original = torch.randn_like
    def capture(value,*args,**kw):
        result = original(value,*args,**kw)
        if value.shape[-1] == 9: normals['gaussian'] = result
        return result
    torch.manual_seed(seed)
    with patch('torch.randn_like',capture):
        source = generator.m_source(generator.f0_upsamp(f0[:,None]).transpose(1,2))[0]
    magnitude,phase=generator.stft.transform(source.transpose(1,2).squeeze(1))
    harmonics=torch.cat([magnitude,phase],1)
    x=latent
    for i in range(generator.num_upsamples):
        branch=generator.noise_res[i](generator.noise_convs[i](harmonics),decoder.style)
        x=generator.ups[i](F.leaky_relu(x,.1))
        if i==generator.num_upsamples-1:x=generator.reflection_pad(x)
        x=x+branch
        x=sum(generator.resblocks[i*generator.num_kernels+j](x,decoder.style)
              for j in range(generator.num_kernels))/generator.num_kernels
    spectrum=generator.conv_post(F.leaky_relu(x))
    wave=generator.stft.inverse(spectrum[:,:11].exp(),spectrum[:,11:].sin()).squeeze(1)
    filtered=model.lock(wave,source.squeeze(-1),f0)
    return dict(ids=ids,bert=bert,cnn=cnn,text_lstm=text_lstm,duration_encoding=d,durations=dur,asr_tokens=asr_tokens,
                shared=shared,asr=asr,f0=f0,noise=noise,latent=latent,harmonics=harmonics,
                gaussian=normals['gaussian'],source=source,spectrum=spectrum,waveform=wave,filtered=filtered)


def write_cpu(model, directory, half=False):
    prefixes=('predictor.text_encoder.','predictor.lstm.','predictor.duration_proj.','predictor.shared.',
              'text_encoder.lstm.','asr_proj.','bert.embeddings.word_embeddings.','text_encoder.embedding.','style')
    tensors={k:v for k,v in model.ts.state_dict().items() if k.startswith(prefixes)}
    tensors.update({'decoder.'+k:v for k,v in model.ds.state_dict().items()
                    if k.startswith('generator.m_source.l_linear.') or k=='style'})
    offset=0;layout={}
    with open(Path(directory)/('cpu.f16' if half else 'cpu.f32'),'wb') as file:
        for name, tensor in tensors.items():
            value=tensor.detach().float().contiguous()
            layout[name]=dict(offset=offset,count=value.numel(),shape=list(value.shape))
            file.write(value.numpy().astype('float16' if half else 'float32').tobytes());offset+=value.numel()
    (Path(directory)/'cpu.json').write_text(json.dumps(layout,indent=2)+'\n')
