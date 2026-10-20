"""Pinned Paradee 1.1 neural definitions and exact source-filter controls.

Only Apache-licensed neural modules are imported; the author's export command
is not imported because it performs training-data and export work at import.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch.nn import functional as F

REPOSITORY = 'sahilmahendrakar/Paradee-8M-v1.1'
REVISION = '330617ad1f097b4f6b02c103e54b39006c090b45'
SOURCE_REVISION = '606e16e12f53bc6dfb814fe89fef338726687161'
HEAD_METADATA = dict(
    architecture='source_filter_v2', channels=160, blocks=4, kernel_size=7,
    expansion=3, parameter_channels=1282, burst_channels=96,
    parameter_groups=80, burst_groups=24, components=8, harmonics=64,
    noise_modulations=2, source_hop=300, fft_size=600, hop_size=150,
    burst_fft_size=150, burst_hop_size=75, harmonic_cutoff_hz=11000,
    voiced_threshold=10, gain_log_max=6, phase_norm_floor=0.0001,
    pitch_floor=60, pulse_shift_scale=0.5,
    resource_layout='signal.json', resource_data='signal.f32')


def source_head_classes(source):
    """Standalone mathematical definitions, without importing any package."""
    path = Path(source)/'training/scripts/vhead.py'
    names = {'sine_bank', 'ConvNeXt', 'SourceFilterHead', 'warp_matrix', 'SourceFilterHead2'}
    tree = ast.parse(path.read_text())
    definitions = [node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError('Pinned source-filter definitions are incomplete')
    namespace = dict(torch=torch, nn=torch.nn, F=F, SR=24000, FHOP=300)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def load(checkpoint, source):
    path = Path(__file__).resolve().parents[1]/'Kokoro/upstream.py'
    spec = importlib.util.spec_from_file_location('paradee_kokoro_upstream', path)
    upstream = importlib.util.module_from_spec(spec); spec.loader.exec_module(upstream)
    # Establish the package namespace without executing its pipeline-importing init.
    upstream.model_class()
    sys.path.insert(0, str(Path(source)/'training/scripts'))
    from student import TextStudent
    from vhead import VDecoder
    text = TextStudent('s+mlp').eval()
    decoder = VDecoder(head='v2').eval()
    for model, name in [(text, 'text_side.pt'), (decoder, 'decoder.pt')]:
        value = torch.load(Path(checkpoint)/'pytorch'/name, weights_only=True, map_location='cpu')
        if not isinstance(value, dict) or not isinstance(value.get('model'), dict):
            raise ValueError('Missing model state dictionary: '+name)
        # Deliberately do not use the author's missing-burst compatibility loader.
        model.load_state_dict(value['model'], strict=True)
    audit = parameter_audit(text, decoder)
    for model in (text, decoder):
        for child in model.modules():
            if hasattr(child, 'weight_g'): torch.nn.utils.remove_weight_norm(child)
            elif hasattr(child, 'parametrizations') and 'weight' in child.parametrizations:
                torch.nn.utils.parametrize.remove_parametrizations(child, 'weight', leave_parametrized=True)
    head = decoder.head
    if (not head.burst or head.n_fft != 600 or head.hop != 150 or head.K != 64
            or head.mod != 2 or head.G != 80 or head.Gb != 24 or head.C != 8
            or head.up != 2 or len(head.blocks) != 4):
        raise ValueError('Unsupported Paradee 1.1 source-filter head')
    return SimpleNamespace(ts=text, ds=decoder, parameter_audit=audit)


def parameter_audit(text, decoder):
    """Count learned checkpoint parameters before materializing weight norm."""
    components = {}
    inventory, buffers = [], []
    for prefix, model in [('text', text), ('decoder', decoder)]:
        for name, tensor in model.named_parameters():
            if prefix == 'decoder':
                component = 'waveform_head' if name.startswith(('head.', 'generator.')) else 'acoustic_trunk'
            elif name.startswith(('bert.', 'bert_encoder.')):
                component = 'text_backbone'
            elif name.startswith(('predictor.shared.', 'predictor.F0', 'predictor.N')):
                component = 'prosody'
            elif name.startswith('predictor.'):
                component = 'duration'
            elif name.startswith(('text_encoder.', 'asr_proj.')):
                component = 'text_acoustic_encoding'
            else:
                component = 'text_style'
            components[component] = components.get(component, 0)+tensor.numel()
            inventory.append(dict(name=prefix+'.'+name, shape=list(tensor.shape),
                                  elements=tensor.numel(), dtype=str(tensor.dtype), component=component))
        for name, tensor in model.named_buffers():
            buffers.append(dict(name=prefix+'.'+name, shape=list(tensor.shape),
                                elements=tensor.numel(), dtype=str(tensor.dtype)))
    return dict(learned_total=sum(row['elements'] for row in inventory), components=components,
                text_total=sum(tensor.numel() for tensor in text.parameters()),
                decoder_total=sum(tensor.numel() for tensor in decoder.parameters()),
                parameters=inventory, buffers=buffers,
                architecture=dict(text_preset='s+mlp', albert=text.bert.config.to_dict(),
                                  decoder_preset='A', head=HEAD_METADATA))


def head_parameters(head, latent):
    hidden = head.norm0(head.inp(latent).transpose(1, 2)).transpose(1, 2)
    for block in head.blocks: hidden = block(hidden)
    normalized = head.norm1(hidden.transpose(1, 2))
    return head.out(normalized).transpose(1, 2), head.out_b(normalized).transpose(1, 2)


def signal_buffers(head):
    return {'head.M': head.M, 'head.Mb': head.Mb,
            'head.window': head.window, 'head.wb': head.wb}


@torch.no_grad()
def render_head(head, parameters, burst, f0, noise, initial_cycles=0.0, sine_bank=None):
    """Original head math from explicit learned outputs and white noise."""
    if sine_bank is None: sine_bank = sys.modules[type(head).__module__].sine_bank
    n = f0.shape[1]
    if parameters.shape != (1, 1282, n) or burst.shape != (1, 96, n):
        raise ValueError('Invalid compact Paradee head outputs')
    if noise.shape != (1, n*300):
        raise ValueError('Explicit white noise must cover every sample')
    total = n*2
    o = parameters.transpose(1, 2).reshape(1, total, 641)
    o = torch.cat([o, o[:, -1:]], 1)
    g = (o[..., :-1].reshape(1, total+1, 8, 80) @ head.M.T).permute(0, 2, 3, 1)
    harmonic_gain = torch.exp(g[:, 0].clamp(max=6))
    noise_gain = torch.exp(g[:, 3].clamp(max=6))
    unit = torch.complex(g[:, 1], g[:, 2]); unit = unit/unit.abs().clamp_min(1e-4)
    source, cycles, voiced = sine_bank(f0, 64, torch.tensor([initial_cycles], dtype=torch.float64))
    harmonic_spectrum = head.stft(source)
    white_spectrum = head.stft(noise)
    noise_spectrum = white_spectrum.clone()
    for modulation in range(1, 3):
        for trig_index, trig in enumerate((torch.cos, torch.sin)):
            index = (modulation-1)*2+trig_index
            modulated = noise*voiced*trig(2*torch.pi*modulation*cycles)
            noise_spectrum = noise_spectrum+g[:, 4+index]*head.stft(modulated)
    f0_frames = torch.cat([f0.repeat_interleave(2, 1), f0[:, -1:]], 1).clamp_min(60)
    frequencies = torch.linspace(0, 12000, 301)[None, :, None]
    shift = 0.5*torch.tanh(o[..., -1])[:, None]
    ratio = frequencies/f0_frames[:, None]
    harmonic_filter = harmonic_gain*unit*torch.polar(torch.ones_like(ratio), 2*torch.pi*ratio*shift)
    spectrum = harmonic_spectrum*harmonic_filter+noise_spectrum*noise_gain
    main_pcm = torch.istft(spectrum, 600, 150, window=head.window, length=n*300)
    burst_gain = torch.exp((burst.transpose(1, 2).reshape(1, n*4, 24) @ head.Mb.T).clamp(max=6)).transpose(1, 2)
    burst_gain = torch.cat([burst_gain, burst_gain[..., -1:]], -1)
    burst_spectrum = torch.stft(noise.flip(-1), 150, 75, window=head.wb, return_complex=True)
    burst_pcm = torch.istft(burst_spectrum*burst_gain, 150, 75, window=head.wb, length=n*300)
    return dict(source=source, cycles=cycles, voiced=voiced,
                harmonic_real=harmonic_spectrum.real, harmonic_imag=harmonic_spectrum.imag,
                white_real=white_spectrum.real, white_imag=white_spectrum.imag,
                spectrum_real=spectrum.real, spectrum_imag=spectrum.imag,
                main_pcm=main_pcm, burst_pcm=burst_pcm, waveform=main_pcm+burst_pcm)


@torch.no_grad()
def stages(model, phonemes, vocabulary, seed=42):
    ids = torch.tensor([[0, *[vocabulary[c] for c in phonemes], 0]])
    text, decoder = model.ts, model.ds
    bert = text.bert_encoder(text.bert(ids, attention_mask=torch.ones_like(ids))).transpose(1, 2)
    lengths = torch.tensor([ids.shape[1]]); mask = torch.zeros_like(ids, dtype=torch.bool)
    encoding = text.predictor.text_encoder(bert, text.style, lengths, mask)
    raw_duration = text.predictor.duration_proj(text.predictor.lstm(encoding)[0])
    durations = torch.sigmoid(raw_duration).sum(-1).round().clamp(min=1).long()[0]
    index = torch.repeat_interleave(torch.arange(ids.shape[1]), durations)
    shared = text.predictor.shared(encoding[:, index])[0]
    f0, noise_prediction = text.predictor.F0Ntrain(encoding[:, index].transpose(1, 2), text.style)
    cnn = text.text_encoder.embedding(ids).transpose(1, 2)
    for block in text.text_encoder.cnn: cnn = block(cnn)
    text_lstm = text.text_encoder.lstm(cnn.transpose(1, 2))[0]
    asr_tokens = text.asr_proj(text_lstm).transpose(1, 2); asr = asr_tokens[:, :, index]
    f0_down = decoder.F0_conv(f0[:, None]); noise_down = decoder.N_conv(noise_prediction[:, None])
    latent = decoder.encode(torch.cat([asr, f0_down, noise_down], 1), decoder.style)
    residual = decoder.asr_res(asr)
    for block in decoder.decode:
        latent = block(torch.cat([latent, residual, f0_down, noise_down], 1), decoder.style)
    parameters, burst = head_parameters(decoder.head, latent)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    white_noise = torch.randn(1, f0.numel()*300, generator=generator)
    signal = render_head(decoder.head, parameters, burst, f0, white_noise)
    expected = decoder.head(latent, f0, noise=white_noise)
    torch.testing.assert_close(signal['waveform'], expected, rtol=1e-6, atol=1e-6)
    return dict(ids=ids, bert=bert, cnn=cnn, text_lstm=text_lstm,
                duration_encoding=encoding, durations=durations[None], asr_tokens=asr_tokens,
                shared=shared, asr=asr, f0=f0, noise=noise_prediction, latent=latent,
                parameters=parameters, burst=burst, gaussian=white_noise, **signal)


def _write_tensors(tensors, data_path, layout_path, half):
    offset, layout = 0, {}
    with data_path.open('wb') as file:
        for name, tensor in tensors.items():
            value = tensor.detach().float().contiguous()
            layout[name] = dict(offset=offset, count=value.numel(), shape=list(value.shape))
            file.write(value.numpy().astype('<f2' if half else '<f4').tobytes()); offset += value.numel()
    layout_path.write_text(json.dumps(layout, indent=2)+'\n')


def write_cpu(model, directory, half=False):
    prefixes = ('predictor.text_encoder.', 'predictor.lstm.', 'predictor.duration_proj.',
                'predictor.shared.', 'text_encoder.lstm.', 'asr_proj.',
                'bert.embeddings.word_embeddings.', 'text_encoder.embedding.', 'style')
    tensors = {k: v for k, v in model.ts.state_dict().items() if k.startswith(prefixes)}
    tensors['decoder.style'] = model.ds.style
    directory = Path(directory)
    _write_tensors(tensors, directory/('cpu.f16' if half else 'cpu.f32'), directory/'cpu.json', half)
    _write_tensors(signal_buffers(model.ds.head), directory/'signal.f32', directory/'signal.json', False)
