"""Kokoro v1.0 reference and numerical fixtures. Assets stay outside Git."""
from pathlib import Path
import json
import torch
from unittest.mock import patch
from upstream import model_class, quiet_pipeline, english_g2p
KModel = model_class()

REPOSITORY = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"


def load(directory):
    directory = Path(directory)
    model = KModel(repo_id=REPOSITORY, config=str(directory / "config.json"),
                   model=str(directory / "kokoro-v1_0.pth")).eval()
    # Materialize the original normalized kernels before copying them into
    # channel-first graphs. Old weight_norm caches can otherwise be stale.
    for module in model.modules():
        if hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
        elif hasattr(module, "parametrizations") and "weight" in module.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    return model


def voice(directory, name, phonemes):
    pack = torch.load(Path(directory) / "voices" / (name + ".pt"), weights_only=True)
    return pack[len(phonemes) - 1]


@torch.no_grad()
def stages(model, phonemes, style, speed=1.0, seed=42):
    ids = torch.tensor([[0, *[model.vocab[p] for p in phonemes], 0]])
    length = torch.tensor([ids.shape[1]])
    mask = torch.zeros_like(ids, dtype=torch.bool)
    bert = model.bert_encoder(model.bert(ids, attention_mask=(~mask).int())).transpose(1, 2)
    d = model.predictor.text_encoder(bert, style[:, 128:], length, mask)
    duration_hidden, _ = model.predictor.lstm(d)
    durations = (model.predictor.duration_proj(duration_hidden).sigmoid().sum(-1) / speed).round().clamp(min=1).long()[0]
    index = torch.repeat_interleave(torch.arange(ids.shape[1]), durations)
    expanded = d[:, index, :]
    shared, _ = model.predictor.shared(expanded)
    f0, noise = model.predictor.F0Ntrain(expanded.transpose(1, 2), style[:, 128:])
    text = model.text_encoder(ids, length, mask)
    asr = text[:, :, index]
    decoder = model.decoder
    pitch_down = decoder.F0_conv(f0[:, None])
    noise_down = decoder.N_conv(noise[:, None])
    latent = decoder.encode(torch.cat([asr, pitch_down, noise_down], 1), style[:, :128])
    residual = decoder.asr_res(asr)
    for block in decoder.decode:
        latent = block(torch.cat([latent, residual, pitch_down, noise_down], 1), style[:, :128])
    generator = decoder.generator
    torch.manual_seed(seed)
    random_like = torch.randn_like
    normals = {}
    def capture_noise(value, *args, **kwargs):
        result = random_like(value, *args, **kwargs)
        if value.shape[-1] == 9: normals['gaussian'] = result
        return result
    with patch('torch.randn_like', capture_noise):
        source, _, _ = generator.m_source(generator.f0_upsamp(f0[:, None]).transpose(1, 2))
    magnitude, phase = generator.stft.transform(source.transpose(1, 2).squeeze(1))
    harmonics = torch.cat([magnitude, phase], 1)
    x = latent
    for i in range(generator.num_upsamples):
        x_source = generator.noise_res[i](generator.noise_convs[i](harmonics), style[:, :128])
        x = generator.ups[i](torch.nn.functional.leaky_relu(x, .1))
        if i == generator.num_upsamples - 1:
            x = generator.reflection_pad(x)
        x = x + x_source
        x = sum(generator.resblocks[i * generator.num_kernels + j](x, style[:, :128])
                for j in range(generator.num_kernels)) / generator.num_kernels
    spectrum = generator.conv_post(torch.nn.functional.leaky_relu(x))
    waveform = generator.stft.inverse(spectrum[:, :11].exp(), spectrum[:, 11:].sin())
    return dict(ids=ids, style=style, bert=bert, duration_encoding=d, durations=durations,
                text=text, expanded=expanded, shared=shared, asr=asr, f0=f0, noise=noise,
                latent=latent, harmonics=harmonics, spectrum=spectrum, waveform=waveform,
                gaussian=normals['gaussian'])


def phonemize(text, frontend):
    pipeline = quiet_pipeline(english_g2p(frontend))
    return [result.phonemes for result in pipeline(text)]


def relative(actual, expected):
    return float(torch.linalg.vector_norm(actual.float() - expected.float()) /
                 torch.linalg.vector_norm(expected.float()).clamp(min=1e-12))


def write_cpu_weights(model, directory):
    prefixes = ("predictor.text_encoder.", "predictor.lstm.", "predictor.duration_proj.",
                "predictor.shared.", "text_encoder.lstm.", "decoder.generator.m_source.l_linear.",
                "bert.embeddings.word_embeddings.", "text_encoder.embedding.")
    layout, offset = {}, 0
    with open(Path(directory) / "cpu.f32", "wb") as output:
        for name, value in model.state_dict().items():
            if not name.startswith(prefixes):
                continue
            value = value.detach().float().contiguous()
            layout[name] = dict(offset=offset, count=value.numel(), shape=list(value.shape))
            output.write(value.numpy().tobytes())
            offset += value.numel()
    (Path(directory) / "cpu.json").write_text(json.dumps(layout, indent=2) + "\n")
