"""Generate compact model-free Swift source-filter goldens from pinned author code."""
import argparse
import json
from pathlib import Path
import torch
from reference import source_head_classes, head_parameters, signal_buffers, render_head, SOURCE_REVISION


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Refusing to overwrite an existing fixture')
    torch.set_num_threads(2); torch.manual_seed(20261020)
    source = source_head_classes(args.source); head = source['SourceFilterHead2']().eval()
    f0 = torch.tensor([[173.25, 0.0, 290.5, 5200.0]])
    latent = torch.randn(1, 128, f0.numel())*0.2
    noise = torch.randn(1, f0.numel()*300); initial_cycles = 1234567.123
    parameters, burst = head_parameters(head, latent)
    controls = render_head(head, parameters, burst, f0, noise, initial_cycles, sine_bank=source['sine_bank'])
    expected = head(latent, f0, noise=noise, c0=torch.tensor([initial_cycles], dtype=torch.float64))
    torch.testing.assert_close(controls['waveform'], expected, rtol=1e-6, atol=1e-6)
    flat = lambda value: value.detach().float().reshape(-1).tolist()
    fixture = dict(source_revision=SOURCE_REVISION, n=f0.numel(), initialCycles=initial_cycles,
                   f0=flat(f0), noise=flat(noise), parameters=flat(parameters), burst=flat(burst),
                   buffers={name: flat(value) for name, value in signal_buffers(head).items()},
                   source=flat(controls['source']), cycles=flat(controls['cycles']), voiced=flat(controls['voiced']),
                   pcm=flat(controls['waveform']), mainReal=flat(controls['harmonic_real']),
                   mainImag=flat(controls['harmonic_imag']), spectrumReal=flat(controls['spectrum_real']),
                   spectrumImag=flat(controls['spectrum_imag']), mainPCM=flat(controls['main_pcm']),
                   burstPCM=flat(controls['burst_pcm']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, separators=(',', ':'))+'\n')
    print(args.output, args.output.stat().st_size, 'bytes', flush=True)


if __name__ == '__main__': main()
