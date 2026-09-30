"""Isolate encoder graph size while preserving Phonon-2's exact weight values."""
import argparse
import gc
import json
from pathlib import Path
import sys
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Parakeet'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import load, features
from ane import Encoder, Subsampling
from Phonon.compression import palettize


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers', type=int, nargs='+', default=[1, 4])
    p.add_argument('--group-size', type=int, choices=[0, 1, 2, 4, 8], default=2,
        help='Zero retains dense FP16 weights; positive values share exact palettes.')
    p.add_argument('--frames', type=int, default=192)
    p.add_argument('--vector-size', type=int, choices=[1, 2], default=1)
    p.add_argument('--relative-attention', choices=['fourier','sinusoidal'], default='fourier')
    p.add_argument('--relative-group-size', type=int, choices=[0,1,2,4,8], default=0)
    p.add_argument('--row-local', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    model, state = load(a.checkpoint)
    pcm, rate = sf.read(a.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    capacity = a.frames
    assert capacity > 0 and capacity % 32 == 0
    pcm = pcm[:min(560000,(capacity*8-1)*160)]
    mel, valid = features(pcm, state)
    x = torch.zeros(1, 1, 128, capacity*8)
    x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
    masks = [((torch.arange(capacity*8//d) < (int(valid.sum())+d-1)//d)
        .float()[None,None,:,None]) for d in [2,4,8]]
    hidden = Subsampling(model).eval()(x, *masks)
    active = (int(valid.sum())+7)//8
    mask = (torch.arange(capacity) < active).float()[None,None,None,:]
    for count in a.layers:
        assert 1 <= count <= 24
        directory = a.output/(f'layers{count}-group{a.group_size}' if a.group_size else f'layers{count}-fp16')
        if a.vector_size > 1:
            directory = directory.with_name(directory.name+f'-vector{a.vector_size}')
        if a.row_local:
            directory = directory.with_name(directory.name+'-row-local')
        if a.relative_attention != 'fourier':
            directory = directory.with_name(directory.name+f'-{a.relative_attention}-relgroup{a.relative_group_size}')
        directory.mkdir(parents=True, exist_ok=False)
        module = Encoder(model, capacity, stop=count, relative_attention=a.relative_attention).eval()
        inputs = {'hidden':hidden, 'valid':mask}
        expected = module(**inputs)
        module = palettize(module, inputs, group_size=a.group_size, vector_size=a.vector_size,
            relative_group_size=a.relative_group_size,row_local=a.row_local) if a.group_size else module.half()
        inputs = {k:v.half() for k,v in inputs.items()}
        ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(ep, input_names=list(inputs), output_names=['output'])
        program = converter.to_coreai(); program.optimize(); program.save_asset(directory/'model.aimodel')
        for name, tensor in inputs.items(): tensor.numpy().tofile(directory/(name+'.f16'))
        expected.numpy().tofile(directory/'expected.f32')
        (directory/'manifest.json').write_text(json.dumps(dict(asset=str((directory/'model.aimodel').resolve()),
            inputs={name:dict(path=name+'.f16',shape=list(tensor.shape)) for name,tensor in inputs.items()},
            expected='expected.f32',active_positions=active,output_shape=list(expected.shape),
            flops=0,encoder_layers=count,palette_group_size=a.group_size,
            palette_vector_size=a.vector_size,frame_capacity=capacity,
            palette_row_local=a.row_local,
            relative_attention=a.relative_attention,relative_palette_group_size=a.relative_group_size),indent=2)+'\n')
        print(directory,flush=True)
        del module, ep, converter, program
        gc.collect()


if __name__ == '__main__': main()
