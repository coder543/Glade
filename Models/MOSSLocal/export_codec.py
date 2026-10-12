"""Export the v2 stereo codec using bounded four-layer Core AI graphs."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from coreai_torch import TorchConverter, get_decomp_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'MOSS'))
from codec_graphs import Group, SplitProjection
from export_swift_resources import main as write_boundaries


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--direct-projections',action='store_true',help='Export the unsplit GPU precision control')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.checkpoint/'config.json').read_text())
    assert config['number_channels'] == 2 and config['sample_rate'] == 48000
    index = json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    def read(names):
        result = {}
        for name in names:
            with safe_open(str(args.checkpoint/index[name]), framework='pt') as f:
                canonical = name.replace('.self_attn.in_proj.weight','.self_attn.in_projs.0.weight')\
                    .replace('.self_attn.out_proj.weight','.self_attn.out_projs.0.weight')\
                    .replace('.ffn.0.weight','.linear1.weight').replace('.ffn.2.weight','.linear2.weight')
                result[canonical] = f.get_tensor(name)
        return result
    resources = read([n for n in index if n.startswith('quantizer.') or
                      (n.startswith('decoder.') and '.transformer.' not in n)])
    save_file(resources, str(args.output/'resources.safetensors'))
    del resources
    rows, rate = [], 12.5
    for stage, spec in enumerate(config['decoder_kwargs']):
        if spec['module_type'] == 'PatchedPretransform':
            rate *= spec['patch_size']
            continue
        positions = args.frames * round(rate/12.5)
        window = round(rate * spec['context_duration'])
        capacity = 1 << (window-1).bit_length()
        for group in range(spec['num_layers']//4):
            prefix = f'decoder.{stage}.transformer.layers.'
            state = read([n for n in index if n.startswith(prefix) and
                          int(n[len(prefix):].split('.')[0]) in range(group*4, group*4+4)])
            module = Group(state, stage, group*4, 4, spec['num_heads'], fold_scales=False).eval()
            if not args.direct_projections:
                for layer in module.layers:
                    for key in ['qkv','out','up','down']:
                        setattr(layer,key,SplitProjection(getattr(layer,key)))
            channels = spec['d_model']
            torch.manual_seed(stage*100+group)
            hidden = torch.randn(1, channels, 1, positions)*0.1
            angle = torch.arange(positions)[:,None]*torch.exp(torch.arange(32)*(-torch.log(torch.tensor(10000.))*2/64))[None]
            cos, sin = [f(angle).repeat(1,2).T[None,:,None] for f in [torch.cos,torch.sin]]
            delta = torch.arange(positions)[None,:]-torch.arange(positions)[:,None]
            mask = torch.cat([torch.full((capacity,positions),-40000.), torch.where((delta>=0)&(delta<window),0.,-40000.)],0)[None,:,None]
            inputs = dict(hidden=hidden, cos=cos, sin=sin, mask=mask,
                          keys=torch.zeros(1,channels*4,1,capacity), values=torch.zeros(1,channels*4,1,capacity))
            # Retain a deterministic group fixture for post-specialization checks.
            name = f'codec-{stage}-{group}'
            expected = module(**inputs)
            fixture = {**inputs, **dict(zip(['expected','expected_keys','expected_values'],expected))}
            save_file({k:v.contiguous() for k,v in fixture.items()}, str(args.output/(name+'-fixture.safetensors')))
            module.half()
            fp16 = {k:v.half() for k,v in inputs.items()}
            ep = torch.export.export(module, tuple(fp16.values())).run_decompositions(get_decomp_table())
            converter = TorchConverter().add_exported_program(ep, input_names=list(inputs), output_names=['hidden','next_keys','next_values'])
            program = converter.to_coreai(); program.optimize(); program.save_asset(args.output/(name+'.aimodel'))
            rows.append(dict(name=name,stage=stage,group=group,layers=4,channels=channels,heads=spec['num_heads'],
                             positions=positions,window=window,cache_capacity=capacity))
            print('Exported',name,flush=True)
            del state,module,inputs,expected,ep,converter,program,fp16
            gc.collect()
    metadata = dict(schema_version=2,model_family='moss_audio_tokenizer_decoder',sample_rate=48000,channels=2,
        downsample_rate=3840,code_frame_rate=12.5,codebooks=12,codebook_size=1024,chunk_frames=args.frames,groups=rows,
        repository='OpenMOSS-Team/MOSS-Audio-Tokenizer-v2',revision='f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169',
        precision='w16a16',rotary_layout='paired_channels_reordered_to_halves',
        preferred_compute_unit_kind='gpu' if args.direct_projections else 'ane',
        projection_reduction_channels=None if args.direct_projections else 256)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    shutil.copy2(args.checkpoint/'config.json', args.output/'upstream-config.json')
    sys.argv = ['export_swift_resources','--codec',str(args.output)]
    write_boundaries()


if __name__ == '__main__':
    main()
