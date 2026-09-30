"""Isolate lossless palette group sizes on an actual Phonon FFN projection."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig, ModuleKMeansPalettizerConfig, PalettizationSpec
from coreai_opt.palettization.spec.granularity import PerGroupedChannelGranularity
from container import _five_value
from compression import ExactVectorPalette
from torch.nn.utils import parametrize
from uint3_probe import uint3_constants


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--groups',type=int,nargs='+',default=[0,1,2,8],
        help='Zero is the dense FP16 control; positive values share a lossless palette across that many output rows.')
    p.add_argument('--vector-size',type=int,choices=[1,2],default=1)
    p.add_argument('--uint3',action='store_true',help='Probe the authoring schema\'s 3-bit scalar LUT format')
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(543)
    with (a.checkpoint/'model.fermion').open('rb') as f:
        header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for record in header['index']:
            if record['n'] == 'encoder.layers.0.feed_forward1.linear1':
                assert record['k'] == 'five_value'
                weights = torch.from_numpy(_five_value(f.read(record['b']),record['shape']))
                break
            f.seek(record['b'],1)
        else: raise ValueError('missing FFN projection')
    x = torch.randn(1,1024,1,192).half()
    expected = torch.nn.functional.conv2d(x.float(),weights.float()[:,:,None,None])
    for group in a.groups:
        assert group in (0,1,2,4,8)
        assert group % a.vector_size == 0
        bits = (6 if group <= 4 else 8) if a.vector_size == 2 else (4 if group <= 2 else 6)
        if a.uint3:
            assert group == 1 and a.vector_size == 1
            bits = 3
        directory = a.output/(f'lut{bits}-group{group}' if group else 'fp16')
        if a.vector_size > 1:
            directory = directory.with_name(directory.name+f'-vector{a.vector_size}')
        directory.mkdir(parents=True,exist_ok=False)
        module = nn.Sequential(nn.Conv2d(1024,4096,1,bias=False,device='meta'))
        module[0].weight = nn.Parameter(weights.float()[:,:,None,None])
        if group and a.vector_size == 2:
            module = module.half()
            parametrize.register_parametrization(module[0],'weight',
                ExactVectorPalette(module[0].weight,group),unsafe=True)
        elif group:
            config = KMeansPalettizerConfig(global_config=None)
            config.set_module_type(nn.Conv2d,ModuleKMeansPalettizerConfig(op_state_spec={'weight':PalettizationSpec(
                n_bits=bits,cluster_dim=a.vector_size,
                granularity=PerGroupedChannelGranularity(axis=0,group_size=group))},
                rounding_precision=10,enable_fast_kmeans_mode=a.vector_size == 1))
            palette = KMeansPalettizer(module,config)
            palette.prepare((x.float(),))
            module = palette.finalize()
        module = module.half().eval()
        assert torch.equal(module[0].weight[:,:,0,0],weights)
        ep = torch.export.export(module,(x,)).run_decompositions(get_decomp_table())
        with uint3_constants() if a.uint3 else nullcontext():
            converter = TorchConverter()
            converter.add_exported_program(ep,input_names=['hidden'],output_names=['output'])
            program=converter.to_coreai();program.optimize();program.save_asset(directory/'model.aimodel')
        x.numpy().tofile(directory/'input.f16');expected.numpy().tofile(directory/'expected.f32')
        (directory/'manifest.json').write_text(json.dumps(dict(asset=str((directory/'model.aimodel').resolve()),
            inputs={'hidden':dict(path='input.f16',shape=list(x.shape))},expected='expected.f32',
            active_positions=192,output_shape=list(expected.shape),flops=2*192*1024*4096,
            palette_bits=bits if group else None,palette_group_size=group,
            palette_vector_size=a.vector_size),indent=2)+'\n')
        print(directory,flush=True)


if __name__ == '__main__': main()
