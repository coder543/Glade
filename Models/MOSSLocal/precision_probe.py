"""Export isolated, native-equivalent codec formulations for ANE qualification."""
import argparse
import gc
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from coreai_torch import TorchConverter, get_decomp_table

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MOSS'))
from codec_graphs import Group, SplitProjection


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',choices=['robust_norm','fp32_norm','fp32_norm_attention','split_projection'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    state={}
    for k,shard in index.items():
        if k.startswith('decoder.0.transformer.layers.') and int(k.split('.')[4])<4:
            name=k.replace('.self_attn.in_proj.weight','.self_attn.in_projs.0.weight')\
                .replace('.self_attn.out_proj.weight','.self_attn.out_projs.0.weight')\
                .replace('.ffn.0.weight','.linear1.weight').replace('.ffn.2.weight','.linear2.weight')
            with safe_open(str(a.checkpoint/shard),framework='pt') as f:state[name]=f.get_tensor(k)
    fixture=load_file(str(a.fixture)); inputs={k:fixture[k] for k in ['hidden','cos','sin','mask','keys','values']}
    fp16={k:v.half() for k,v in inputs.items()}
    variants={'robust_norm':dict(robust=True),'fp32_norm':dict(fp32_norm=True),
              'fp32_norm_attention':dict(fp32_norm=True,fp32_attention=True),'split_projection':{}}
    if a.variant:variants={a.variant:variants[a.variant]}
    report_path=a.output/'authoring-numerics.json'
    reports=json.loads(report_path.read_text()) if report_path.exists() else {}
    for name,options in variants.items():
        model=Group(state,0,0,4,20,fold_scales=False,**options).eval()
        if name=='split_projection':
            for layer in model.layers:
                for key in ['qkv','out','up','down']:setattr(layer,key,SplitProjection(getattr(layer,key)))
        reference=fixture['expected']; actual=model(**inputs)[0]
        relative=float(((actual-reference).square().sum()/reference.square().sum()).sqrt())
        assert relative<1e-5,(name,relative)
        model.half(); actual=model(**fp16)[0].float()
        assert torch.isfinite(actual).all()
        reports[name]=dict(authoring_fp32_relative_rms=relative,
                          torch_fp16_relative_rms=float(((actual-reference).square().sum()/reference.square().sum()).sqrt()))
        ep=torch.export.export(model,tuple(fp16.values())).run_decompositions(get_decomp_table())
        converter=TorchConverter().add_exported_program(ep,input_names=list(inputs),output_names=['hidden','next_keys','next_values'])
        program=converter.to_coreai();program.optimize();asset=a.output/(name+'.aimodel');program.save_asset(asset)
        tensors={}
        for key,value in fp16.items():
            path=a.output/(key+'.f16')
            path.write_bytes(value.contiguous().numpy().tobytes())
            tensors[key]=dict(path=path.name,shape=list(value.shape))
        (a.output/'expected.f32').write_bytes(reference.contiguous().numpy().tobytes())
        manifest=dict(asset=str(asset),function='main',expected='expected.f32',output_name='hidden',inputs=tensors,
                      output_shape=list(reference.shape),active_positions=16,capture_path=name+'-actual.f16')
        (a.output/(name+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
        print(name,reports[name],flush=True)
        del model,actual,ep,converter,program;gc.collect()
    report_path.write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
