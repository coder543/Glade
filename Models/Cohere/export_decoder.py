"""Export full cached decoder steps; validate separately with validate_decoder.py."""
import argparse,gc,json,time
from pathlib import Path
import torch
from coreai_torch import TorchConverter,get_decomp_table
from reference import load
from decoder import CrossProjection,DecoderStep
from ane import compress

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=448)
    p.add_argument('--cache',type=int,default=256)
    p.add_argument('--caches',type=int,nargs='+',help='Grow the self-attention cache without discarding past states')
    p.add_argument('--batches',type=int,nargs='+',default=[1,8])
    p.add_argument('--precision',choices=['fp16','w8a16'],default='fp16')
    a=p.parse_args(); torch.set_num_threads(2)
    if a.caches: assert a.caches==sorted(set(a.caches)) and a.caches[-1]==1024 and all(n>=16 and n%32==0 for n in a.caches)
    model,_=load(a.checkpoint,dtype=torch.bfloat16)
    model.model.decoder.float(); model.proj_out.float()
    a.output.mkdir(parents=True,exist_ok=True)
    report=[]
    for name,module,outputs in [('decoder_cross',CrossProjection(model),['keys','values']),('decoder_step',DecoderStep(model),['keys','values','decisions'])]:
        converter=TorchConverter()
        module=module.eval()
        for b in a.batches:
            sizes = [a.cache] if name == 'decoder_cross' or not a.caches else a.caches
            for cache in sizes:
                inputs=dict(encoded=torch.zeros(1,1024,b,a.frames)) if name=='decoder_cross' else dict(
                    embedding=torch.zeros(1,1024,1,b),keys=torch.zeros(1,8192,b,cache),values=torch.zeros(1,8192,b,cache),
                    cross_keys=torch.zeros(1,8192,b,a.frames),cross_values=torch.zeros(1,8192,b,a.frames),
                    write=torch.zeros(1,1,1,cache),self_mask=torch.zeros(1,cache,1,1),cross_mask=torch.zeros(1,a.frames,1,b))
                if b==a.batches[0] and cache==sizes[0]: module=compress(module,inputs,a.precision)
                inputs={k:v.half() for k,v in inputs.items()}
                ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
                function=f'batch_{b}' + (f'_cache_{cache}' if name=='decoder_step' and a.caches else '')
                converter.add_exported_program(ep,entrypoint_name=function,input_names=list(inputs),output_names=outputs)
        program=converter.to_coreai(); program.optimize(); program.save_asset(a.output/(name+'.aimodel'))
        print('Saved',name,flush=True)
        del module,program,converter,ep; gc.collect()
    (a.output/'decoder-graph.json').write_text(json.dumps(dict(batches=a.batches,frames=a.frames,cache=a.cache,cache_buckets=a.caches,precision=a.precision,cache_layout="time_contiguous"),indent=2)+'\n')

if __name__=='__main__': main()
