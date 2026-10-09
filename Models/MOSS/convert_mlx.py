"""Bounded, tensor-at-a-time Mac control conversion for MOSS-TTS-v1.5.

This is a GPU reference control, not the Core AI bundle exporter. Never load or
evaluate the complete unquantized language model on the 16 GB development Mac.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time


def main():
    import mlx.core as mx
    import numpy as np
    from safetensors import safe_open

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--codec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bits',type=int,choices=[4,6,8],default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_cache_limit(128*1024**2)
    mx.set_memory_limit(3*1024**3)
    records=[];quantized={};started=time.perf_counter()

    def convert(source,destination,decoder_only=False):
        destination.mkdir(exist_ok=True)
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        # One output shard per source tensor keeps live authoring memory bounded.
        for number,(name,filename) in enumerate(index.items()):
            if decoder_only and not name.startswith(('decoder.','quantizer.')):continue
            with safe_open(str(source/filename),framework='pt',device='cpu') as f:
                tensor=f.get_tensor(name)
                array=tensor.float().numpy()
                weight=mx.array(array,dtype=mx.float16)
                del tensor,array
                bits=8 if name.startswith('lm_heads.') and not name.startswith('lm_heads.0.') else a.bits
                use_quant=not decoder_only and weight.ndim==2 and name.endswith('.weight') and not name.startswith('emb_ext.')
                if use_quant:
                    packed,scales,biases=mx.quantize(weight,group_size=64,bits=bits)
                    mx.eval(packed,scales,biases)
                    values={name:packed,name[:-6]+'scales':scales,name[:-6]+'biases':biases}
                    quantized[name[:-7]]=dict(group_size=64,bits=bits,mode='affine')
                else:
                    mx.eval(weight);values={name:weight}
                output=destination/f'tensor-{number:04d}.safetensors'
                mx.save_safetensors(str(output),values)
                row=dict(name=name,shape=list(weight.shape),quantized_bits=bits if use_quant else None,
                         output=output.name,bytes=output.stat().st_size,
                         authoring_peak_gpu_bytes=mx.get_peak_memory())
                records.append(row)
                if number%20==0:print(('codec' if decoder_only else 'language'),number,name,flush=True)
                del weight,values
                if use_quant:del packed,scales,biases
                mx.clear_cache();gc.collect()

    convert(a.checkpoint,a.output)
    convert(a.codec,a.output/'audio_tokenizer',True)
    for name in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','merges.txt','vocab.json']:
        shutil.copy2(a.checkpoint/name,a.output/name)
    shutil.copy2(a.codec/'config.json',a.output/'audio_tokenizer/config.json')
    report=dict(language_bits=a.bits,group_size=64,audio_head_bits=8,
                audio_embeddings='FP16',codec='FP16 decoder/quantizer only',
                modules=quantized,tensors=records,seconds=time.perf_counter()-started,
                bytes=sum(row['bytes'] for row in records))
    (a.output/'packing.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Converted',report['bytes']/1e9,'GB in',report['seconds'],'seconds',flush=True)


if __name__=='__main__':main()
