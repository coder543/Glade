"""One real MOSS layer with dynamic live lanes and cache length on Core AI GPU.

Uses the native GPU-shape probe to measure growing/shrinking batches, with and
without the public frequent-reshape hint. This is not an entire language model.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode
from safetensors.torch import load_file
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.cache_utils import DynamicCache
from gpu import Decode


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'fixture', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2); args.output.mkdir(parents=True, exist_ok=True)
    config = Qwen3Config(**json.loads((args.checkpoint/'config.json').read_text())['language_config'])
    config._attn_implementation = 'eager'
    source = Qwen3DecoderLayer(config, 0).float().eval()
    source.load_state_dict(load_file(str(args.fixture/'language-layer-0.safetensors')))
    hidden = load_file(str(args.fixture/'prompt-reference.safetensors'))['embeddings']
    count = hidden.shape[1]
    angles = torch.arange(count+1)[:,None]*torch.exp(torch.arange(0,128,2)*(-torch.log(torch.tensor(1000000.))/128))[None,:]
    cosine, sine = angles.cos().repeat(1,2), angles.sin().repeat(1,2)
    cache = DynamicCache(config=config)
    source(hidden, attention_mask=torch.where(torch.arange(count)[None,:]<=torch.arange(count)[:,None],0.,-40000.)[None,None],
           position_embeddings=(cosine[:count][None],sine[:count][None]), past_key_values=cache)
    keys, values = cache.layers[0].keys, cache.layers[0].values
    module = Decode(source).eval()

    def inputs(batch, capacity):
        counts = torch.tensor([count-i%16 for i in range(batch)])
        k = torch.zeros(batch,1024,1,capacity); v = torch.zeros_like(k)
        for lane, n in enumerate(counts):
            k[lane,:,:,:n] = keys[:,:,:n].transpose(2,3).reshape(1024,1,n)
            v[lane,:,:,:n] = values[:,:,:n].transpose(2,3).reshape(1024,1,n)
        mask = torch.where(torch.arange(capacity+1)[None,:]<counts[:,None],0.,-40000.)[:,:,None,None]
        mask[:,-1] = 0
        return dict(hidden=hidden[:,-1:].transpose(1,2).unsqueeze(2).repeat(batch,1,1,1)/8,
                    cos=cosine[counts,:,None,None], sin=sine[counts,:,None,None], mask=mask, keys=k, values=v)

    cases = []
    # Deliberately revisit smaller shapes after large ones, including an odd lane count.
    for batch, capacity in [(1,512),(2,512),(4,512),(8,512),(16,512),(7,777),(2,1024),(1,512)]:
        values_in = inputs(batch,capacity); expected = module(**values_in)
        files_in, files_out = {}, {}
        label = f'{len(cases)}-b{batch}-c{capacity}'
        for name, value in values_in.items():
            path=f'{label}-{name}.f16'; value.half().numpy().tofile(args.output/path)
            files_in[name]=dict(path=path,shape=list(value.shape))
        for name, value in zip(['hidden','keys','values'],expected):
            path=f'{label}-{name}.f32'; value.numpy().tofile(args.output/path)
            files_out[name]=dict(path=path,shape=list(value.shape))
        cases.append(dict(batch=batch,context=capacity,inputs=files_in,outputs=files_out))
    example = inputs(4,512)
    quantization = QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    quantization.set_module_type(nn.Linear,ModuleQuantizerConfig.presets.w4_per_block(block_size=64,axis=1))
    quantizer=Quantizer(module,quantization); quantizer.prepare(tuple(example.values())).half()
    module=quantizer.finalize().half()
    lane=torch.export.Dim('lanes',min=1,max=32)
    context=torch.export.Dim('context',min=128,max=8192)
    dynamic=({0:lane},{0:lane},{0:lane},{0:lane,1:context+1},{0:lane,3:context},{0:lane,3:context})
    start=time.perf_counter()
    ep=torch.export.export(module,tuple(value.half() for value in example.values()),dynamic_shapes=dynamic).run_decompositions(get_decomp_table())
    converter=TorchConverter().add_exported_program(ep,entrypoint_name='decode',input_names=list(example),output_names=['hidden','keys','values'])
    program=converter.to_coreai(); program.optimize(); program.save_asset(args.output/'dynamic.aimodel')
    report=dict(cases=cases,export_seconds=time.perf_counter()-start,
                scope='One of 36 MOSS language layers, W4A16. Dynamic batch/cache qualification and GPU throughput only.')
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Exported dynamic GPU control in',report['export_seconds'],'seconds',flush=True)


if __name__ == '__main__':
    main()
