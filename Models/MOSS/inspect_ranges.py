"""Unquantized upstream activation-range audit on the larger reference host."""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import torch
    from transformers import AutoModel
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    model=AutoModel.from_pretrained(str(a.checkpoint),trust_remote_code=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    ids=np.concatenate([np.load(a.fixture/'prompt-ids.npy'),
                        np.load(a.fixture/'assistant-ids.npy')[None]],axis=1)
    ids=torch.from_numpy(ids).to('cuda')
    rows=[]
    def prehook(index):
        def record(module,inputs):
            x=inputs[0].float()
            rows.append(dict(layer=index,mlp_product_max=float(x.abs().max()),
                             mlp_product_over_fp16=int((x.abs()>65504).sum())))
        return record
    for i,layer in enumerate(model.language_model.layers):
        layer.mlp.down_proj.register_forward_pre_hook(prehook(i))
    with torch.inference_mode():
        result=model.language_model(inputs_embeds=model.get_input_embeddings(ids),
            use_cache=False,output_hidden_states=True)
        hidden=[]
        for i,value in enumerate(result.hidden_states):
            x=value.float()
            hidden.append(dict(position=i,maximum=float(x.abs().max()),
                               over_fp16=int((x.abs()>65504).sum()),rms=float(x.square().mean().sqrt())))
    report=dict(positions=ids.shape[1],hidden_states=hidden,mlp=rows,
                largest_hidden=max(row['maximum'] for row in hidden),
                largest_mlp_product=max(row['mlp_product_max'] for row in rows))
    (a.fixture/'activation-ranges.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
