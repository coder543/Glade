"""Original FP32 codec fixtures, evaluated on CPU in the disposable workspace."""
import argparse
from pathlib import Path


def main():
    import numpy as np
    import torch
    from transformers import AutoModel
    from safetensors.torch import save_file
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--codec',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(8)
    model=AutoModel.from_pretrained(str(a.codec),trust_remote_code=True,dtype=torch.float32).eval()
    output=a.fixture/'codec';output.mkdir(exist_ok=True)
    def write(name,values):
        save_file({k:v.detach().cpu().contiguous() for k,v in values.items()},str(output/(name+'.safetensors')))
    with torch.inference_mode():
        codes=torch.from_numpy(np.load(a.fixture/'audio-codes.npy')).long().T[:,None]
        hidden=model.quantizer.decode_codes(codes)
        write('quantized-latent',{'hidden':hidden})
        for index,module in enumerate(model.decoder):
            if not hasattr(module,'transformer'):
                hidden,_=module(hidden,torch.tensor([hidden.shape[-1]]))
                continue
            write(f'stage-{index}-input',{'hidden':hidden})
            x=module.input_proj(hidden.transpose(1,2))
            for layer_index,layer in enumerate(module.transformer.layers):
                if layer_index%4==0:write(f'stage-{index}-group-{layer_index//4}-input',{'hidden':x})
                x=layer(x)
                if layer_index%4==3:
                    write(f'stage-{index}-group-{layer_index//4}-output',{'hidden':x})
                    print('Saved source stage',index,'group',layer_index//4,flush=True)
            hidden=module.output_proj(x).transpose(1,2)
            write(f'stage-{index}-output',{'hidden':hidden})
        write('waveform',{'hidden':hidden})
        print('Saved original FP32 codec fixtures',hidden.shape,flush=True)


if __name__=='__main__':main()
