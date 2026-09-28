"""Separate W8 weight error from native runtime error on sequential fixtures."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch
from checkpoint import load, prompt_inputs
from encoder import Encoder, compress


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--fixtures', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fp16-projector', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((a.fixtures/'probe.json').read_text())
    model, processor, _, _ = load(a.checkpoint)
    history = manifest['history_positions']
    module = Encoder(model, cache_history=history).eval()
    _, prompt = prompt_inputs(model, processor, manifest['language'])
    if manifest['output_channels'] == 1024:
        module.has_prompt = False; module.project = torch.nn.Identity(); prompt = ()
    del model, processor
    gc.collect()
    keys = torch.zeros(24,1024,1,history); values = torch.zeros_like(keys)
    convolutions = torch.zeros(24,1024,1,8)
    first = torch.from_numpy(np.fromfile(a.fixtures/manifest['steps'][0]['input'],dtype=np.float16).copy()).float().reshape(1,1024,1,14)
    inputs = (first,keys,values,convolutions,torch.zeros(1,history+14,1,1),*prompt)
    module = compress(module,inputs,fp16_projector=a.fp16_projector).float()
    tensors = a.output.with_suffix('')
    tensors.mkdir(parents=True, exist_ok=True)
    results=[]
    for i,step in enumerate(manifest['steps']):
        hidden=torch.from_numpy(np.fromfile(a.fixtures/step['input'],dtype=np.float16).copy()).float().reshape(1,1024,1,14)
        expected=torch.from_numpy(np.fromfile(a.fixtures/step['expected'],dtype=np.float32).copy()).reshape(1,manifest['output_channels'],1,14)
        mask=torch.zeros(1,history+14,1,1);mask[:,:history-step['history']]=-40000
        actual,keys,values,convolutions=module(hidden,keys,values,convolutions,mask,*prompt)
        actual.detach().contiguous().numpy().tofile(tensors/f'encoded-{i}.f32')
        error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        results.append(error);print('Quantized FP32 step',i,'relative RMS',error,flush=True)
    a.output.write_text(json.dumps(dict(relative_rms=results,fp16_projector=a.fp16_projector),indent=2)+'\n')


if __name__=='__main__':main()
