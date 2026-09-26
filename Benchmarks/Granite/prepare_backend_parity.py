"""Prepare real-speech attention inputs for BackendParity.swift."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import model_imports  # Locate model authoring from a standalone benchmark invocation.
from ane import EditorLayer, bc1s
from common import load_editor_layers
from tiled import EditorProject, stabilize_editor

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--keys',type=int,default=512,choices=[512,1024])
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    source,_=load_editor_layers(args.checkpoint,0,1)
    layer=EditorProject(stabilize_editor(EditorLayer(source[0]))).eval()
    hidden,cos,sin=[bc1s(torch.from_numpy(np.load(args.reference/f'{name}.npy'))) for name in ['editor_input','rope_cos','rope_sin']]
    q,k,v=layer(hidden,cos,sin)
    length=q.shape[-1]; assert length<=args.keys
    inputs=dict(query=torch.nn.functional.pad(q,(0,1024-length)),key=torch.nn.functional.pad(k,(0,args.keys-length)),value=torch.nn.functional.pad(v,(0,args.keys-length)),mask=torch.zeros(1,args.keys,1,1))
    inputs['mask'][:,length:]=-40000
    manifest={}
    for name,tensor in inputs.items():
        tensor.half().numpy().tofile(args.output/f'{name}.f16')
        manifest[name]=dict(path=f'{name}.f16',shape=list(tensor.shape))
    (args.output/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    editor_inputs=dict(hidden=torch.nn.functional.pad(hidden,(0,1024-length)),cos=torch.nn.functional.pad(cos,(0,1024-length)),sin=torch.nn.functional.pad(sin,(0,1024-length)),mask=torch.zeros(1,1024,1,1))
    editor_inputs['mask'][:,length:]=-40000
    manifest={}
    for name,tensor in editor_inputs.items():
        tensor.half().numpy().tofile(args.output/f'editor_{name}.f16')
        manifest[name]=dict(path=f'editor_{name}.f16',shape=list(tensor.shape))
    (args.output/'editor_inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
