"""Independently check Ultra's native subsampling/VAD against the FP32 head."""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from reference import load, features, identity



@torch.inference_mode()
def source_probabilities(model, state, pcm):
    mel,valid = features(pcm,state)
    hidden = mel.unsqueeze(1); lengths = valid.sum(-1)
    for layer in model.encoder.subsampling.layers:
        hidden = layer(hidden)
        if isinstance(layer,nn.Conv2d) and layer.stride != (1,1):
            lengths = (lengths+2*layer.padding[0]-layer.kernel_size[0])//layer.stride[0]+1
            hidden *= (torch.arange(hidden.shape[2])[None,:]<lengths[:,None])[:,None,:,None]
    hidden = model.encoder.subsampling.linear(hidden.transpose(1,2).flatten(2)).transpose(1,2)
    for name in ['proj','ctx','out']:
        weight,bias = model.vad_weights[name+'.weight'],model.vad_weights[name+'.bias']
        hidden = torch.nn.functional.conv1d(hidden,weight,bias,padding=2 if name=='ctx' else 0)
        if name != 'out': hidden = torch.nn.functional.silu(hidden)
    return hidden.sigmoid()[0,0,:int(lengths[0])].numpy()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','audio','native','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args(); torch.set_num_threads(2)
    model,state = load(a.checkpoint)
    assert identity(model)[0] == 'moondream/parakeet-ultra'
    pcm,rate = sf.read(a.audio,dtype='float32'); assert rate == 16000
    pcm = pcm[:120*16000]
    source = source_probabilities(model,state,pcm)
    native = np.fromfile(a.native,np.float32)
    assert native.shape == source.shape and np.isfinite(native).all()
    result = dict(repository=identity(model)[0],revision=identity(model)[1],frames=len(source),
        max_absolute=float(np.max(np.abs(native-source))),
        mean_absolute=float(np.mean(np.abs(native-source))),
        differing_threshold_frames=np.flatnonzero((source>=.5)!=(native>=.5)).tolist(),
        note='FP32 published convolution/head math versus tiled ANE subsampling and CPU head; normalization over one 120-second source block.')
    a.output.write_text(json.dumps(result,indent=2)+'\n'); print(result)
    source.tofile(a.output.with_suffix('.probabilities.f32'))

if __name__ == '__main__': main()
