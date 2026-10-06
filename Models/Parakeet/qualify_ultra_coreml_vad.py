"""Compare the tiled Core ML speech head with Ultra's original FP32 head.

Explicit native inference only; not part of routine unit tests. Full source
blocks retain the original physical frontend frame and stride-only masks.
"""
import argparse
import json
from pathlib import Path
import time

import coremltools as ct
import numpy as np
import soundfile as sf
import torch

from reference import load, features, identity
from qualify_ultra_vad import source_probabilities


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'bundle', 'audio', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seconds', type=float, default=120)
    a = p.parse_args()
    torch.set_num_threads(2)
    metadata = json.loads((a.bundle/'metadata.json').read_text())
    assert metadata['repository'] == 'moondream/parakeet-ultra' and metadata['vad']['block_seconds'] == 120
    capacity = metadata['frame_buckets'][0]
    model, state = load(a.checkpoint)
    assert identity(model)[0] == metadata['repository']
    pcm, rate = sf.read(a.audio,dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:int(a.seconds*16000)]
    native = ct.models.MLModel(str(a.bundle/'vad.mlpackage'),compute_units=ct.ComputeUnit.CPU_AND_NE,
        optimization_hints={'specializationStrategy':ct.SpecializationStrategy.Default})
    blocks = []
    native_all, source_all = [], []
    for first_sample in range(0,len(pcm),120*16000):
        block = pcm[first_sample:first_sample+120*16000]
        source = source_probabilities(model,state,block)
        mel, valid = features(block,state)
        mel = mel[0].numpy(); valid = int(valid.sum())
        physical = mel.shape[0]; physical_frames = (physical+7)//8
        frames = (valid+7)//8
        probabilities = np.zeros(frames,np.float32)
        start = time.perf_counter()
        for first in range(0,frames,capacity-16):
            start_frame = max(0,first-8); start_mel = start_frame*8
            count = min(capacity-16,frames-first); offset = first-start_frame
            x = np.zeros((1,1,128,capacity*8),np.float16)
            available = min(capacity*8,physical-start_mel)
            x[0,0,:,:available] = mel[start_mel:start_mel+available].T
            inputs = {'mel':x}
            for i,divisor in enumerate([2,4,8]):
                mask = (np.arange(capacity*8//divisor)<(valid-start_mel+divisor-1)//divisor)
                inputs['mask'+str(i+1)] = mask.astype(np.float16)[None,None,:,None]
            inputs['valid'] = (np.arange(capacity)<physical_frames-start_frame).astype(np.float16)[None,None,None,:]
            result = native.predict(inputs)['probabilities'].reshape(-1)
            probabilities[first:first+count] = result[offset:offset+count]
        assert source.shape == probabilities.shape and np.isfinite(probabilities).all()
        differing = np.flatnonzero((source>=.5)!=(probabilities>=.5)).tolist()
        blocks.append(dict(start_sample=first_sample,samples=len(block),frames=frames,
            native_prediction_seconds=time.perf_counter()-start,
            mean_absolute=float(np.abs(source-probabilities).mean()),
            max_absolute=float(np.abs(source-probabilities).max()),differing_threshold_frames=differing))
        native_all.append(probabilities); source_all.append(source)
        print('block',first_sample,'mean',blocks[-1]['mean_absolute'],'threshold differences',len(differing),flush=True)
    np.concatenate(native_all).tofile(a.output.with_suffix('.native.f32'))
    np.concatenate(source_all).tofile(a.output.with_suffix('.source.f32'))
    report=dict(complete=True,repository=metadata['repository'],revision=metadata['revision'],
        seconds=len(pcm)/16000,blocks=blocks,
        scope='Full-block source features and original FP32 head versus tiled Core ML graph; this control does not measure the Swift frontend or final ASR speed.')
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__': main()
