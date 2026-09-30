"""Partition Phonon's encoder without changing its attention context or weights."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Parakeet'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import load, features, encode, decode, vocabulary
from ane import Encoder, Subsampling
from Phonon.compression import palettize
from Phonon.compact_decoder import write_decoder


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True, help='Matching subsampling/decoder assets and frontend sidecars')
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers-per-stage', type=int, choices=[1,2,3,4,6,8,12], default=4)
    p.add_argument('--group-size', type=int, choices=[0,1,2,4,8], default=2,
        help='Zero retains dense FP16 weights; positive values share exact palettes.')
    p.add_argument('--publisher-cuts', action='store_true', help='Use the publisher\'s 25–35-second pause policy')
    a = p.parse_args()
    torch.set_num_threads(2)
    metadata = json.loads((a.base/'metadata.json').read_text())
    assert metadata['repository'] == 'FermionResearch/Phonon-2'
    assert len(metadata['frame_buckets']) == 1 and not metadata.get('fused_subsampling',False)
    assert metadata.get('subsampling_valid_mask') is True
    assert metadata['relative_attention'] == 'fourier' and metadata.get('query_tile',0) == 0
    assert not any(metadata.get(name,False) for name in ['wide_spatial_projections','fused_qkv',
        'split_glu','native_layer_norm','bounded_norm_variance','accurate_silu'])
    capacity = metadata['frame_buckets'][0]
    if a.publisher_cuts: assert (capacity*8-1)/100 >= 35
    assert metadata.get('encoder_batch_size',1) == 1
    a.output.mkdir(parents=True,exist_ok=False)
    boundaries = list(range(0,25,a.layers_per_stage))
    metadata.update(encoder_stage_boundaries=boundaries, palette_group_size=a.group_size,
        precision='fp16' if a.group_size == 0 else 'lut4a16' if a.group_size <= 2 else 'lut6a16')
    if a.publisher_cuts:
        metadata['phonon_chunking'] = dict(minimum_seconds=25,maximum_seconds=35,target_seconds=30,
            block_seconds=.05,noise_floor_rms=.004,gate_ratio=.18,silence_peak_threshold=.0001)
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for name in ['subsampling.aimodel','decoder.aimodel','decoder_batch.aimodel']:
        # Experiment bundles share unchanged assets. The distribution packager
        # materializes them; these links are never published as model files.
        (a.output/name).symlink_to((a.base/name).resolve(strict=True),target_is_directory=True)
    for name in ['vocabulary.json','mel-filter.f32','window.f32','LICENSE','NOTICE']:
        shutil.copyfile(a.base/name,a.output/name)
    policy = dict(profile='fast',chunk_policy='phonon' if a.publisher_cuts else 'fixed',
        chunk_seconds=35 if a.publisher_cuts else min(15,(capacity*8-1)/100),
        encoder_concurrency=4,decoder='ane',decoder_batch_size=128,
        decoder_reuse_outputs=True,decoder_cache_features=True)
    (a.output/'runtime.json').write_text(json.dumps(policy,indent=2)+'\n')
    write_decoder(a.checkpoint,a.output)
    model, state = load(a.checkpoint)
    pcm, rate = sf.read(a.audio,dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:min((capacity*8-1)*160,560000)]
    mel, valid = features(pcm,state)
    expected = encode(model,mel,valid)
    ids, times = decode(model,expected)
    x = torch.zeros(1,1,128,capacity*8)
    x[..., :mel.shape[1]] = mel.transpose(1,2).unsqueeze(1)
    masks = [((torch.arange(capacity*8//d) < (int(valid.sum())+d-1)//d)
        .float()[None,None,:,None]) for d in [2,4,8]]
    hidden = Subsampling(model).eval()(x,*masks)
    mask = (torch.arange(capacity) < expected.shape[1]).float()[None,None,None,:]
    for index,(first,last) in enumerate(zip(boundaries,boundaries[1:])):
        module = Encoder(model,capacity,start=first,stop=last,relative_attention='fourier').eval()
        inputs = dict(hidden=hidden,valid=mask)
        hidden = module(**inputs)
        module = palettize(module,inputs,group_size=a.group_size) if a.group_size else module.half()
        inputs = {k:v.half() for k,v in inputs.items()}
        ep = torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(ep,entrypoint_name=f'frames_{capacity}',input_names=list(inputs),output_names=['hidden'])
        program = converter.to_coreai(); program.optimize(); program.save_asset(a.output/f'encoder_{index}.aimodel')
        print(f'Saved encoder {index}: layers {first}..{last}',flush=True)
        del module,ep,converter,program
        gc.collect()
    actual = hidden[...,:expected.shape[1]].squeeze(2).transpose(1,2)
    error = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
    assert error < 1e-4, error
    expected.numpy().tofile(a.output/'reference-encoder.f32')
    (a.output/'reference.json').write_text(json.dumps(dict(fixture_samples=len(pcm),
        encoder_frames=expected.shape[1],authoring_relative_rms=error,token_ids=ids,token_frames=times,
        text=vocabulary(a.checkpoint).decode(ids)),indent=2)+'\n')
    print(f'Full staged FP32 relative RMS: {error}',flush=True)


if __name__ == '__main__': main()
