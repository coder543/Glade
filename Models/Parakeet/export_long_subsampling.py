"""Create a separate long-context bundle with exact tiled subsampling.

Reuses the already validated full-context encoder unchanged. All source assets
are linked into a new scratch bundle; no existing bundle is modified.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, features
from ane import Subsampling, compress
from long_context import TiledSubsampling


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--in-memory-checkpoint', action='store_true',
        help='Read weights into RAM instead of memory-mapping a network checkpoint')
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tile-frames', type=int, default=192)
    p.add_argument('--projection-scale', type=int, default=1,
        help='Power-of-two weight downscale and output upscale for bounded accumulation')
    p.add_argument('--output-scale', type=int, choices=[1, 2, 4, 8, 16, 32, 64, 128, 256], default=1,
        help='Return scaled embeddings; the host restores magnitude across the graph boundary')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((a.base/'metadata.json').read_text())
    assert not metadata['fused_subsampling']
    capacities = metadata['frame_buckets']
    for path in a.base.iterdir():
        if path.name not in ['metadata.json', 'subsampling.aimodel']:
            (a.output/path.name).symlink_to(path.resolve())
    metadata.update(subsampling_strategy='tiled-exact', subsampling_tile_frames=a.tile_frames,
                    subsampling_projection_scale=a.projection_scale,
                    subsampling_output_scale=a.output_scale)
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    torch.set_num_threads(2)
    model, state = load(a.checkpoint, memory_map=not a.in_memory_checkpoint)
    converter = TorchConverter()
    for capacity in capacities:
        pcm, rate = sf.read(a.audio, dtype='float32', frames=min(300*16000, (capacity*8-1)*160))
        assert rate == 16000
        mel, valid = features(pcm, state)
        x = torch.zeros(1, 1, 128, capacity*8)
        x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
        x = x.half().float()
        masks = [((torch.arange(capacity*8//divisor) < (mel.shape[1]+divisor-1)//divisor)
            .float()[None, None, :, None]) for divisor in [2, 4, 8]]
        inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2])
        expected = Subsampling(model).eval()(**inputs)/a.output_scale
        module = TiledSubsampling(model, a.tile_frames, a.projection_scale, a.output_scale).eval()
        actual = module(**inputs)
        error = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        maximum = float((actual-expected).abs().max())
        assert torch.isfinite(actual).all() and error < 1e-5, (error, maximum)
        rounding_check = None
        if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-4):
            # Different convolution/GEMM widths change FP32 accumulation order.
            # V3 exposes cancellation near zero that defeats a pointwise check.
            # Prove the tiling in FP64 before accepting that difference; retain
            # the FP32 relative-error limit above and later native qualification.
            inputs64 = {name: value.double() for name, value in inputs.items()}
            dense64 = Subsampling(model).eval().double()(**inputs64)/a.output_scale
            tiled64 = copy.deepcopy(module).double()(**inputs64)
            torch.testing.assert_close(tiled64, dense64, rtol=1e-10, atol=1e-10)
            rounding_check = dict(
                fp64_relative_rms=float(torch.linalg.vector_norm(tiled64-dense64)/torch.linalg.vector_norm(dense64)),
                fp64_max_absolute=float((tiled64-dense64).abs().max()),
                fp32_dense_relative_to_fp64=float(torch.linalg.vector_norm(expected.double()-dense64)/torch.linalg.vector_norm(dense64)),
                fp32_tiled_relative_to_fp64=float(torch.linalg.vector_norm(actual.double()-dense64)/torch.linalg.vector_norm(dense64)))
            print('FP64 tiled/dense equivalence confirms FP32 rounding', rounding_check, flush=True)
            del inputs64, dense64, tiled64
        print('FP32 full-context subsampling parity', error, 'maximum', maximum, flush=True)
        stem = 'subsampling' if len(capacities) == 1 else f'subsampling-{capacity}'
        expected.numpy().tofile(a.output/(stem+'-expected.f32'))
        specs = {}
        for name, value in inputs.items():
            path = stem+'-'+name+'.f16'
            value.numpy().astype(np.float16).tofile(a.output/path)
            specs[name] = dict(path=path, shape=list(value.shape))
        module = compress(module, inputs, metadata['precision'])
        ep = torch.export.export(module, tuple(v.half() for v in inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name=f'frames_{capacity}',
            input_names=list(inputs), output_names=['hidden'])
        manifest = dict(asset=str((a.output/'subsampling.aimodel').resolve()), inputs=specs,
            expected=stem+'-expected.f32', output_shape=list(expected.shape),
            active_positions=(int(valid.sum())+7)//8, flops=0, function=f'frames_{capacity}',
            output_name='hidden', source_relative_rms=error, source_max_absolute=maximum,
            rounding_check=rounding_check,
            tile_frames=a.tile_frames, halo_encoder_frames=1, encoder_context_changed=False)
        (a.output/(stem+'-manifest.json')).write_text(json.dumps(manifest, indent=2)+'\n')
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(a.output/'subsampling.aimodel')
    print('Saved', a.output, flush=True)


if __name__ == '__main__':
    main()
