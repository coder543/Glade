"""Explicit V2 conversion/validation; generated weights stay outside Git."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, features, encode, decode, vocabulary, identity
from ane import Subsampling, Encoder, SpeechEncoder, compress


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--in-memory-checkpoint', action='store_true',
        help='Read weights into RAM instead of memory-mapping a network checkpoint')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[192])
    p.add_argument('--precision', choices=['fp16', 'w8a16', 'lut4a16'], default='w8a16')
    p.add_argument('--only-stage', choices=['subsampling', 'encoder'])
    p.add_argument('--query-tile', type=int, default=0)
    p.add_argument('--relative-attention', choices=['sinusoidal', 'gather', 'fourier'], default='fourier',
        help='Equivalent relative-position implementation; full finite Fourier basis is the validated default')
    p.add_argument('--fuse-subsampling', action='store_true')
    p.add_argument('--encoder-batch', type=int, choices=[1, 2, 4, 8, 16], default=1,
        help='Number of independent encoder lanes; subsampling stays scalar')
    p.add_argument('--encoder-batch-layout', choices=['height', 'batch'], default='height',
        help='Pack independent lanes in spatial H or leading N; each lane retains its own mask')
    p.add_argument('--wide-spatial-projections', action='store_true',
        help='Flatten independent spatial lanes into width for pointwise projections only')
    p.add_argument('--fused-qkv', action='store_true',
        help='Combine independent Q/K/V output rows into one projection')
    p.add_argument('--split-glu', action='store_true',
        help='Separate gate projections; diagnostic workaround for offline compiler slice failures')
    p.add_argument('--native-layer-norm', action='store_true',
        help='Retain high-level LayerNorm for a numerical/compiler comparison')
    p.add_argument('--bounded-norm-variance', action='store_true',
        help='Scale centered values before squaring to avoid FP16 overflow')
    p.add_argument('--accurate-silu', action='store_true',
        help='Use an equivalent exp/division expression to test native SiLU accuracy')
    a = p.parse_args()
    if a.native_layer_norm and a.bounded_norm_variance:
        p.error('choose one normalization formulation')
    if a.split_glu and a.wide_spatial_projections:
        p.error('split GLU currently requires scalar projection layout')
    if a.query_tile and a.relative_attention != 'gather':
        p.error('query tiling requires --relative-attention gather')
    if a.fuse_subsampling and a.only_stage == 'subsampling':
        p.error('fused subsampling is part of the encoder asset')
    if a.fuse_subsampling and a.encoder_batch > 1:
        p.error('batched encoders currently require scalar, separate subsampling')
    if a.wide_spatial_projections and a.relative_attention == 'gather':
        p.error('wide spatial projections require sinusoidal or fourier attention')
    if a.fused_qkv and (a.query_tile or a.wide_spatial_projections):
        p.error('fused Q/K/V currently requires untiled attention without wide spatial projections')
    encoder_batch_axis = 2 if a.encoder_batch_layout == 'height' else 0
    assert a.frames == sorted(set(a.frames)) and all(n > 0 and n % 32 == 0 for n in a.frames)
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    model, state = load(a.checkpoint, memory_map=not a.in_memory_checkpoint)
    cleaner = hasattr(model.encoder, 'frame_cleaner')
    if cleaner and (a.fuse_subsampling or a.encoder_batch > 1):
        p.error('FrameCleaner requires separate scalar subsampling')
    if a.precision == 'lut4a16' and identity(model)[0] != 'FermionResearch/Phonon-2':
        p.error('lossless five-value palettization requires the Phonon-2 checkpoint')
    if identity(model)[0] == 'moondream/parakeet-ultra' and (a.fuse_subsampling or a.encoder_batch > 1):
        p.error('Ultra speech-head qualification currently requires separate scalar subsampling')
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    pcm = pcm[:min(len(pcm), (a.frames[0]*8-1)*160)]
    leading = getattr(model, 'leading_silence_samples', 0)
    if leading:
        pcm = np.concatenate([np.zeros(leading, np.float32), pcm[:(a.frames[0]*8-1)*160-leading]])
    mel, mask = features(pcm, state)
    expected = encode(model, mel, mask)
    fixtures = [dict(samples=len(pcm), mel=mel, expected=expected)]
    if a.only_stage != 'subsampling':
        for lane in range(1, a.encoder_batch):
            sample_count = max(320, len(pcm)*(a.encoder_batch-lane)//a.encoder_batch)
            lane_mel, lane_mask = features(pcm[:sample_count], state)
            fixtures.append(dict(samples=sample_count, mel=lane_mel,
                expected=encode(model, lane_mel, lane_mask)))
    ids, times = decode(model, expected)
    sp = vocabulary(a.checkpoint)
    print('Reference', sp.decode(ids), flush=True)
    metadata = dict(format='parakeet-tdt-coreai-v1', repository=identity(model)[0], revision=identity(model)[1],
        frame_buckets=a.frames, precision=a.precision, blank_id=model.config.blank_token_id, vocabulary_size=model.config.vocab_size,
        durations=[0, 1, 2, 3, 4], maximum_symbols_per_frame=10, query_tile=a.query_tile,
        relative_attention=a.relative_attention, fused_subsampling=a.fuse_subsampling,
        encoder_batch_size=a.encoder_batch, encoder_batch_layout=a.encoder_batch_layout,
        wide_spatial_projections=a.wide_spatial_projections,
        fused_qkv=a.fused_qkv, split_glu=a.split_glu, native_layer_norm=a.native_layer_norm,
        bounded_norm_variance=a.bounded_norm_variance, accurate_silu=a.accurate_silu)
    if getattr(model, 'mask_subsampling_strides_only', False) or getattr(model, 'mask_subsampling_all', False):
        metadata['subsampling_valid_mask'] = True
    if leading:
        metadata['leading_silence_samples'] = leading
    if cleaner:
        metadata['frame_cleaner'] = dict(width=1024, hidden_size=1024,
            kernel_size=15, padded_mel_frames=1)
        metadata['transcription_style'] = model.transcription_style
    if hasattr(model, 'vad_weights'):
        metadata['vad'] = dict(block_seconds=120,hidden_size=128,context_kernel=5,
            threshold=.5,minimum_speech_seconds=.1,minimum_gap_seconds=.1,
            minimum_pause_seconds=.2,minimum_segment_seconds=1,maximum_segment_seconds=30)
        offset, layout = 0, {}
        with (a.output/'vad.f32').open('wb') as f:
            for name, tensor in model.vad_weights.items():
                value=tensor.float().contiguous().numpy()
                layout[name]=dict(offset=offset,count=value.size,shape=list(value.shape))
                f.write(value.tobytes()); offset+=value.size
        (a.output/'vad.json').write_text(json.dumps(layout,indent=2)+'\n')
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (a.output/'vocabulary.json').write_text(json.dumps([
        ' ⁇ ' if sp.is_unknown(i) else '' if sp.is_control(i) else sp.id_to_piece(i)
        for i in range(sp.get_piece_size())], ensure_ascii=False)+'\n')
    state['preprocessor.featurizer.fb'].numpy().tofile(a.output/'mel-filter.f32')
    state['preprocessor.featurizer.window'].numpy().tofile(a.output/'window.f32')
    mel.numpy().tofile(a.output/'reference-features.f32')
    expected.numpy().tofile(a.output/'reference-encoder.f32')
    if identity(model)[0] == 'FermionResearch/Phonon-2':
        from Phonon.compact_decoder import write_decoder
        write_decoder(a.checkpoint, a.output)
    else:
        decoder = model.decoder
        lstm = decoder.lstm
        cpu = {'embedding_gates': torch.nn.functional.linear(decoder.embedding.weight,
            lstm.weight_ih_l0, lstm.bias_ih_l0+lstm.bias_hh_l0),
            'hh0': lstm.weight_hh_l0, 'ih1': lstm.weight_ih_l1, 'hh1': lstm.weight_hh_l1,
            'bias1': lstm.bias_ih_l1+lstm.bias_hh_l1,
            'project': decoder.decoder_projector.weight, 'project_bias': decoder.decoder_projector.bias,
            'head': model.joint.head.weight, 'head_bias': model.joint.head.bias}
        layout, offset = {}, 0
        with (a.output/'decoder.f32').open('wb') as f:
            for name, tensor in cpu.items():
                value = tensor.detach().float().contiguous().numpy()
                layout[name] = dict(offset=offset, count=value.size, shape=list(value.shape))
                f.write(value.tobytes())
                offset += value.size
        (a.output/'decoder.json').write_text(json.dumps(layout, indent=2)+'\n')
    report = dict(fixture_samples=len(pcm), input_frames=mel.shape[1], encoder_frames=expected.shape[1],
        text=sp.decode(ids), token_ids=ids, token_frames=times, stages=[])
    for name in (['encoder'] if a.fuse_subsampling else ['subsampling', 'encoder']):
        if a.only_stage is not None and name != a.only_stage:
            continue
        converter = TorchConverter()
        for capacity in a.frames:
            x = torch.zeros(1, 1, 128, capacity*8)
            x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
            mask_frames = int(mask.sum()) if metadata.get('subsampling_valid_mask') else mel.shape[1]
            masks = [((torch.arange(capacity*8//divisor) < (mask_frames+divisor-1)//divisor)
                .float()[None,None,:,None]) for divisor in [2,4,8]]
            subs = Subsampling(model).eval()
            extra = []
            if cleaner:
                physical = (mel.shape[1] + 7) // 8
                extra = [(torch.arange(capacity) < physical).float()[None, None, None, :]]
            h = subs(x, *masks, *extra)
            valid = torch.zeros(1, 1, 1, capacity)
            valid[..., :expected.shape[1]] = 1
            lane_inputs = [(h, valid)]
            if name == 'encoder':
                for fixture in fixtures[1:]:
                    lane_mel, lane_expected = fixture['mel'], fixture['expected']
                    lane_x = torch.zeros(1, 1, 128, capacity*8)
                    lane_x[..., :lane_mel.shape[1]] = lane_mel.transpose(1, 2).unsqueeze(1)
                    lane_mask_frames = fixture['samples']//160 if metadata.get('subsampling_valid_mask') else lane_mel.shape[1]
                    lane_masks = [((torch.arange(capacity*8//divisor) < (lane_mask_frames+divisor-1)//divisor)
                        .float()[None,None,:,None]) for divisor in [2,4,8]]
                    lane_valid = torch.zeros(1, 1, 1, capacity)
                    lane_valid[..., :lane_expected.shape[1]] = 1
                    lane_inputs.append((subs(lane_x, *lane_masks), lane_valid))
                h = torch.cat([value[0] for value in lane_inputs], encoder_batch_axis)
                valid = torch.cat([value[1] for value in lane_inputs], encoder_batch_axis)
            inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2]) if name == 'subsampling' else dict(hidden=h, valid=valid)
            if name == 'subsampling' and cleaner:
                inputs['cleaner_mask'] = extra[0]
            module = subs if name == 'subsampling' else Encoder(model, capacity,
                query_tile=a.query_tile, relative_attention=a.relative_attention,
                wide_spatial_projections=a.wide_spatial_projections, fused_qkv=a.fused_qkv, split_glu=a.split_glu).eval()
            if a.fuse_subsampling:
                inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2], valid=valid)
                module = SpeechEncoder(model, capacity, query_tile=a.query_tile,
                    relative_attention=a.relative_attention,
                    wide_spatial_projections=a.wide_spatial_projections, fused_qkv=a.fused_qkv, split_glu=a.split_glu).eval()
            if a.native_layer_norm:
                from layout_attention import replace_norms
                replace_norms(module)
            if a.bounded_norm_variance:
                from layout_attention import bound_norm_variance
                bound_norm_variance(module)
            if a.accurate_silu and name == 'encoder':
                from activation import replace_silu
                assert replace_silu(module) == 72
            actual = module(**inputs)
            relative = 0.
            lane_checks = []
            if name == 'encoder':
                output_shape = [1, 640, 1, capacity]
                output_shape[encoder_batch_axis] = a.encoder_batch
                assert list(actual.shape) == output_shape, actual.shape
                for lane, fixture in enumerate(fixtures):
                    lane_expected = fixture['expected']
                    batched_lane = actual.narrow(encoder_batch_axis, lane, 1)
                    actual_valid = batched_lane[..., :lane_expected.shape[1]].squeeze(2).transpose(1, 2)
                    error = float(torch.linalg.vector_norm(actual_valid-lane_expected)/torch.linalg.vector_norm(lane_expected))
                    assert torch.isfinite(actual_valid).all() and error < 1e-4, (lane, error)
                    relative = max(relative, error)
                    check = dict(lane=lane, samples=fixture['samples'], valid_frames=lane_expected.shape[1],
                        source_relative_rms=error)
                    if a.encoder_batch > 1:
                        independent = module(*lane_inputs[lane])
                        difference = float(torch.linalg.vector_norm(batched_lane-independent)/torch.linalg.vector_norm(independent))
                        assert torch.isfinite(batched_lane).all() and difference < 1e-5, (lane, difference)
                        check['independent_lane_relative_rms'] = difference
                        check['independent_lane_max_absolute'] = float((batched_lane-independent).abs().max())
                    lane_checks.append(check)
            module = compress(module, inputs, a.precision)
            inputs = {k:v.half() for k,v in inputs.items()}
            begin = time.perf_counter()
            ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep, entrypoint_name=f'frames_{capacity}',
                input_names=list(inputs), output_names=['hidden'])
            report['stages'].append(dict(name=name, capacity=capacity, authoring_relative_rms=relative,
                encoder_batch_size=a.encoder_batch if name == 'encoder' else 1,
                encoder_batch_layout=a.encoder_batch_layout if name == 'encoder' else 'height',
                lane_validation=lane_checks))
            print('Authored', name, capacity, time.perf_counter()-begin, flush=True)
            del module, ep, inputs, actual, h, subs
            gc.collect()
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(a.output/(name+'.aimodel'))
        print('Saved', name, flush=True)
        del converter, program
        gc.collect()
    (a.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
