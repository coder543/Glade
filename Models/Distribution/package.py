"""Package source Core AI assets without source-location metadata or fixtures."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
from coreai.authoring import AIModelAsset
from coreai_torch.debugging.debug_info import strip_debug_info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profile', choices=['fast', 'quality'])
    p.add_argument('--preserve-runtime', action='store_true',
        help='Preserve a Parakeet bundle\'s validated scheduling instead of assigning a profile')
    p.add_argument('--chunk-seconds', type=float,
        help='Parakeet recording chunk limit, saved in runtime.json')
    p.add_argument('--chunk-policy', choices=['fixed', 'quiet', 'learned', 'phonon'])
    a = p.parse_args()
    m = json.loads((a.source/'metadata.json').read_text())
    kind = m['format']
    if a.preserve_runtime and (a.profile or a.chunk_seconds is not None or a.chunk_policy is not None
            or kind != 'parakeet-tdt-coreai-v1'):
        p.error('--preserve-runtime requires Parakeet metadata and no profile/chunk override')
    a.chunk_policy = a.chunk_policy or 'fixed'
    if kind == 'parakeet-tdt-coreai-v1':
        if a.preserve_runtime:
            original_policy = json.loads((a.source/'runtime.json').read_text())
            if original_policy['profile'] not in ('fast', 'quality') or original_policy['decoder'] not in ('cpu', 'ane'):
                p.error('unsupported source runtime profile or decoder')
            concurrency = original_policy.get('encoder_concurrency')
            batch = original_policy.get('decoder_batch_size')
            reuse = original_policy.get('decoder_reuse_outputs')
            cache = original_policy.get('decoder_cache_features')
            maximum_batch = 32 if original_policy['decoder'] == 'cpu' else 128
            if (type(concurrency) is not int or not 1 <= concurrency <= 4
                    or type(batch) is not int or not 1 <= batch <= maximum_batch
                    or type(reuse) is not bool or type(cache) is not bool
                    or (original_policy['decoder'] == 'cpu' and (reuse or cache))):
                p.error('unsupported source runtime concurrency, batch or decoder options')
            chunk_seconds = original_policy['chunk_seconds']
            if type(chunk_seconds) not in (int, float) or not math.isfinite(chunk_seconds):
                p.error('source chunk duration must be finite')
            a.chunk_policy = original_policy['chunk_policy']
            if a.chunk_policy not in ('fixed', 'quiet', 'learned', 'phonon'):
                p.error('unsupported source chunk policy')
        else:
            assert a.profile
            chunk_seconds = a.chunk_seconds if a.chunk_seconds is not None else (15 if a.profile == 'fast' else 300)
        if not 1 <= chunk_seconds <= (max(m['frame_buckets'])*8-1)/100 - m.get('leading_silence_samples', 0)/16000:
            p.error('chunk length must fit the exported encoder capacity')
        if a.chunk_policy == 'learned' and (not m.get('vad') or chunk_seconds > 30):
            p.error('learned cuts require Ultra VAD and at most 30-second chunks')
        if a.chunk_policy == 'phonon' and (m.get('repository') != 'FermionResearch/Phonon-2'
                or m.get('phonon_chunking',{}).get('maximum_seconds') != chunk_seconds):
            p.error('Phonon cuts require the matching checkpoint pause policy')
        names = ['metadata.json', 'decoder.json', 'decoder.f32', 'vocabulary.json', 'mel-filter.f32', 'window.f32']
        if m.get('decoder_storage') == 'phonon-int6-v1':
            names = [n for n in names if n not in ('decoder.json','decoder.f32')] + ['decoder.i6','decoder-packed.json']
        if m.get('decoder_storage') == 'packed-v1':
            names = [n for n in names if n not in ('decoder.json','decoder.f32')] + ['decoder.bin','decoder-packed.json']
        if m.get('encoder_weight_storage') == 'phonon-five-value-v1':
            names += ['encoder.fv','encoder-packed.json']
        if m.get('vad'): names += ['vad.f32','vad.json']
        if m.get('repository') == 'moondream/parakeet-ultra': names += ['LICENSE','NOTICE']
        if m.get('repository') == 'FermionResearch/Phonon-2': names += ['LICENSE','NOTICE']
        if m.get('repository') == 'FluidVoice-Labs/fluid-speech-pro': names += ['LICENSE','NOTICE']
        if m.get('repository') in ('ConwayResearch/Underdog-Bark-3.0-Plus', 'ConwayResearch/Underdog-Bark-3.0-Pro'):
            names += ['LICENSE', 'NOTICE']
        if a.preserve_runtime:
            names.append('runtime.json')
        encoders = [f'encoder_{i}' for i in range(len(m['encoder_stage_boundaries'])-1)] if 'encoder_stage_boundaries' in m else ['encoder']
        decoders = ['decoder_batch'] if m.get('decoder_graph_layout') == 'batched-only' else ['decoder', 'decoder_batch']
        uses_decoder = original_policy['decoder'] == 'ane' if a.preserve_runtime else a.profile == 'fast'
        assets = encoders + ([] if m.get('fused_subsampling',False) else ['subsampling']) + (decoders if uses_decoder else [])
    elif kind == 'parakeet-hybrid-coreai-v1':
        assert a.profile
        names = ['metadata.json', 'decoder.json', 'decoder.f32', 'vocabulary.json', 'mel-filter.f32', 'window.f32']
        assets = ['subsampling', 'encoder', 'decoder_batch']
    elif kind in ('cohere-transcribe-coreai-v1', 'cohere-transcribe-coreai-v2'):
        names = ['metadata.json', 'decoder-graph.json', 'embeddings.json', 'embeddings.f32', 'vocabulary.json', 'prompts.json', 'mel-filter.f32', 'window.f32', 'LICENSE', 'NOTICE']
        assets = ['subsampling', 'decoder_cross', 'decoder_step']+[f'encoder_{i}' for i in range(len(m['stage_boundaries'])-1)]
        if kind == 'cohere-transcribe-coreai-v2':
            names += ['tokenizer.json', 'alignment-tokenizer.json']
            if m.get('alignment', {}).get('timestamp_projection') == 'host_f16':
                names += ['word-timestamp.f16', 'word-timestamp-bias.f32']
                assets += ['word_boundary']
            else:
                assets += ['word_timestamp', 'word_boundary']

    elif kind == 'granite-turboctc-coreai-v1':
        names = ['metadata.json', 'tokenizer.json', 'LICENSE', 'README.md']
        assets = [f'stage_{i}' for i in range(len(m['stage_boundaries'])-1)]
    elif kind == 'nemotron-rnnt-streaming-coreai-v1':
        names = ['metadata.json', 'vocabulary.json', 'mel-filter.f32', 'window.f32', 'LICENSE', 'NOTICE']
        names += ['embeddings.f16'] if m.get('decoder_backend') == 'ane' else ['decoder.json','decoder.f32']
        assets = ['encoder'] if m.get('fused_subsampling',False) else ['encoder','subsampling']
        if m.get('decoder_backend') == 'ane':
            assets.append('decoder')
    elif kind == 'nemotron3-diarization-coreai-v1':
        names = ['metadata.json', 'silence.f32', 'mel-filter.f32', 'window.f32']
        assets = ['embedding', 'encoder']
    elif kind == 'qwen3-asr-coreai-v1':
        names = ['metadata.json', 'embeddings.f16', 'tokenizer.json', 'prompts.json', 'mel-filter.f32', 'window.f32', 'LICENSE', 'NOTICE']
        text_assets = [f'text_{i}' for i in range(len(m['text_stage_boundaries'])-1)]
        decoders = m.get('text_decoder_assets', text_assets)
        assert len(decoders) == len(text_assets) and len(set(decoders)) == len(decoders)
        for name, text in zip(decoders, text_assets):
            assert name and name.isascii() and all(c.isalnum() or c == '_' for c in name)
            assert name not in ['subsampling','audio','head'] and (name not in text_assets or name == text)
        assets = list(dict.fromkeys(['subsampling', 'audio'] + text_assets + decoders + ['head']))
    else:
        raise ValueError(kind)
    a.output.mkdir(parents=True, exist_ok=False)
    for name in names:
        shutil.copyfile(a.source/name, a.output/name)
    for name in assets:
        asset = AIModelAsset.load((a.source/(name+'.aimodel')).resolve(strict=True))
        before = str(asset.summary())
        program = asset.program
        strip_debug_info(program)
        result = program.save_asset(a.output/(name+'.aimodel'), metadata=asset.metadata)
        assert before == str(result.summary()), name
        raw = (a.output/(name+'.aimodel')/'main.mlirb').read_bytes()
        for forbidden in [b'/users/', b'lexeme', b'glade']:
            assert forbidden not in raw.lower(), (name, forbidden)
        assert hashlib.sha256(raw).digest() == (a.output/(name+'.aimodel')/'main.hash').read_bytes()
        print(name, len(raw), 'bytes; signatures and operation statistics unchanged', flush=True)
        del asset, program, result, raw
        gc.collect()
    if a.profile and kind == 'parakeet-hybrid-coreai-v1':
        policy = json.loads((a.source/'runtime.json').read_text())
        policy['profile'] = a.profile
        (a.output/'runtime.json').write_text(json.dumps(policy, indent=2)+'\n')
    elif a.profile:
        policy = dict(profile=a.profile, chunk_policy=a.chunk_policy, chunk_seconds=chunk_seconds,
            encoder_concurrency=4, decoder='ane' if a.profile=='fast' else 'cpu',
            decoder_batch_size=128 if a.profile=='fast' else 4,
            decoder_reuse_outputs=a.profile=='fast', decoder_cache_features=a.profile=='fast')
        (a.output/'runtime.json').write_text(json.dumps(policy, indent=2)+'\n')
    print('Packaged', a.output, flush=True)

if __name__ == '__main__': main()
