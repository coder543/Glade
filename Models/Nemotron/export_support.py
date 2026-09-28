"""Export and qualify streaming frontend, prompt metadata and CPU RNNT weights."""
import argparse
import json
from pathlib import Path
import soundfile as sf
import torch
from torch.nn import functional as F
from checkpoint import load, prompt_inputs, MULTILINGUAL_LOCALES
from coreai_torch import TorchConverter, get_decomp_table
from subsampling import Subsampling


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compact-caches', action='store_true')
    p.add_argument('--language', default='auto')
    p.add_argument('--cache-history', type=int)
    a = p.parse_args()
    assert (a.output/'encoder.aimodel').exists()
    torch.set_num_threads(2)
    model, processor, repository, revision = load(a.checkpoint)
    source_prompt, _ = prompt_inputs(model, processor, a.language)
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    mel = processor(pcm, sampling_rate=sr, return_tensors='pt').input_features
    mel.numpy().tofile(a.output/'reference-mel.f32')
    processor.feature_extractor.mel_filters.numpy().tofile(a.output/'mel-filter.f32')
    torch.hann_window(400, periodic=False).numpy().tofile(a.output/'window.f32')
    token = processor.tokenizer
    vocabulary = ['' if i in token.all_special_ids else token.convert_ids_to_tokens(i)
                  for i in range(model.config.vocab_size)]
    (a.output/'vocabulary.json').write_text(json.dumps(vocabulary, ensure_ascii=False)+'\n')
    decoder = model.decoder; lstm = decoder.lstm
    cpu = dict(embedding_gates=F.linear(decoder.embedding.weight,
        lstm.weight_ih_l0, lstm.bias_ih_l0+lstm.bias_hh_l0),
        hh0=lstm.weight_hh_l0, ih1=lstm.weight_ih_l1, hh1=lstm.weight_hh_l1,
        bias1=lstm.bias_ih_l1+lstm.bias_hh_l1,
        project=decoder.decoder_projector.weight, project_bias=decoder.decoder_projector.bias,
        head=model.joint.head.weight, head_bias=model.joint.head.bias)
    layout = {}; offset = 0
    with (a.output/'decoder.f32').open('wb') as file:
        for name, value in cpu.items():
            array = value.detach().contiguous().numpy()
            layout[name] = dict(offset=offset, count=array.size, shape=list(array.shape))
            file.write(array.tobytes()); offset += array.size
    (a.output/'decoder.json').write_text(json.dumps(layout, indent=2)+'\n')
    metadata = dict(format='nemotron-rnnt-streaming-coreai-v1',
        repository=repository, revision=revision,
        precision='w8a16', chunk_milliseconds=1120, query_positions=14,
        history_positions=model.encoder.config.sliding_window-1, first_mel_frames=105, subsequent_mel_frames=112,
        cache_history_positions=a.cache_history or model.encoder.config.sliding_window-1,
        blank_id=model.config.blank_token_id, vocabulary_size=model.config.vocab_size,
        decoder_hidden_size=model.config.decoder_hidden_size,
        maximum_symbols_per_frame=model.config.max_symbols_per_step,
        subsampling_cache_layout='frequency-last' if a.compact_caches else 'time-last',
        experimental=True)
    if source_prompt:
        metadata.update(prompt_dictionary=processor.prompt_dictionary,
                        num_prompts=model.config.num_prompts,
                        default_prompt_id=model.config.default_prompt_id,
                        supported_locales=MULTILINGUAL_LOCALES)
    else:
        metadata['supported_locales'] = ['en']
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')

    # Compare first and steady-state causal subsampling with the source model.
    from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import NemotronAsrStreamingEncoderCausalConvPaddingCache
    oracle_cache = NemotronAsrStreamingEncoderCausalConvPaddingCache()
    caches = [torch.zeros(1, 1, 131, 1), torch.zeros(1, 256, 68, 1), torch.zeros(1, 256, 36, 1)]
    if a.compact_caches:
        caches = [c.transpose(-1, -2).contiguous() for c in caches]
    converter = TorchConverter(); cursor = 0
    for first in [True, False]:
        count = 105 if first else 112
        source_mel = mel[:, cursor:cursor+count]
        expected = model.encoder.subsampling(source_mel, padding_cache=oracle_cache)*model.encoder.input_scale
        x = source_mel.transpose(1, 2).unsqueeze(1).contiguous()
        module = Subsampling(model, first, compact_caches=a.compact_caches).eval()
        inputs = (x, *caches)
        actual, *caches = module(*inputs)
        relative = float(torch.linalg.vector_norm(actual.squeeze(2).transpose(1, 2)-expected)/torch.linalg.vector_norm(expected))
        print('Subsampling', first, 'relative RMS', relative, flush=True)
        assert relative < 1e-5
        name = 'first' if first else 'subsequent'
        x.numpy().tofile(a.output/f'reference-subsampling-{name}-mel.f32')
        expected.numpy().tofile(a.output/f'reference-subsampling-{name}.f32')
        module.half(); inputs = tuple(v.half() for v in inputs)
        ep = torch.export.export(module, inputs).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name=name,
            input_names=['mel', 'cache0', 'cache1', 'cache2'],
            output_names=['hidden', 'next0', 'next1', 'next2'])
        cursor += count
    program = converter.to_coreai(); program.optimize()
    program.save_asset(a.output/'subsampling.aimodel')
    print('Saved streaming subsampling', flush=True)

    # Independent streaming generator API, including padded last update. No
    # cache reset at chunk boundaries. This is a correctness oracle, not speed.
    def chunks():
        cursor = 0
        while cursor < mel.shape[1]:
            count = 105 if cursor == 0 else 112
            value = mel[:, cursor:cursor+count]
            yield F.pad(value, (0, 0, 0, count-value.shape[1]))
            cursor += count
    output = model.generate(input_features=chunks(), num_lookahead_tokens=13,
        max_new_tokens=10000, **source_prompt)
    text = processor.batch_decode(output.sequences, skip_special_tokens=True)[0]
    ids = output.sequences[0].tolist()
    (a.output/'reference.json').write_text(json.dumps(dict(samples=len(pcm), mel_frames=mel.shape[1],
        text=text, token_ids=ids), indent=2)+'\n')
    print('Streaming source transcript:', text, flush=True)


if __name__ == '__main__':
    main()
