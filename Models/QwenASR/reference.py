"""Independent native Transformers oracle for the original Qwen3-ASR weights.

The official -hf configuration/processor supplies the native Transformers
schema. Original checkpoint tensors must cover every parameter exactly.
"""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

REPOSITORY = 'Qwen/Qwen3-ASR-1.7B'
REVISION = '7278e1e70fe206f11671096ffdd38061171dd6e5'


def load(checkpoint, processor_directory, dtype=torch.float32, device='cpu', *, text_only=False, text_layer_limit=None, text_layer_range=None):
    checkpoint, processor_directory = Path(checkpoint), Path(processor_directory)
    config = Qwen3ASRConfig.from_pretrained(processor_directory)
    original = json.loads((checkpoint/'config.json').read_text())['thinker_config']
    for key in ['hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
                'num_key_value_heads', 'head_dim', 'vocab_size']:
        assert getattr(config.text_config, key) == original['text_config'][key], key
    for key in ['d_model', 'encoder_layers', 'encoder_attention_heads', 'encoder_ffn_dim',
                'downsample_hidden_size', 'n_window', 'n_window_infer', 'output_dim']:
        assert getattr(config.audio_config, key) == original['audio_config'][key], key
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3ASRForConditionalGeneration(config)
    expected_names=set(model.state_dict())-{'lm_head.weight'}
    if text_only:
        model.model.audio_tower=None
        model.model.multi_modal_projector=None
    assert text_layer_limit is None or text_layer_range is None
    if text_layer_range is not None:
        first, last = text_layer_range
        assert text_only and 0 <= first < last <= config.text_config.num_hidden_layers
        for index in range(config.text_config.num_hidden_layers):
            if not first <= index < last:
                model.model.language_model.layers[index] = torch.nn.Identity()
    if text_layer_limit is not None or text_layer_range is not None:
        assert text_only
        if text_layer_limit is not None:
            assert 0 < text_layer_limit <= config.text_config.num_hidden_layers
            model.model.language_model.layers=model.model.language_model.layers[:text_layer_limit]
        model.model.language_model.embed_tokens=None
        model.model.language_model.norm=None
        model.lm_head=None
    required_names=set(model.state_dict())
    state = {}
    mapped_names=set()
    for file in sorted(checkpoint.glob('model-*.safetensors')):
        with safe_open(file, framework='pt') as source:
            for name in source.keys():
                if name == 'thinker.lm_head.weight':
                    # Tied embeddings are asserted against the stored head below.
                    continue
                for old, new in [('thinker.audio_tower.proj1.', 'model.multi_modal_projector.linear_1.'),
                                 ('thinker.audio_tower.proj2.', 'model.multi_modal_projector.linear_2.'),
                                 ('thinker.audio_tower.', 'model.audio_tower.'),
                                 ('thinker.model.', 'model.language_model.')]:
                    if name.startswith(old):
                        target = new + name[len(old):]
                        assert target not in mapped_names, target
                        mapped_names.add(target)
                        if target in required_names:
                            state[target] = source.get_tensor(name).to(dtype)
                        break
                else:
                    raise ValueError('unmapped source tensor: ' + name)
    assert mapped_names==expected_names, (mapped_names-expected_names,expected_names-mapped_names)
    index = json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    if text_layer_limit is None and text_layer_range is None:
        with safe_open(checkpoint/index['thinker.lm_head.weight'], framework='pt') as source:
            stored=source.get_tensor('thinker.lm_head.weight')
            embedding=state['model.language_model.embed_tokens.weight']
            assert stored.shape==embedding.shape
            # Check every value without allocating another 1.24 GB FP32 head.
            for first in range(0,len(stored),4096):
                assert torch.equal(stored[first:first+4096].to(dtype),embedding[first:first+4096])
            del stored,embedding
        state['lm_head.weight'] = state['model.language_model.embed_tokens.weight']
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if text_layer_limit is None and text_layer_range is None: model.lm_head.weight = model.model.language_model.embed_tokens.weight
    # Nonpersistent buffers initialized on meta must be materialized explicitly.
    from transformers.models.qwen3_asr.modeling_qwen3_asr import SinusoidsPositionEmbedding
    if not text_only: model.model.audio_tower.positional_embedding = SinusoidsPositionEmbedding(13, 1024)
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    with torch.device('cpu'):
        model.model.language_model.rotary_emb = Qwen3RotaryEmbedding(config.text_config)
    model = model.to(device=device).eval()
    processor = AutoProcessor.from_pretrained(processor_directory)
    return model, processor


def inputs(processor, pcm, language=None):
    return processor.apply_transcription_request(audio=pcm, language=language,
        processor_kwargs=dict(return_tensors='pt', audio_kwargs=dict(sampling_rate=16000, padding='longest', truncation=False)))


@torch.inference_mode()
def recognize(model, processor, pcm, language=None, max_tokens=1024):
    prepared = inputs(processor, pcm, language)
    prepared = prepared.to(model.device)
    prepared['input_features'] = prepared['input_features'].to(model.dtype)
    generated = model.generate(**prepared, max_new_tokens=max_tokens, do_sample=False)
    ids = generated[0, prepared['input_ids'].shape[-1]:].tolist()
    assert ids[-1] in model.config.eos_token_id, 'generation reached the token cap'
    return dict(token_ids=ids, text=processor.decode(ids, skip_special_tokens=True),
                transcription=processor.decode(ids, return_format='transcription_only'))


def relative_rms(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.linalg.vector_norm(actual.float()-expected.float()) /
        torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
