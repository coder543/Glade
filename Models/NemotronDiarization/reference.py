"""Pinned official Transformers oracle, isolated from existing ASR dependencies."""
import json
from pathlib import Path
import torch

REPOSITORY = 'nvidia/Nemotron-3-Diarization'
REVISION = 'f667ed73aee57d40cc39428eb768b4fd87a0a29e'
TRANSFORMERS_COMMIT = '07338b6c74a578868368e6e549dea83414e4b8cb'
PROFILES = {'fast32': 32, 'fast128': 128}


def load(directory, profile):
    from transformers import Nemotron3DiarizationForAudioFrameClassification, Nemotron3DiarizationProcessor
    assert profile in PROFILES
    directory = Path(directory)
    configuration = json.loads((directory/'config.json').read_text())
    assert configuration['architectures'] == ['Nemotron3DiarizationForAudioFrameClassification']
    model, loading = Nemotron3DiarizationForAudioFrameClassification.from_pretrained(
        directory, local_files_only=True, dtype=torch.float32,
        attn_implementation='sdpa', output_loading_info=True)
    for key in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']:
        assert not loading.get(key), (key, loading[key])
    config = model.config
    audio = config.audio_config
    assert (audio.hidden_size, audio.num_hidden_layers, audio.num_attention_heads,
            audio.num_key_value_heads, audio.intermediate_size, audio.subsampling_factor) == (512, 31, 8, 8, 2048, 8)
    assert audio.hidden_act == 'gelu'
    assert (config.head_config.hidden_size, config.head_config.num_speakers) == (192, 8)
    config.chunk_length = PROFILES[profile]
    config.chunk_right_context = 4
    config.fifo_length = config.streaming_config.fifo_length = 40
    config.speaker_cache_update_period = config.streaming_config.speaker_cache_update_period = 40
    assert config.streaming_config.speaker_cache_length == 264
    processor = Nemotron3DiarizationProcessor.from_pretrained(directory, local_files_only=True)
    processor.streaming_modes[profile] = (PROFILES[profile], 4)
    processor.set_streaming_mode(profile)
    return model.eval(), processor


def audio_chunks(processor, pcm):
    """Official centered-first / uncentered-following streaming window contract."""
    first_end = processor.num_samples_first_audio_chunk
    if len(pcm) < first_end:
        yield processor(pcm, sampling_rate=16000, is_streaming=True,
                        is_first_audio_chunk=True, is_last_audio_chunk=True, return_tensors='pt')
        return
    yield processor(pcm[:first_end], sampling_rate=16000, is_streaming=True,
                    is_first_audio_chunk=True, return_tensors='pt')
    frame = processor.num_mel_frames_per_step
    start = processor.audio_chunk_start(frame)
    while start + processor.num_samples_per_audio_chunk <= len(pcm):
        yield processor(pcm[start:start+processor.num_samples_per_audio_chunk], sampling_rate=16000,
                        is_streaming=True, is_first_audio_chunk=False, return_tensors='pt')
        frame += processor.num_mel_frames_per_step
        start = processor.audio_chunk_start(frame)
    yield processor(pcm[start:], sampling_rate=16000, is_streaming=True,
                    is_first_audio_chunk=False, is_last_audio_chunk=True, return_tensors='pt')
