"""Pinned, independently qualified source identities for the Nemotron family."""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor, NemotronAsrStreamingForRNNT, Nemotron3_5AsrForRNNT

IDENTITIES = {
    'nemotron_asr_streaming': ('nvidia/nemotron-speech-streaming-en-0.6b',
                             'ebe59e5a817142986528bbbee5dba8db7b38ed50'),
    'nemotron3_5_asr': ('nvidia/nemotron-3.5-asr-streaming-0.6b',
                      'ea30d66debe3740a08b573244286791d423d6b3e'),
}

# Transcription-ready and broad-coverage locales in the pinned NVIDIA card.
# Other prompt slots exist for adaptation; they are not advertised as trained ASR.
MULTILINGUAL_LOCALES = ['en-US','en-GB','es-US','es-ES','fr-FR','fr-CA','it-IT',
    'pt-BR','pt-PT','nl-NL','de-DE','tr-TR','ru-RU','ar-AR','hi-IN','ja-JP','ko-KR',
    'vi-VN','uk-UA','pl-PL','sv-SE','cs-CZ','nb-NO','da-DK','bg-BG','fi-FI','hr-HR',
    'sk-SK','zh-CN','hu-HU','ro-RO','et-EE']


def load(directory):
    kind = json.loads((Path(directory)/'config.json').read_text())['model_type']
    repository, revision = IDENTITIES[kind]
    cls = Nemotron3_5AsrForRNNT if kind == 'nemotron3_5_asr' else NemotronAsrStreamingForRNNT
    model = cls.from_pretrained(directory, dtype=torch.float32, attn_implementation='sdpa').eval()
    processor = AutoProcessor.from_pretrained(directory)
    return model, processor, repository, revision


def prompt_inputs(model, processor, language):
    if not hasattr(model, 'prompt_projector'):
        if language not in ('auto', 'en', 'en-US'):
            raise ValueError('English checkpoint does not support this language')
        return {}, ()
    prompt_id = processor.prompt_dictionary[language]
    vector = torch.zeros(1, model.config.num_prompts, 1, 14)
    vector[:, prompt_id] = 1
    return {'prompt_ids': torch.tensor([prompt_id])}, (vector,)
