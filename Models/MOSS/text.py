"""Text-only conditioning through the native MOSS prompt format."""
import json
from pathlib import Path


def load_processor(path):
    from transformers import Qwen2TokenizerFast
    from mlx_audio.tts.models.moss_tts.config import ModelConfig
    from mlx_audio.tts.models.moss_tts.processor import MossTTSDelayProcessor
    path = Path(path)
    config = ModelConfig.from_dict(json.loads((path / 'config.json').read_text()))
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(path), local_files_only=True)
    return MossTTSDelayProcessor(tokenizer, config)


def prompt_for_text(processor, text, language='English'):
    # `tokens=` would request a speaking duration from the model. Budgeting is
    # intentionally external: estimate natural duration without forcing it.
    message = processor.build_user_message(text=text, language=language)
    return processor([[message]])['input_ids'][0]
