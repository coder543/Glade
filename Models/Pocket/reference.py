"""Original Kyutai reference, loaded only from locally resolved snapshots."""
import sys
from pathlib import Path
import torch

REPOSITORY = 'kyutai/pocket-tts'
REVISION = '3e82814a68665eec246ff649b14c71331f955c06'
SOURCE_REVISION = '41cbc84af539ea78a804ffca5f9c6edc1a22ce44'
TOKENIZER_REVISION = '1e08e6a23401048648a9fdcfde2f89348215c2a7'
VOICE_REVISION = '1e08e6a23401048648a9fdcfde2f89348215c2a7'

def load(checkpoint, source, tokenizer, language="english"):
    sys.path.insert(0, str(source))
    from pocket_tts.models.tts_model import TTSModel
    from pocket_tts.utils.config import load_config
    cfg = load_config(source/f'pocket_tts/config/{language}.yaml')
    cfg.weights_path = str(checkpoint/f'languages/{language}/model.safetensors')
    cfg.weights_path_without_voice_cloning = None
    cfg.flow_lm.lookup_table.tokenizer_path = str(tokenizer)
    model = TTSModel._from_pydantic_config_with_weights(cfg, cfg.default_temperature, 1, None, -4).eval()
    return model

def relative(a, b):
    return float(((a.float()-b.float()).square().mean()/b.float().square().mean().clamp_min(1e-20)).sqrt())
