"""Original Kyutai reference, loaded only from locally resolved snapshots."""
import sys
from pathlib import Path
import torch

REPOSITORY = 'kyutai/pocket-tts'
REVISION = 'a72dba0d1a5f1387c104f9d3e17abb8ab60b4fae'
SOURCE_REVISION = 'da629e60b68fc141a790daa05630735966b68720'
TOKENIZER_REVISION = REVISION
VOICE_REVISION = REVISION

def load(checkpoint, source, tokenizer, language="english"):
    sys.path.insert(0, str(source))
    from pocket_tts.models.tts_model import TTSModel
    from pocket_tts.utils.config import load_config
    cfg = load_config(source/f'pocket_tts/config/{language}.yaml')
    cfg.weights_path = str(checkpoint/f'languages/{language}/model.safetensors')
    cfg.weights_path_without_voice_cloning = None
    cfg.flow_lm.lookup_table.tokenizer_path = str(tokenizer)
    model = TTSModel._from_pydantic_config_with_weights(cfg, cfg.default_temperature, 1, None, cfg.default_eos_threshold).eval()
    return model

def relative(a, b):
    return float(((a.float()-b.float()).square().mean()/b.float().square().mean().clamp_min(1e-20)).sqrt())
