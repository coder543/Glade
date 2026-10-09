"""Export conditioning rows with the original Transformers processor, without weights."""
import argparse
from pathlib import Path


def main():
    import numpy as np
    import torch
    from transformers import AutoConfig, Qwen2TokenizerFast
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--text', type=Path, required=True)
    parser.add_argument('--voice-codes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cls = get_class_from_dynamic_module('processing_moss_tts.MossTTSDelayProcessor', str(args.upstream))
    config = AutoConfig.from_pretrained(args.upstream, trust_remote_code=True)
    tokenizer = Qwen2TokenizerFast.from_pretrained(args.upstream)
    processor = cls(tokenizer=tokenizer, model_config=config)
    codes = torch.from_numpy(np.fromfile(args.voice_codes, dtype=np.int32).reshape(-1, 32).astype(np.int64))
    message = processor.build_user_message(text=args.text.read_text(), language='English', reference=[codes])
    prompt = processor([[message]])['input_ids'].numpy().astype(np.int32)
    np.save(args.output, prompt)
    print('Original conditioning shape:', prompt.shape)


if __name__ == '__main__':
    main()
