"""Original FP32 reference encoding; run in the disposable host's venv."""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel
    from transformers.utils import logging
    from safetensors.torch import save_file
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chunk-seconds', type=float)
    parser.add_argument('--processor-source', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    logging.disable_progress_bar()
    model = AutoModel.from_pretrained(str(args.codec), trust_remote_code=True, dtype=torch.float32).eval()
    audio, rate = sf.read(args.audio, dtype='float32')
    assert rate == 24000 and audio.ndim == 1
    wave = torch.from_numpy(audio)
    if args.processor_source:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        processor = get_class_from_dynamic_module('processing_moss_tts.MossTTSDelayProcessor', str(args.processor_source))
        wave = processor.loudness_normalize(wave)
    with torch.inference_mode():
        result = model.encode(wave[None, None], chunk_duration=args.chunk_seconds, return_dict=True)
    np.asarray(result.audio_codes[:, 0].T).astype(np.int32).tofile(args.output / 'codes.i32')
    save_file({'latent': result.encoder_hidden_states.contiguous()}, str(args.output / 'latent.safetensors'))
    (args.output / 'reference.json').write_text(json.dumps(dict(frames=int(result.audio_codes_lengths[0]),
                                                             audio_seconds=len(audio)/rate), indent=2)+'\n')
    print('Reference frames:', int(result.audio_codes_lengths[0]), flush=True)


if __name__ == '__main__':
    main()
