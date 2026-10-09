"""Original whole-sequence FP32 waveform reference, run on the larger host."""
import argparse
from pathlib import Path


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel
    from transformers.utils import logging
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec', type=Path, required=True)
    parser.add_argument('--codes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    logging.disable_progress_bar(); torch.set_num_threads(8)
    model = AutoModel.from_pretrained(args.codec, trust_remote_code=True, dtype=torch.float32).eval()
    codes = torch.from_numpy(np.load(args.codes)).long().T[:,None]
    with torch.inference_mode():
        result = model.decode(codes, return_dict=True)
    pcm = result.audio[0,0,:int(result.audio_lengths[0])].numpy()
    sf.write(args.output, pcm, 24000, subtype='FLOAT')
    print('Original FP32 audio:', len(pcm)/24000, 'seconds', flush=True)


if __name__ == '__main__':
    main()
