"""Single 14-position graph accepting either 2 or 14 valid positions per call."""
import argparse
import sys
from pathlib import Path

import torch
from transformers import NemotronAsrStreamingForRNNT
from coreai_torch import TorchConverter

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Models/Nemotron"))
from encoder import Encoder, compress
from export import add


class PaddedEncoder(Encoder):
    def forward(self, hidden, keys, values, convolutions, mask, preview):
        return super().forward(hidden, keys, values, convolutions, mask, preview_gate=preview > 0)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    model = NemotronAsrStreamingForRNNT.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
    encoder = PaddedEncoder(model.eval())
    inputs = tuple(torch.zeros(shape) for shape in [
        (1,1024,1,14), (24,1024,1,70), (24,1024,1,70), (24,1024,1,8), (1,84,1,1), (1,1,1,1)])
    module = compress(encoder, inputs, fp16_projector=True)
    converter = TorchConverter()
    add(converter, module, tuple(x.half() for x in inputs), "main",
        ["hidden","keys","values","convolutions","mask","preview"],
        ["encoded","next_keys","next_values","next_convolutions"])
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(args.output)


if __name__ == "__main__":
    main()
