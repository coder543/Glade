"""Export a shared Nemotron English Conformer block and matched encoder fixtures."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import soundfile
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Models/Nemotron"), str(ROOT / "Models/Phonon")]
from encoder import Block, linear
from external_weights import MatmulProjection
from transformers import AutoProcessor, NemotronAsrStreamingForRNNT


class Depthwise(nn.Module):
    """Nine depthwise taps over the causal convolution history."""
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, x):
        width = x.shape[3] - 8
        taps = [
            x[..., i:i + width] * self.weight[:, :, :, i:i + 1].transpose(0, 1)
            for i in range(9)
        ]
        result = sum(taps)
        if self.bias is not None:
            result = result + self.bias[None, :, None, None]
        return result


class Reusable(nn.Module):
    def __init__(self, source, query):
        super().__init__()
        self.block = Block(source, query=query)
        for name, module in list(self.block.named_modules()):
            if not isinstance(module, nn.Conv2d):
                continue
            # This Fourier basis depends only on position geometry.
            if ".relative." in name and name.endswith(".output"):
                continue
            parent, _, leaf = name.rpartition(".")
            replacement = (MatmulProjection(module) if module.kernel_size == (1, 1)
                           else Depthwise(module))
            setattr(self.block.get_submodule(parent), leaf, replacement)
        self.names = [k for k, _ in self.block.named_parameters()
                      if not (".relative." in k and k.endswith(".output.weight"))]
        self.names += ["attention.u", "attention.v_bias"]

    def weights(self):
        state = self.block.state_dict()
        return tuple(state[k] for k in self.names)

    def forward(self, hidden, keys, values, convolution, mask, *weights):
        return torch.func.functional_call(self.block, dict(zip(self.names, weights)),
                                          (hidden, keys, values, convolution, mask))


def add(converter, module, inputs, name, input_names, output_names):
    ep = torch.export.export(module, inputs).run_decompositions(get_decomp_table())
    converter.add_exported_program(ep, entrypoint_name=name, input_names=input_names,
                                   output_names=output_names)


def fixtures(out_dir, model, mel, name, schedule, banks):
    # Export the same audio with independent source-managed caches for each cadence.
    folder = out_dir / name
    folder.mkdir(exist_ok=True)
    steps = []
    captured = []
    hook = model.encoder.layers[0].register_forward_pre_hook(
        lambda _, args: captured.append(args[0].detach()))
    cursor, states, padding = 0, None, None
    positions = 0
    for step, q in enumerate(schedule):
        frames = q * 8 - (7 if step == 0 else 0)
        assert cursor + frames <= mel.shape[1]
        out = model.get_audio_features(input_features=mel[:, cursor:cursor + frames],
            use_cache=True, past_key_values=states, padding_cache=padding,
            num_lookahead_tokens=q-1)
        states, padding = out.past_key_values, out.padding_cache
        cursor += frames
        hidden = captured.pop().transpose(1, 2).unsqueeze(2).contiguous().half()
        expected = out.pooler_output.transpose(1, 2).unsqueeze(2).contiguous().float()
        hidden.numpy().tofile(folder / f"input-{step}.f16")
        expected.numpy().tofile(folder / f"expected-{step}.f32")
        steps.append(min(70, positions))
        positions += q
    hook.remove()
    return {"banks": banks, "history": steps, "schedule": schedule}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    model = NemotronAsrStreamingForRNNT.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    pcm, rate = soundfile.read(args.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1
    mel = processor(pcm, sampling_rate=rate, return_tensors="pt").input_features
    common = args.out / "tensors"
    common.mkdir(exist_ok=True)
    manifest = {}
    converter = TorchConverter()
    stored = set()
    for q in (14, 2):
        banks = []
        for index, layer in enumerate(model.encoder.layers):
            module = Reusable(layer, q).eval().half()
            bank = {}
            for key, tensor in zip(module.names, module.weights()):
                data = tensor.contiguous().numpy().tobytes()
                digest = hashlib.sha256(data).hexdigest()
                if digest not in stored:
                    (common / digest).write_bytes(data)
                    stored.add(digest)
                bank[key.replace(".", "_")] = {"file": digest, "shape": list(tensor.shape)}
            banks.append(bank)
            if index == 0:
                x = torch.zeros(1, 1024, 1, q).half()
                k = torch.zeros(1, 1024, 1, 70).half()
                c = torch.zeros(1, 1024, 1, 8).half()
                mask = torch.zeros(1, 70 + q, 1, 1).half()
                add(converter, module, (x, k, k.clone(), c, mask, *module.weights()),
                    f"block_{q}", ["hidden", "keys", "values", "convolution", "mask", *bank],
                    ["encoded", "next_keys", "next_values", "next_convolution"])
                add(converter, linear(model.encoder_projector).half(), (x,), f"project_{q}",
                    ["hidden"], ["encoded"])
        manifest[str(q)] = fixtures(args.out, model, mel, str(q), [q] * (224 // q), banks)
        print("Authored", q, flush=True)
    manifest["mixed"] = fixtures(args.out, model, mel, "mixed", [14]*6 + [2]*14 + [14]*8, [])
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(args.out / "block.aimodel")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
