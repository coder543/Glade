"""Public Core AI predictor + joint graph for decoder placement experiments."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from reference import load
from ane import linear


class Decision(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.size = model.config.vocab_size
        self.head = model.joint.head
        self.register_buffer('indices', torch.arange(self.size).float()[None, :])
        self.register_buffer('durations', torch.arange(5).float()[None, :])

    def forward(self, prediction, encoder):
        logits = self.head(F.relu(prediction+encoder))
        token, duration = logits[:, :self.size], logits[:, self.size:]
        token = torch.where(token == token.amax(-1, keepdim=True), self.indices, float(self.size)).amin(-1, keepdim=True)
        duration = torch.where(duration == duration.amax(-1, keepdim=True), self.durations, 5.).amin(-1, keepdim=True)
        return token, duration


class Step(nn.Module):
    def __init__(self, model):
        super().__init__()
        lstm = model.decoder.lstm
        self.hh0 = nn.Linear(640, 2560, bias=False)
        self.hh0.weight = lstm.weight_hh_l0
        self.ih1 = nn.Linear(640, 2560)
        self.ih1.weight = lstm.weight_ih_l1
        self.ih1.bias = nn.Parameter(lstm.bias_ih_l1+lstm.bias_hh_l1)
        self.hh1 = nn.Linear(640, 2560, bias=False)
        self.hh1.weight = lstm.weight_hh_l1
        self.project = model.decoder.decoder_projector
        self.decision = Decision(model)

    def forward(self, gates, hidden, cell, encoder):
        def step(g, c):
            i, f, candidate, o = g.chunk(4, -1)
            c = f.sigmoid()*c+i.sigmoid()*candidate.tanh()
            return o.sigmoid()*c.tanh(), c
        h0, c0 = step(self.hh0(hidden[:, :640])+gates, cell[:, :640])
        h1, c1 = step(self.ih1(h0)+self.hh1(hidden[:, 640:]), cell[:, 640:])
        prediction = self.project(h1)
        token, duration = self.decision(prediction, encoder)
        return torch.cat([h0, h1], -1), torch.cat([c0, c1], -1), prediction, token, duration


class BatchedStep(nn.Module):
    """BC1S layout, with independent utterances along S for ANE weight reuse."""
    def __init__(self, model):
        super().__init__()
        self.size = model.config.vocab_size
        source = Step(model)
        self.hh0, self.ih1, self.hh1, self.project, self.head = [linear(x) for x in
            (source.hh0, source.ih1, source.hh1, source.project, model.joint.head)]
        if self.size <= 2048:
            self.register_buffer('indices', torch.arange(self.size).float()[None, :, None, None])
        else:
            # Never represent a global 8K token ID in FP16. Each head partition
            # returns a local ID <= 2047; the host combines (partition, local).
            self.parts = nn.ModuleList()
            for first in range(0, self.size, 2048):
                last = min(first+2048, self.size)
                head = nn.Linear(640, last-first)
                head.weight = nn.Parameter(model.joint.head.weight[first:last].detach().clone())
                head.bias = nn.Parameter(model.joint.head.bias[first:last].detach().clone())
                self.parts.append(linear(head))
            duration = nn.Linear(640, 5)
            duration.weight = nn.Parameter(model.joint.head.weight[self.size:].detach().clone())
            duration.bias = nn.Parameter(model.joint.head.bias[self.size:].detach().clone())
            self.duration_head = linear(duration)
            del self.head
            self.register_buffer('indices', torch.arange(2048).float()[None, :, None, None])
            self.register_buffer('part_indices', torch.arange(len(self.parts)).float()[None, :, None, None])
        self.register_buffer('durations', torch.arange(5).float()[None, :, None, None])

    def forward(self, gates, hidden, cell, prediction, encoder, update):
        def step(g, c):
            i, f, candidate, o = g.chunk(4, 1)
            c = f.sigmoid()*c+i.sigmoid()*candidate.tanh()
            return o.sigmoid()*c.tanh(), c
        h0, c0 = step(self.hh0(hidden[:, :640])+gates, cell[:, :640])
        h1, c1 = step(self.ih1(h0)+self.hh1(hidden[:, 640:]), cell[:, 640:])
        prediction = self.project(h1)*update+prediction*(1-update)
        hidden = torch.cat([h0, h1], 1)*update+hidden*(1-update)
        cell = torch.cat([c0, c1], 1)*update+cell*(1-update)
        joint = F.relu(prediction+encoder)
        if self.size <= 2048:
            logits = self.head(joint)
            token, duration = logits[:, :self.size], logits[:, self.size:]
            token = torch.where(token == token.amax(1, keepdim=True), self.indices, float(self.size)).amin(1, keepdim=True)
        else:
            scores, locals = [], []
            for head in self.parts:
                values = head(joint)
                score = values.amax(1, keepdim=True)
                local = torch.where(values == score, self.indices[:, :values.shape[1]], 2048.).amin(1, keepdim=True)
                scores.append(score); locals.append(local)
            scores, locals = torch.cat(scores, 1), torch.cat(locals, 1)
            part = torch.where(scores == scores.amax(1, keepdim=True), self.part_indices, float(len(self.parts))).amin(1, keepdim=True)
            local = torch.where(self.part_indices == part, locals, 2048.).amin(1, keepdim=True)
            token = torch.cat([part, local], 1)
            duration = self.duration_head(joint)
        duration = torch.where(duration == duration.amax(1, keepdim=True), self.durations, 5.).amin(1, keepdim=True)
        return hidden, cell, prediction, token, duration


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batched', action='store_true')
    p.add_argument('--batches', type=int, nargs='+', choices=[16, 32, 64, 128], default=[16, 32],
                   help='Independent utterance lane counts for the batched decoder asset.')
    a = p.parse_args()
    torch.set_num_threads(2)
    model, _ = load(a.checkpoint)
    converter = TorchConverter()
    with torch.inference_mode():
        if a.batched:
            # One module owns all constant tensors so the converter can share
            # weights between exported static lane counts in the same asset.
            module = BatchedStep(model).eval().half()
            for batch in sorted(set(a.batches)):
                inputs = {name:torch.zeros(1, channels, 1, batch).half() for name,channels in
                    [('gates',2560),('hidden',1280),('cell',1280),('prediction',640),('encoder',640),('update',1)]}
                ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
                converter.add_exported_program(ep, entrypoint_name=f'batch_{batch}', input_names=list(inputs),
                    output_names=['hidden','cell','prediction','token','duration'])
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(a.output)
            return
        for name, module, inputs, outputs in [
            ('step', Step(model), dict(gates=torch.zeros(1,2560), hidden=torch.zeros(1,1280),
                cell=torch.zeros(1,1280), encoder=torch.zeros(1,640)),
                ['hidden', 'cell', 'prediction', 'token', 'duration']),
            ('joint', Decision(model), dict(prediction=torch.zeros(1,640), encoder=torch.zeros(1,640)),
                ['token', 'duration'])]:
            ep = torch.export.export(module.eval(), tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep, entrypoint_name=name, input_names=list(inputs), output_names=outputs)
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(a.output)


if __name__ == '__main__': main()
