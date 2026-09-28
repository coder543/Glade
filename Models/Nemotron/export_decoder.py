"""Export full FP16 ANE RNN-T predictor and vocabulary decision entry points."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from export_joint import Joint


def linear(weight, bias=None):
    layer = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
    layer.weight = nn.Parameter(weight[:, :, None, None].clone())
    if bias is not None:
        layer.bias = nn.Parameter(bias.clone())
    return layer


class Decoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for layer in range(2):
            prefix = 'decoder.lstm.'
            setattr(self, f'ih{layer}', linear(weights[prefix+f'weight_ih_l{layer}'],
                weights[prefix+f'bias_ih_l{layer}']+weights[prefix+f'bias_hh_l{layer}']))
            setattr(self, f'hh{layer}', linear(weights[prefix+f'weight_hh_l{layer}']))
        self.project = linear(weights['decoder.decoder_projector.weight'], weights['decoder.decoder_projector.bias'])
        self.joint = Joint(weights['joint.head.weight'], weights['joint.head.bias'])

    def forward(self, embedding, hidden, cell, encoder):
        def lstm(gates, cell):
            i, f, g, o = gates.chunk(4, 1)
            cell = f.sigmoid()*cell+i.sigmoid()*g.tanh()
            return o.sigmoid()*cell.tanh(), cell
        h0, c0 = lstm(self.ih0(embedding)+self.hh0(hidden[:, :640]), cell[:, :640])
        h1, c1 = lstm(self.ih1(h0)+self.hh1(hidden[:, 640:]), cell[:, 640:])
        prediction = self.project(h1)
        token = self.joint((encoder+prediction).relu())
        return torch.cat([h0,h1], 1), torch.cat([c0,c1], 1), prediction, token


class JointOnly(nn.Module):
    def __init__(self, joint):
        super().__init__(); self.joint = joint

    def forward(self, prediction, encoder):
        return self.joint((encoder+prediction).relu())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    with safe_open(a.checkpoint, framework='pt') as file:
        weights = {k: file.get_tensor(k).float().clone() for k in file.keys() if k.startswith(('decoder.','joint.'))}
    module = Decoder(weights).eval()
    oracle = nn.LSTM(640,640,2,batch_first=True).eval()
    oracle.load_state_dict({k.removeprefix('decoder.lstm.'):v for k,v in weights.items() if k.startswith('decoder.lstm.')})
    hidden = torch.zeros(1,1280,1,1); cell = torch.zeros_like(hidden)
    source_h = torch.zeros(2,1,640); source_c = torch.zeros_like(source_h)
    embeddings = weights['decoder.embedding.weight']
    torch.manual_seed(12345)
    maximum = 0
    for index in range(64):
        token_id = len(embeddings)-1 if index == 0 else index % len(embeddings)
        embedding = embeddings[token_id].reshape(1,640,1,1)
        encoder = torch.randn(1,640,1,14)
        source, (source_h, source_c) = oracle(embedding.reshape(1,1,640),(source_h, source_c))
        source_pred = torch.nn.functional.linear(source,weights['decoder.decoder_projector.weight'],weights['decoder.decoder_projector.bias']).reshape(1,640,1,1)
        expected = torch.nn.functional.conv2d((encoder+source_pred).relu(),weights['joint.head.weight'][:,:,None,None],weights['joint.head.bias']).argmax(1).flatten()
        hidden, cell, prediction, tokens = module(embedding,hidden,cell,encoder)
        errors = [float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y)) for x,y in
                  [(hidden.reshape(2,1,640),source_h),(cell.reshape(2,1,640),source_c),(prediction,source_pred)]]
        maximum = max(maximum,*errors)
        assert maximum < 1e-5, maximum
        assert torch.equal(tokens[0,0,0]*2048+tokens[0,1,0],expected)
    print('FP32 64-step recurrent parity; maximum relative RMS',maximum,flush=True)
    embeddings.half().numpy().tofile(a.output/'embeddings.f16')
    module.half()
    inputs = dict(embedding=embeddings[-1].reshape(1,640,1,1).half(),
                  hidden=torch.zeros(1,1280,1,1).half(),cell=torch.zeros(1,1280,1,1).half(),
                  encoder=torch.zeros(1,640,1,14).half())
    converter = TorchConverter()
    for name, part, args, outputs in [
        ('step',module,inputs,['hidden','cell','prediction','token']),
        ('joint',JointOnly(module.joint),dict(prediction=torch.zeros(1,640,1,1).half(),encoder=inputs['encoder']),['token'])]:
        ep = torch.export.export(part,tuple(args.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=name,input_names=list(args),output_names=outputs)
    program = converter.to_coreai();program.optimize();program.save_asset(a.output/'decoder.aimodel')
    (a.output/'qualification.json').write_text(json.dumps(dict(fp32_recurrent_steps=64,maximum_relative_rms=maximum),indent=2)+'\n')
    print('Saved ANE predictor/joint asset and FP16 embeddings',flush=True)


if __name__ == '__main__': main()
