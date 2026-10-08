"""Count useful, unpadded dominant arithmetic in the original Kokoro forward."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models'/'Kokoro'))
from reference import load, voice


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    reference=json.loads(args.reference.read_text());model=load(args.checkpoint)
    totals=defaultdict(int)
    def stage(name):
        if name.startswith(('bert','text_encoder.cnn')): return 'text'
        if name.startswith(('predictor.F0','predictor.N')):return 'prosody'
        if name.startswith('decoder.generator.m_source'):return 'cpu_signal'
        if name.startswith('decoder.generator'):return 'vocoder'
        if name.startswith('decoder'):return 'acoustic'
        return 'cpu_recurrence'
    def hook(name):
        def count(module,inputs,output):
            x=inputs[0]
            if isinstance(module,torch.nn.Linear):f=2*math.prod(x.shape[:-1])*module.in_features*module.out_features
            elif isinstance(module,torch.nn.Conv1d):f=2*output.shape[0]*output.shape[-1]*module.in_channels*module.out_channels*module.kernel_size[0]//module.groups
            elif isinstance(module,torch.nn.ConvTranspose1d):f=2*x.shape[0]*x.shape[-1]*module.in_channels*module.out_channels*module.kernel_size[0]//module.groups
            elif isinstance(module,torch.nn.LSTM):
                positions=x.data.shape[0] if isinstance(x,torch.nn.utils.rnn.PackedSequence) else math.prod(x.shape[:-1])
                f=2*positions*4*module.hidden_size*(module.input_size+module.hidden_size)*(2 if module.bidirectional else 1)
            else:return
            totals[stage(name)]+=f
        return count
    handles=[m.register_forward_hook(hook(name)) for name,m in model.named_modules()
        if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d,torch.nn.ConvTranspose1d,torch.nn.LSTM))]
    with torch.no_grad():model(reference['phonemes'],voice(args.checkpoint,'af_heart',reference['phonemes']))
    for handle in handles:handle.remove()
    # The two attention matrix products are not nn.Linear module calls.
    c=model.bert.config;t=reference['tokens']
    totals['text']+=4*c.num_hidden_layers*t*t*c.hidden_size
    report=dict(flops=dict(totals),mac_counts_as_two_operations=True,
        note='Original unpadded shapes. Dominant dense, convolution, recurrent and attention products; excludes normalization, activations, gather and FFT. Not hardware occupancy.')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()
