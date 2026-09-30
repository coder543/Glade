"""Check bounded causal prefill blocks against independent full-prompt fixtures."""
import argparse, gc, json
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from graphs import Prefill, ChunkedPrefill, compress
from reference import load, relative_rms


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'processor', 'fixture', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--layers', type=int, default=7)
    p.add_argument('--queries', type=int, default=64)
    p.add_argument('--context', type=int, default=4096)
    a = p.parse_args(); torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    source, _ = load(a.checkpoint, a.processor, dtype=torch.bfloat16,
        text_only=True, text_layer_limit=a.layers)
    fixture = json.loads((a.fixture / 'fixture.json').read_text())
    assert fixture['dtype'] == 'fp32'
    def tensor(name):
        spec = fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture / spec['path'], np.float32).reshape(spec['shape']))
    length = len(fixture['input_ids'])
    assert a.queries <= length <= a.context
    positions = sorted(set([0, (length // (2*a.queries))*a.queries, ((length-1)//a.queries)*a.queries]))
    module = ChunkedPrefill(Prefill(source.model.language_model.layers).float().layers, a.queries)
    for layer in module.layers: layer.batch_qk_norm = True
    cases = []
    for first in positions:
        active = min(a.queries, length-first)
        pad = lambda x: torch.nn.functional.pad(x, (0, a.queries-active))
        cos, sin = source.model.language_model.rotary_emb(torch.zeros(1, 1, 2048),
            torch.arange(first, first+a.queries)[None])
        keys = torch.zeros(1, a.layers*1024, 1, a.context); values = torch.zeros_like(keys)
        for layer in range(a.layers):
            for destination, name in [(keys, 'key'), (values, 'value')]:
                destination[:, layer*1024:(layer+1)*1024, :, :first] = tensor(f'{name}_{layer}')[...,:first,:].transpose(2,3).reshape(1,1024,1,first)
        mask = torch.full((1,a.context+a.queries,1,a.queries), -40000.)
        mask[:, :first] = 0
        mask[:, a.context:] = torch.where(torch.arange(a.queries)[:,None] <= torch.arange(a.queries)[None,:], 0., -40000.)[None,:,None,:]
        inputs = dict(hidden=pad(tensor('text_0')[:,first:first+active].transpose(1,2).unsqueeze(2)),
            cos=cos.transpose(1,2).unsqueeze(2).float(), sin=sin.transpose(1,2).unsqueeze(2).float(),
            mask=mask, keys=keys, values=values)
        expected = [pad(tensor(f'text_{a.layers}')[:,first:first+active].transpose(1,2).unsqueeze(2))]
        for name in ['key','value']:
            expected.append(torch.cat([pad(tensor(f'{name}_{layer}')[...,first:first+active,:].transpose(2,3).reshape(1,1024,1,active)) for layer in range(a.layers)],1))
        actual = module(**inputs)
        errors = [relative_rms(x[...,:active], y[...,:active]) for x,y in zip(actual,expected)]
        assert max(errors) < 1e-4, errors
        cases.append((first,active,inputs,expected,errors))
    module = compress(module, cases[0][2], 'w8a16')
    inputs = {name:value.half() for name,value in cases[0][2].items()}
    converter = TorchConverter()
    ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
    converter.add_exported_program(ep, entrypoint_name='prefill', input_names=list(inputs),
        output_names=['hidden','keys','values'])
    program = converter.to_coreai(); program.optimize(); program.save_asset(a.output/'prefill.aimodel')
    report = []
    for first, active, inputs, expected, fp32_errors in cases:
        inputs = {name:value.half() for name,value in inputs.items()}
        actual = module(**inputs)
        errors = [relative_rms(x[...,:active], y[...,:active]) for x,y in zip(actual,expected)]
        assert max(errors) < 0.06, errors
        specifications = {}
        for name,value in inputs.items():
            file = f'p{first}-{name}.f16'; value.numpy().tofile(a.output/file)
            specifications[name] = dict(path=file,shape=list(value.shape))
        for name,value in zip(['hidden','keys','values'],expected):
            file = f'p{first}-{name}-expected.f32'; value.numpy().tofile(a.output/file)
            spec = dict(asset=str((a.output/'prefill.aimodel').resolve()),function='prefill',
                inputs=specifications,expected=file,output_name=name,output_shape=list(value.shape),
                active_positions=active,capture_path=f'p{first}-{name}-native.f16')
            (a.output/f'p{first}-{name}.json').write_text(json.dumps(spec,indent=2)+'\n')
        report.append(dict(prefix=first,active=active,fp32_relative_rms=fp32_errors,
            w8a16_relative_rms=errors))
    (a.output/'authoring.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    del source,module,program,converter; gc.collect()


if __name__ == '__main__': main()
