"""Compare native frontend/audio/prefill captures with the official FP32 oracle."""
import argparse, json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['fixture','capture','native','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    fixture = json.loads((a.fixture/'fixture.json').read_text())
    native = json.loads(a.native.read_text())
    def source(name):
        spec = fixture['tensors'][name]
        return np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape'])
    def captured(name,channels):
        return np.fromfile(a.capture/(name+'.f32'),np.float32).reshape(channels,-1).T
    rows = []
    comparisons = [('features',source('features')[0].T,128),
        ('audio_input',source('audio_input'),1024),('audio_output',source('audio_output'),2048)]
    for stage,stop in enumerate(fixture['stage_boundaries'][1:]):
        comparisons.append((f'text_{stage}_prefill',source('text_'+str(stop))[0],2048))
    for name,expected,channels in comparisons:
        actual = captured(name,channels)[:len(expected)]
        assert actual.shape == expected.shape and np.isfinite(actual).all(),name
        rows.append(dict(stage=name,relative_rms=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
            max_absolute=float(np.max(np.abs(actual-expected)))))
    tokens = native['runs'][0]['token_ids'][0]
    result = dict(repository=fixture['repository'],revision=fixture['revision'],stages=rows,
        source_text=fixture['text'],native_text=native['runs'][0]['text'],
        exact_token_parity=tokens==fixture['generated_ids'],native_token_count=len(tokens),
        source_token_count=len(fixture['generated_ids']))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
