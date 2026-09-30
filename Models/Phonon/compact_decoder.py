"""Store the original INT6 decoder matrices; build the embedding projection at load."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Phonon.container import _intn

NAMES = {
    'decoder.embedding.weight':'embedding', 'decoder.lstm.weight_ih_l0':'ih0',
    'decoder.lstm.weight_hh_l0':'hh0', 'decoder.lstm.weight_ih_l1':'ih1',
    'decoder.lstm.weight_hh_l1':'hh1', 'decoder.decoder_projector.weight':'project',
    'decoder.decoder_projector.bias':'project_bias', 'joint.head.weight':'head',
    'joint.head.bias':'head_bias', 'decoder.lstm.bias_ih_l0':'bias_ih0',
    'decoder.lstm.bias_hh_l0':'bias_hh0', 'decoder.lstm.bias_ih_l1':'bias_ih1',
    'decoder.lstm.bias_hh_l1':'bias_hh1'}


def write_decoder(checkpoint: Path, output: Path):
    metadata_path = output/'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    assert metadata['repository'] == 'FermionResearch/Phonon-2'
    tensors = {}
    with (checkpoint/'model.fermion').open('rb') as source, (output/'decoder.i6').open('wb') as dest:
        header = json.loads(source.read(int.from_bytes(source.read(8),'little')))
        assert header['format'] == 'fermion-five-value-parakeet-v1'
        for record in header['index']:
            if record['n'] not in NAMES:
                source.seek(record['b'],1)
                continue
            raw = source.read(record['b'])
            name, shape = NAMES[record['n']], record['shape']
            if len(shape) == 2:
                assert record['k'] == 'int6'
                # Copy the published codes and scales verbatim.
                kind = 'int6'
            else:
                assert len(shape) == 1 and record['k'] in ('fp16','int6')
                value = _intn(raw,shape,6) if record['k'] == 'int6' else np.frombuffer(raw,dtype='<f2')
                raw = value.astype('<f4').tobytes()
                kind = 'float32'
            tensors[name] = dict(offset=dest.tell(),bytes=len(raw),shape=shape,kind=kind)
            dest.write(raw)
    assert set(tensors) == set(NAMES.values())
    (output/'decoder-packed.json').write_text(json.dumps(dict(format='phonon-int6-decoder-v1',tensors=tensors),indent=2)+'\n')
    metadata['decoder_storage'] = 'phonon-int6-v1'
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    print('Compact decoder bytes:',(output/'decoder.i6').stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    write_decoder(a.checkpoint, a.output)


if __name__ == '__main__': main()
