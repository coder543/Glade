"""Retain native INT5/6 or BF16 matrices; derive embedding gates at load time."""
import json
from pathlib import Path
import numpy as np
from .container import header, integer_codes

NAMES = {
    'decoder.embedding.weight': 'embedding', 'decoder.lstm.weight_ih_l0': 'ih0',
    'decoder.lstm.weight_hh_l0': 'hh0', 'decoder.lstm.weight_ih_l1': 'ih1',
    'decoder.lstm.weight_hh_l1': 'hh1', 'decoder.decoder_projector.weight': 'project',
    'decoder.decoder_projector.bias': 'project_bias', 'joint.head.weight': 'head',
    'joint.head.bias': 'head_bias', 'decoder.lstm.bias_ih_l0': 'bias_ih0',
    'decoder.lstm.bias_hh_l0': 'bias_hh0', 'decoder.lstm.bias_ih_l1': 'bias_ih1',
    'decoder.lstm.bias_hh_l1': 'bias_hh1',
}


def pack_int6(codes, scales):
    if codes.min() < -32 or codes.max() > 31:
        raise ValueError('decoder integer codes exceed six bits')
    values = codes.reshape(-1).astype(np.int32) + 32
    values = np.pad(values, (0, (-len(values)) % 4), constant_values=32).astype(np.uint32).reshape(-1, 4)
    packed = values[:, 0] | values[:, 1] << 6 | values[:, 2] << 12 | values[:, 3] << 18
    triples = np.stack([packed & 255, packed >> 8 & 255, packed >> 16 & 255], axis=1).astype(np.uint8)
    return triples.tobytes() + scales.astype('<f2').tobytes()


def write_decoder(model, checkpoint: Path, output: Path):
    native = {}
    if (checkpoint/'model.bark').exists():
        with (checkpoint/'model.bark').open('rb') as stream:
            for entry in header(stream)['index']:
                name, kind = entry['n'], entry['k']
                if name in NAMES and len(entry['shape']) == 2:
                    if kind not in ('ansint5', 'ansint6'):
                        raise ValueError('Bark decoder matrix is not native integer storage')
                    native[name] = integer_codes(stream, entry)
                else:
                    count = entry['b'] + entry.get('lev', 0) + entry.get('s', 0) + entry.get('meta', 0)
                    stream.seek(count, 1)
    records = {}
    state = model.state_dict()
    with (output/'decoder.bin').open('wb') as stream:
        for name, key in NAMES.items():
            value = state[name].detach().float().numpy()
            if value.ndim == 1:
                raw, kind = value.astype('<f4').tobytes(), 'float32'
            elif name in native:
                codes, scales = native.pop(name)
                restored = codes.astype(np.float32) * scales.astype(np.float32)[:, None]
                if restored.tobytes() != value.tobytes():
                    raise ValueError(f'native decoder codes changed {name}')
                raw, kind = pack_int6(codes, scales), 'int6'
            else:
                bits = value.view(np.uint32)
                if np.any(bits & 65535):
                    raise ValueError(f'decoder matrix is not exactly BF16: {name}')
                raw, kind = (bits >> 16).astype('<u2').tobytes(), 'bfloat16'
            records[key] = dict(offset=stream.tell(), bytes=len(raw), shape=list(value.shape), kind=kind)
            stream.write(raw)
    if native:
        raise ValueError('unused native decoder matrices')
    (output/'decoder-packed.json').write_text(json.dumps(dict(
        format='parakeet-packed-decoder-v1', tensors=records), indent=2)+'\n')
    metadata = json.loads((output/'metadata.json').read_text())
    metadata['decoder_storage'] = 'packed-v1'
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    for name in ['decoder.f32', 'decoder.json']:
        (output/name).unlink()
