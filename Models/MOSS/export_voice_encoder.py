"""Export original FP32 audio-encoder tensors for native Swift voice import."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.checkpoint / 'config.json').read_text())
    index = json.loads((args.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    groups = {}
    for name, file in index.items():
        if not name.startswith('encoder.'):
            continue
        if '.transformer.layers.' in name:
            parts = name.split('.')
            group = f'encoder-{parts[1]}-{parts[4]}'
        else:
            group = 'projections'
        groups.setdefault(group, []).append((name, file))
    files = []
    for group, rows in groups.items():
        output = args.output / (group + '.safetensors')
        if not output.exists():
            tensors = {}
            for name, file in rows:
                with safe_open(str(args.checkpoint / file), framework='numpy') as source:
                    value = source.get_tensor(name)
                    assert value.dtype == np.float32
                    canonical = name.replace('.self_attn.in_proj.weight','.self_attn.in_projs.0.weight')\
                        .replace('.self_attn.out_proj.weight','.self_attn.out_projs.0.weight')\
                        .replace('.ffn.0.weight','.linear1.weight').replace('.ffn.2.weight','.linear2.weight')
                    tensors[canonical] = np.ascontiguousarray(value)
            save_file(tensors, str(output))
        files.append(output.name)
        print('Saved', output.name, output.stat().st_size, flush=True)
    channels = config.get('number_channels', 1)
    nano = config['encoder_kwargs'][-1]['module_type'] == 'PatchedPretransform'
    metadata = dict(schema_version=3 if nano else 2 if channels > 1 else 1, model_family='moss_voice_encoder', precision='float32',
                    source_revision=args.source_revision, sample_rate=config['sampling_rate'],
                    downsample_rate=config['downsample_rate'], context_seconds=config['causal_transformer_context_duration'],
                    encoder=config['encoder_kwargs'], weight_files=files,
                    loudness=None if nano else dict(target_dbfs=-20,minimum_gain_db=-3,maximum_gain_db=3),
                    attention='causal sliding window, equivalent to whole-reference encoding')
    if channels > 1:
        metadata['channels'] = channels
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
