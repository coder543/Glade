"""Package portable Core ML graphs and the 110M checkpoint's host sidecars."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True, help='Qualified 15-second Core AI bundle')
    parser.add_argument('--encoder', type=Path, required=True, help='Qualified encoder.mlpackage')
    parser.add_argument('--subsampling', type=Path, required=True, help='Qualified subsampling.mlpackage')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.bundle / 'metadata.json').read_text())
    policy = json.loads((args.bundle / 'runtime.json').read_text())
    assert metadata['format'] == 'parakeet-hybrid-coreai-v1'
    assert metadata['repository'] == 'nvidia/parakeet-tdt_ctc-110m'
    assert metadata['frame_buckets'] == [192] and policy['chunk_seconds'] == 15

    # Reading specifications does not compile or load either graph.
    from coremltools.models.utils import load_spec
    expected = {
        'subsampling': {'inputs': {'mel': [1, 1, 80, 1536], 'mask1': [1, 1, 768, 1],
                                  'mask2': [1, 1, 384, 1], 'mask3': [1, 1, 192, 1]},
                        'outputs': {'hidden': [1, 512, 1, 192]}},
        'encoder': {'inputs': {'hidden': [1, 512, 1, 192], 'valid': [1, 1, 1, 192]},
                    'outputs': {'encoded': [1, 640, 1, 192], 'ctc_tokens': [1, 1, 1, 192]}}
    }
    for name in ['encoder', 'subsampling']:
        spec = load_spec(str(getattr(args, name)))
        actual = {'inputs': {v.name: list(v.type.multiArrayType.shape) for v in spec.description.input},
                  'outputs': {v.name: list(v.type.multiArrayType.shape) for v in spec.description.output}}
        assert actual == expected[name], (name, actual)

    args.output.mkdir(parents=True, exist_ok=False)
    for name in ['encoder', 'subsampling']:
        shutil.copytree(getattr(args, name), args.output / (name + '.mlpackage'))
    for name in ['decoder.f32', 'decoder.json', 'vocabulary.json', 'mel-filter.f32', 'window.f32', 'LICENSE', 'NOTICE']:
        shutil.copy2(args.bundle / name, args.output / name)
    metadata['format'] = 'parakeet-hybrid-coreml-v1'
    metadata.pop('decoder_batches')
    metadata.update(graphs=['subsampling.mlpackage', 'encoder.mlpackage'], encoder_output='encoded',
                    ctc_output='ctc_tokens', frontend='parakeet-80-mel-v1')
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (args.output / 'runtime.json').write_text(json.dumps(dict(profile='coreml', chunk_seconds=15,
        encoder_concurrency=4, recording_batch_size=8, decoder='cpu', decoder_layers=1, mode='tdt',
        compute_units='cpuAndNeuralEngine', prediction_api='async', specialization_strategy='fastPrediction'), indent=2) + '\n')
    print('Packaged', args.output)


if __name__ == '__main__':
    main()
