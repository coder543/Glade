"""Package the original packed Earlybird weights for the native Swift runtime.

No weight requantization, dequantized checkpoint or compiled artifacts are added.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def package(checkpoint, output, revision, encoder_asset=None):
    names = ['earlybird.safetensors', 'tokenizer.json', 'config.json', 'generation_config.json', 'LICENSE', 'NOTICE']
    assert not output.exists(), 'Use a fresh output directory'
    assert all((checkpoint / name).is_file() for name in names), 'Incomplete checkpoint'
    config = json.loads((checkpoint / 'config.json').read_text())
    assert config['hidden_size'] == 320 and config['num_hidden_layers'] == 6
    assert config['vocab_size'] == 19007 and config['max_position_embeddings'] == 4096
    encoder = config['encoder_config']
    assert encoder['hidden_size'] == 320 and encoder['frame_ms'] == 5
    assert encoder['sliding_windows'] == [[16, 4], [16, 4], [16, 0], [16, 0], [16, 4], [16, 4]]
    tokenizer = json.loads((checkpoint / 'tokenizer.json').read_text())
    assert tokenizer['model']['type'] == 'BPE'
    vocabulary = tokenizer['model']['vocab']
    assert sorted(vocabulary.values()) == list(range(19007))
    ordered = [''] * 19007
    for piece, index in vocabulary.items():
        ordered[index] = piece
    assert ordered[:3] == ['<unk>', '<s>', '</s>']
    assert len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
    assert config['head_dim'] == 40 and config['num_attention_heads'] == 8
    assert config['intermediate_size'] == 1280 and encoder['num_hidden_layers'] == 6
    assert config['rope_parameters']['rope_theta'] == 10000 and config['rope_parameters']['partial_rotary_factor'] == .8
    if encoder_asset:
        assert all((encoder_asset / name).is_file() for name in ['main.hash', 'main.mlirb', 'metadata.json'])
    output.mkdir(parents=True)
    for name in names:
        shutil.copyfile(checkpoint / name, output / name)
    if encoder_asset:
        subprocess.run(['rsync', '-a', str(encoder_asset) + '/', str(output / 'encoder.aimodel') + '/'], check=True)
    (output / 'vocabulary.json').write_text(json.dumps(ordered, ensure_ascii=False) + '\n')
    metadata = dict(schemaVersion=1, modelFamily='earlybird', repository='sahilmahendrakar/Earlybird-29M',
                    preferredEncoder='ane' if encoder_asset else 'mlx',
                    revision=revision, weights='earlybird.safetensors', precision='original-packed-4bit',
                    sampleRate=16000, stepSamples=1280, frameSamples=80, encoderStride=4,
                    hiddenSize=320, layers=6, heads=8, vocabularySize=19007, audioPositions=4096,
                    slidingWindows=encoder['sliding_windows'], defaultGuesses=0, minimumDecodeSeconds=.24,
                    tokensPerSecondBudget=6.5, tokenBudgetMargin=4, sampler='greedy',
                    finalFramePolicy='zero-pad-incomplete-5ms-frame',
                    samplingSource=f'https://huggingface.co/sahilmahendrakar/Earlybird-29M/blob/{revision}/earlybird.py')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    inventory = [dict(file=str(p.relative_to(output)), sizeBytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'inventory.json']
    (output / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--encoder', type=Path)
    args = parser.parse_args()
    package(args.checkpoint, args.output, args.revision, args.encoder)
