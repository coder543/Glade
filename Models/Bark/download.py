"""Download one pinned source checkpoint; never fetch alternative runtimes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Bark.reference import SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=SOURCES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo, revision, filename, _ = SOURCES[args.variant]
    args.output.mkdir(parents=True, exist_ok=True)
    command = ['hf', 'download', repo, '--revision', revision, '--local-dir', str(args.output),
               '--max-workers', '2']
    for pattern in [filename, 'config.json', 'generation_config.json', 'processor_config.json',
                    'tokenizer*.json', 'mlx/tokenizer.model', 'mlx/config.json', 'NOTICE', 'README.md',
                    'coreml/LICENSE']:
        command += ['--include', pattern]
    subprocess.run(command, check=True)
    if args.variant != 'pro':
        # Both compressed releases ship the identical 8,192-piece SentencePiece
        # vocabulary. The sibling's standard HF JSON additionally records the
        # evaluated skip-special-token flags (unknown/pad/blank).
        pro_repo, pro_revision, _, _ = SOURCES['pro']
        subprocess.run(['hf', 'download', pro_repo, 'tokenizer.json', 'tokenizer_config.json',
            'processor_config.json', 'generation_config.json', '--revision', pro_revision,
            '--local-dir', str(args.output), '--max-workers', '2'], check=True)
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(args.output/'mlx/tokenizer.model'))
        vocab = json.loads((args.output/'tokenizer.json').read_text())['model']['vocab']
        if len(sp) != len(vocab) or any(vocab.get(sp.id_to_piece(i)) != i for i in range(len(sp))):
            raise ValueError('Bark source vocabularies differ')
    (args.output/'bark-source.json').write_text(json.dumps(dict(
        variant=args.variant, repository=repo, revision=revision), indent=2)+'\n')


if __name__ == '__main__':
    main()
