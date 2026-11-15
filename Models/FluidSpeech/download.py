"""Stage a pinned, complete Fluid Speech source checkpoint for conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

REPOSITORY = 'FluidVoice-Labs/fluid-speech-pro'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['verbatim', 'clean'], default='verbatim')
    args = parser.parse_args()
    manifest = json.load(urllib.request.urlopen('https://huggingface.co/api/models/' + REPOSITORY + '?blobs=true', timeout=30))
    revision = manifest['sha']
    args.output.mkdir(parents=True, exist_ok=True)
    names = ['fluid-speech-pro.nemo', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
             'processor_config.json', 'generation_config.json', 'fluid_speech.py', 'README.md', 'LICENSE', 'NOTICE']
    subprocess.run(['hf', 'download', REPOSITORY, *names, '--revision', revision,
                    '--local-dir', str(args.output)], check=True)
    archive = args.output / 'fluid-speech-pro.nemo'
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    original = next(x for x in manifest['siblings'] if x['rfilename'] == archive.name)
    if digest != original['lfs']['sha256']:
        raise ValueError('checkpoint SHA256 differs from the resolved source snapshot')
    with tarfile.open(archive) as tar:
        for suffix, name in [('model_weights.ckpt', 'model_weights.ckpt'),
                             ('model_config.yaml', 'model_config.yaml'),
                             ('tokenizer.model', 'tokenizer.model')]:
            matches = [member for member in tar.getmembers() if member.isfile() and member.name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError('ambiguous or missing checkpoint member: ' + suffix)
            with (args.output / name).open('wb') as target:
                shutil.copyfileobj(tar.extractfile(matches[0]), target)
    import sentencepiece as spm
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.output / 'tokenizer.model'))
    vocabulary = json.loads((args.output / 'tokenizer.json').read_text())['model']['vocab']
    if len(tokenizer) != len(vocabulary) or any(vocabulary.get(tokenizer.id_to_piece(i)) != i for i in range(len(tokenizer))):
        raise ValueError('NeMo and Transformers token IDs differ')
    (args.output / 'hub-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output / 'fluid-source.json').write_text(json.dumps(dict(
        repository=REPOSITORY, revision=revision, mode=args.mode,
        checkpointSha256=digest), indent=2) + '\n')


if __name__ == '__main__':
    main()
