"""Package only runtime files, attribution and streaming-verifiable checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--license', type=Path, required=True, help='Apache License 2.0 text')
    args = p.parse_args()
    metadata = json.loads((args.source/'metadata.json').read_text())
    assert metadata['format'] == 'granite-turboctc-coreai-v1'
    assert 'Apache License' in args.license.read_text() and 'Version 2.0' in args.license.read_text()
    files = ['metadata.json', 'tokenizer.json']
    for index in range(len(metadata['stage_boundaries'])-1):
        files += [f'stage_{index}.aimodel/{name}' for name in ['main.mlirb', 'main.hash', 'metadata.json']]
    assert all((args.source/name).is_file() and (args.source/name).stat().st_size > 0 for name in files)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in files:
        destination = args.output/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.source/name, destination)
    shutil.copy2(args.license, args.output/'LICENSE')
    (args.output/'README.md').write_text(f'''---
license: apache-2.0
language: en
base_model: {metadata['repository']}
pipeline_tag: automatic-speech-recognition
---

# Granite Speech 5.0 470M TurboCTC — Core AI

Apple Core AI conversion of IBM's English CTC speech recognizer, pinned to
[{metadata['revision']}](https://huggingface.co/{metadata['repository']}/tree/{metadata['revision']}).
The upstream model and these converted weights use Apache License 2.0.

Requires Core AI on physical Apple silicon with macOS 27 or iOS 27.
The graph accepts model-specific log-mel/delta features and a validity mask;
it does not accept raw audio. A host frontend and CTC collapse/tokenizer are required.
Weights are {metadata['weight_precision']}, activations are FP16; convolution
output projections retain FP16 weights. Static entry points share weights.
Relative attention: {metadata.get('relative_attention', 'gather')}.
Relative-position projection weights retain FP16 when
`preserve_relative` is true in metadata; the Fourier form retains every offset
and frequency, with no attention-window or context reduction.
Capacity buckets (50 input frames/second): {metadata['frame_buckets']}.
Split longer recordings into bounded utterances without discarding audio.

Source `.aimodel` assets specialize for the device on first use. They are not
precompiled `.aimodelc` assets; compilation and execution placement depend on
the OS/device. SHA256.json records every distributed file except itself.
''')
    entries = []
    for path in sorted(args.output.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            entries.append(dict(path=str(path.relative_to(args.output)), bytes=path.stat().st_size, sha256=digest))
    (args.output/'SHA256.json').write_text(json.dumps(entries, indent=2)+'\n')
    total_bytes = sum(entry['bytes'] for entry in entries) + (args.output/'SHA256.json').stat().st_size
    print(total_bytes, 'bytes in', len(entries)+1, 'files')


if __name__ == '__main__':
    main()
