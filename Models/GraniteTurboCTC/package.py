"""Package only runtime files and attribution."""
import argparse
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
    assert metadata['repository'] == 'ibm-granite/granite-speech-5.0-470m-turboctc'
    assert metadata['languages'] == ['en', 'fr', 'de', 'es', 'pt', 'it', 'ja']
    assert metadata['text_decoder'] == 'sentencepiece-bytefallback'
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
language: [en, fr, de, es, pt, it, ja]
base_model: {metadata['repository']}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
---

# Granite Speech 5.0 470M TurboCTC for Glade

Converted model assets and runtime configuration for Glade.

Glade conversion of IBM's multilingual CTC speech recognizer, with native punctuation
and capitalization. It supports English, French, German, Spanish, Portuguese,
Italian and Japanese. Converted from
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
the OS/device. Download one Hugging Face snapshot and verify its Hub-provided checksums.
''')
    payload = [p for p in args.output.rglob("*") if p.is_file()]
    print(sum(p.stat().st_size for p in payload), "bytes in", len(payload), "files")


if __name__ == '__main__':
    main()
