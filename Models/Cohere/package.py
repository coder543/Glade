"""Package a portable ANE runtime bundle, excluding CPU/reference sidecars."""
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
    a = p.parse_args()
    metadata = json.loads((a.source/'metadata.json').read_text())
    decoder = json.loads((a.source/'decoder-graph.json').read_text())
    assert metadata['format'] == 'cohere-transcribe-coreai-v1'
    assert decoder['cache_buckets'][-1] == metadata['decoder_max_positions'] == 1024
    assert decoder['cache_layout'] == 'time_contiguous'
    assert 'Apache License' in a.license.read_text() and 'Version 2.0' in a.license.read_text()
    files = ['metadata.json', 'decoder-graph.json', 'embeddings.json', 'embeddings.f32',
             'vocabulary.json', 'prompts.json', 'mel-filter.f32', 'window.f32']
    models = ['subsampling', 'decoder_cross', 'decoder_step']
    models += [f'encoder_{i}' for i in range(len(metadata['stage_boundaries'])-1)]
    for model in models:
        root = (a.source/(model+'.aimodel')).resolve(strict=True)
        files += [str(Path(model+'.aimodel')/f.relative_to(root)) for f in root.rglob('*') if f.is_file()]
    assert all((a.source/f).is_file() and (a.source/f).stat().st_size for f in files)
    a.output.mkdir(parents=True, exist_ok=False)
    for name in files:
        target = a.output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a.source/name, target)
    shutil.copy2(a.license, a.output/'LICENSE')
    (a.output/'NOTICE').write_text(
        f"Core AI conversion of {metadata['repository']}\n"
        f"Upstream revision: {metadata['revision']}\n"
        "Upstream and converted weights: Apache License 2.0.\n"
        "Changes: channels-first encoder, complete Fourier relative-position formulation,\n"
        "W8A16 quantization with selected FP16 projections, cached batched decoder,\n"
        "shared static input shapes. Requires the model-specific host frontend/runtime.\n")
    entries = []
    for path in sorted(a.output.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            entries.append(dict(path=str(path.relative_to(a.output)), bytes=path.stat().st_size, sha256=digest))
    (a.output/'SHA256.json').write_text(json.dumps(entries, indent=2)+'\n')
    print(sum(e['bytes'] for e in entries), 'bytes in', len(entries)+1, 'files')


if __name__ == '__main__':
    main()
