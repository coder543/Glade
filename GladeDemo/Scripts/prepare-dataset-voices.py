#!/usr/bin/env python3
"""Extract two CC-BY-4.0 example utterances from the official LibriSpeech corpus."""
import hashlib
import json
import os
import sys
from pathlib import Path
import tarfile
import urllib.request

root = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    'GLADE_DEMO_VOICES', Path(__file__).resolve().parent.parent / 'DatasetVoices'))
root.mkdir(parents=True, exist_ok=True)
source = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
selected = []
with urllib.request.urlopen(source, timeout=60) as response:
    with tarfile.open(fileobj=response, mode='r|gz') as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            name = Path(entry.name).name
            if name in ['LICENSE.TXT', 'SPEAKERS.TXT', 'README.TXT']:
                (root / name).write_bytes(archive.extractfile(entry).read())
            elif name.endswith('.flac'):
                speaker = name.split('-')[0]
                if any(x['speaker'] == speaker for x in selected):
                    continue
                raw = archive.extractfile(entry).read()
                if raw[:4] != b'fLaC':
                    continue
                packed = int.from_bytes(raw[18:26], 'big')
                rate = packed >> 44
                duration = (packed & ((1 << 36)-1)) / rate
                if not 9 <= duration <= 16:
                    continue
                target = root / name
                target.write_bytes(raw)
                selected.append({'speaker': speaker, 'utterance': target.stem,
                    'archivePath': entry.name, 'seconds': duration,
                    'sha256': hashlib.sha256(raw).hexdigest(), 'source': source})
                print('Selected', name, round(duration, 2), 'seconds', flush=True)
                if len(selected) == 2:
                    break
(root / 'provenance.json').write_text(json.dumps(selected, indent=2)+'\n')
assert len(selected) == 2
print(f'Example samples saved in {root}.', flush=True)
