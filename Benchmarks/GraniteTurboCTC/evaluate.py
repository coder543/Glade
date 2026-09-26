"""Explicit, sequential accuracy check on intact clips from a pinned manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Benchmarks' / 'Granite'))
from evaluate import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--backend', choices=['coreai', 'cpp', 'reference'], required=True)
    p.add_argument('--executable', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for entry in manifest['entries']:
        audio = args.manifest.parent / entry['audio']
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == entry['sha256']
        output = args.output / (entry['id'] + '.json')
        plan = args.output / (entry['id'] + '.chunks.txt')
        import soundfile as sf
        info = sf.info(audio)
        assert info.samplerate == 16000 and info.channels == 1
        plan.write_text(f'0 {info.frames}\n')
        if args.backend == 'coreai':
            command = [sys.executable, str(ROOT/'Benchmarks/Granite/run_clean.py'), str(args.executable.resolve()),
                '--model', str(args.model), '--audio', str(audio), '--runs', '1', '--output', str(output)]
        elif args.backend == 'cpp':
            command = [str(args.executable.resolve()), str(args.model), str(audio), str(plan), str(output)]
        else:
            command = [sys.executable, str(ROOT/'Models/GraniteTurboCTC/reference.py'),
                '--checkpoint', str(args.model), '--audio', str(audio), '--chunks', str(plan), '--output', str(output)]
        with output.with_suffix('.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if args.backend == 'cpp':
            runs = [json.loads(line) for line in output.read_text().splitlines()]
        else:
            result = json.loads(output.read_text())
            runs = result.get('runs', [result])
            if args.backend == 'coreai':
                assert len(result['chunks']) == 1 and result['chunks'][0]['sample_count'] == info.frames
        assert len({run['text'] for run in runs}) == 1
        record = dict(id=entry['id'], reference=entry['text'], text=runs[0]['text'], audio_seconds=entry['seconds'])
        if 'inference_seconds' in runs[0]:
            record['median_seconds'] = statistics.median(run['inference_seconds'] for run in runs)
        records.append(record)
        print(entry['id'], flush=True)
    report = dict(backend=args.backend, model=str(args.model), dataset=manifest, accuracy=score(records),
        recordings=records, scope='Twelve intact English LibriSpeech clips; limited smoke evaluation, not a general ASR score')
    (args.output/'evaluation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['accuracy'], flush=True)


if __name__ == '__main__':
    main()
