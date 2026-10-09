"""Sequential native Swift short-output sweep with real streams and bounded KV."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--binary', type=Path, default=Path('.build/release/moss-tts-bench'))
    parser.add_argument('--texts', type=Path, default=Path('Benchmarks/MOSS/short-texts.json'))
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    parser.add_argument('--stop-above-gib', type=float, default=10.5)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in args.batch_sizes:
        output = args.output/f'batch-{batch}'
        if (output/'result.json').exists():
            raise RuntimeError(f'Result already exists: {output}')
        command = [str(args.binary), '--model', str(args.root/'mlx-q4-control'), '--codec', str(args.root/'coreai-codec'),
                   '--voice-file', str(args.root/'private-voices/Heart.wav'), '--voice-encoder', str(args.root/'voice-encoder'),
                   '--voice-cache', str(args.root/'voice-cache'), '--texts-json', str(args.texts), '--batch-size', str(batch),
                   '--target-seconds', '15', '--max-tokens', '320', '--max-kv-gib', '3', '--gpu-cache-mib', '128',
                   '--output', str(output)]
        print('Starting', batch, 'lanes', flush=True)
        with (args.output/f'batch-{batch}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((output/'result.json').read_text())
        row = {key: result[key] for key in ['audio_seconds','synthesis_seconds','rtfx','first_audio_seconds','peak_memory','decode']}
        row.update(requested_batch=batch, maximum_actual_batch=max(x['lanes'] for x in result['batches']),
                   prefill_admission_seconds=sum(x['seconds'] for x in result['batches']),
                   codec_seconds=sum(x['codecSeconds'] for x in result['units']),
                   generated_positions=sum(x['generatedPositions'] for x in result['units']),
                   units=len(result['units']))
        rows.append(row)
        (args.output/'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
        peak = row['peak_memory']['accounted_footprint_bytes']/1024**3
        print(f"{batch} requested/{row['maximum_actual_batch']} actual lanes: {row['rtfx']:.3f}x, {row['synthesis_seconds']:.2f}s, peak {peak:.2f} GiB", flush=True)
        if peak > args.stop_above_gib:
            print('Stopping before increasing the batch further: measured memory threshold reached.', flush=True)
            break


if __name__ == '__main__':
    main()
