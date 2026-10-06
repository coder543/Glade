"""Run a deterministic public-backend control on an installed benchmark app."""
import argparse
import json
from pathlib import Path
import subprocess
import uuid

from run_device import APP, WATCH_APP, RecordingStarted, trace_device_identifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--platform', choices=['iphone', 'watch'], default='watch')
    parser.add_argument('--asset', required=True, help='Relative to the app Documents directory')
    parser.add_argument('--group-asset', action='store_true', help='Resolve --asset in the benchmark app group')
    parser.add_argument('--compute', choices=['default', 'cpu', 'neuralEngine'], required=True)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--fixtures', help='Real-model fixture directory relative to Documents')
    parser.add_argument('--skip-plan', action='store_true', help='Avoid a second model load for a compute-plan query')
    parser.add_argument('--coreml-strategy', choices=['default','fastPrediction'], default='fastPrediction')
    parser.add_argument('--fresh-copy', action='store_true', help='Load from a unique temporary model path without clearing existing caches')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--trace-seconds', type=int, default=240,
                        help='Positive trace duration in seconds, including model preparation (default: 240)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.trace_seconds <= 0:
        parser.error('--trace-seconds must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    app = WATCH_APP if args.platform == 'watch' else APP
    remote = 'compute-probe-' + uuid.uuid4().hex + '.json'
    arguments = ['--run-benchmark', '--probe-asset', args.asset,
                 '--probe-compute-unit', args.compute, '--probe-iterations', str(args.iterations),
                 '--output', remote, '--exit-after-run']
    arguments += ['--probe-coreml-strategy', args.coreml_strategy]
    if args.group_asset:
        arguments += ['--probe-group-asset']
    if args.fresh_copy:
        arguments += ['--probe-fresh-copy']
    if args.fixtures:
        arguments += ['--probe-fixtures', args.fixtures]
    if args.skip_plan:
        arguments += ['--probe-skip-plan']
    notification = RecordingStarted() if args.trace else None
    if args.trace:
        options = args.output / 'trace-options.json'
        options.write_text(json.dumps({'os_signpost': {
            'dynamicTracingEnabledSubsystems': ['STTCoreAI'],
            'recordAllProcessesInSingleProcessMode': False}}))
        command = ['xcrun', 'xctrace', 'record', '--device', trace_device_identifier(args.device),
                   '--template', 'Logging', '--instrument', 'Neural Engine',
                   '--instrument', 'os_signpost', '--recording-options', str(options),
                   '--output', str(args.output / 'control.trace'), '--time-limit', f'{args.trace_seconds}s',
                   '--notify-tracing-started', notification.name, '--target-stdout', '-',
                   '--launch', '--', app, *arguments]
    else:
        command = ['xcrun', 'devicectl', 'device', 'process', 'launch', '--device', args.device,
                   '--terminate-existing', '--console', app, *arguments]
    (args.output / 'invocation.json').write_text(json.dumps(command, indent=2) + '\n')
    target = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    overlap_notice = False
    try:
        with (args.output / 'console.log').open('w') as log:
            for line in target.stdout:
                log.write(line)
                log.flush()
                if line.startswith('Timeline modification failed -- dylibs overlap') or line.startswith('    0x'):
                    if not overlap_notice:
                        print('Instruments symbol-overlap diagnostics retained in console.log', flush=True)
                        overlap_notice = True
                else:
                    print(line.rstrip()[:400], flush=True)
                if notification and line.startswith('Starting recording'):
                    seconds = notification.wait(target, args.output / 'console.log')
                    notification.close()
                    notification = None
                    (args.output / 'trace-start.json').write_text(json.dumps({'seconds': seconds}) + '\n')
        target.wait()
    finally:
        if notification:
            notification.close()
        if target.poll() is None:
            target.terminate()
            try:
                target.wait(timeout=20)
            except subprocess.TimeoutExpired:
                target.kill()
                target.wait()
    with (args.output / 'transfer.log').open('w') as log:
        copied = subprocess.run(['xcrun', 'devicectl', 'device', 'copy', 'from', '--device', args.device,
            '--domain-type', 'appDataContainer', '--domain-identifier', app,
            '--source', 'Documents/' + remote, '--destination', str(args.output/'result.json')],
            stdout=log, stderr=subprocess.STDOUT)
    if target.returncode or copied.returncode:
        raise RuntimeError('Control did not complete; see console and transfer logs')
    result = json.loads((args.output / 'result.json').read_text())
    if not result['complete'] or not result['success']:
        raise RuntimeError('Control reported a failure')
    print('Result:', args.output / 'result.json')


if __name__ == '__main__':
    main()
