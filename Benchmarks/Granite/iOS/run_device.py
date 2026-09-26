"""Explicit physical-device Granite benchmark; app and inputs must be installed.

Runs one app process, retrieves its report, optionally records Instruments, and
compares every segment/token against a saved Mac benchmark. No model downloads,
simulators, XCTest targets, private runtime APIs, or Lexeme data access.
"""
import argparse
import json
from pathlib import Path
import re
import signal
import subprocess
import uuid

APP = 'zeropascals.GraniteBenchmark'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', required=True)
    p.add_argument('--model', default='granite-w8a16', help='Relative to app Documents')
    p.add_argument('--native', action='store_true', help='Benchmark Lexeme transcribe.cpp; --model is a GGUF file')
    p.add_argument('--audio', required=True, help='Relative to app Documents')
    p.add_argument('--warmup', default='jfk_rice_16k_20s.wav')
    p.add_argument('--vad', help='Optional CPU Silero directory, relative to Documents')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--settle', type=float, default=0, help='Diagnostic wait after preparation, excluded from timing')
    p.add_argument('--prepare-only', action='store_true', help='Diagnostic load/memory probe; no inference')
    p.add_argument('--two-pass', action='store_true', help='Recording-wide acoustic then editor pass; needs --runs 1 and --vad')
    shapes = p.add_mutually_exclusive_group()
    shapes.add_argument('--active-shapes', action='store_true', help='Retain only the selected shape per network stage (current iOS default)')
    shapes.add_argument('--all-shapes', action='store_true', help='Diagnostic control retaining every shape')
    p.add_argument('--verify-bundle', action='store_true')
    p.add_argument('--reference', type=Path, help='Mac JSON with runs[].segments and token_ids')
    p.add_argument('--output', type=Path, required=True, help='New directory for logs and reports')
    p.add_argument('--trace', type=Path, help='New local .trace path; trace timing is diagnostic')
    p.add_argument('--trace-all-processes', action='store_true',
        help='Device-wide trace when xctrace cannot resolve the remote app PID; filter by app during analysis')
    args = p.parse_args()
    assert args.runs > 0
    if args.native and (args.verify_bundle or args.two_pass):
        p.error('--native cannot use --verify-bundle or --two-pass')
    if args.two_pass and (args.runs != 1 or not args.vad or args.trace or args.prepare_only):
        p.error('--two-pass needs --runs 1 and --vad, without --trace or --prepare-only')
    assert not args.trace or (args.trace.suffix == '.trace' and not args.trace.exists())
    args.output.mkdir(parents=True, exist_ok=False)
    remote = f'benchmark-{uuid.uuid4().hex}.json'
    command = ['xcrun', 'devicectl', 'device', 'process', 'launch', '--device', args.device,
               '--terminate-existing', '--console', '--environment-variables', '{"STTCOREAI_BENCHMARK":"1"}',
               APP, '--', '--run-granite-benchmark', '--model', args.model, '--audio', args.audio,
               '--warmup', args.warmup, '--runs', str(args.runs), '--output', remote, '--exit-after-run']
    if args.vad:
        command += ['--vad', args.vad]
    if args.native:
        command += ['--native']
    if args.verify_bundle:
        command += ['--verify-bundle']
    if args.settle:
        command += ['--settle', str(args.settle)]
    if args.prepare_only:
        command += ['--prepare-only']
    if args.two_pass:
        command += ['--two-pass']
    if args.active_shapes:
        command += ['--active-shapes']
    if args.all_shapes:
        command += ['--all-shapes']
    if args.trace:
        command += ['--trace-delay', '45']
    (args.output/'invocation.json').write_text(json.dumps(dict(command=command, remote_report=remote), indent=2)+'\n')
    tracer = None
    target = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        with (args.output/'console.log').open('w') as log, (args.output/'trace.log').open('w') as trace_log:
            for line in target.stdout:
                log.write(line); log.flush()
                if line.startswith(('Prepared ', 'Retrying ', 'Run ', 'Two-pass:', 'Verified ', 'Idle timer', 'Scene phase:', 'Granite benchmark failed')):
                    print(line.strip()[:240], flush=True)
                match = re.fullmatch(r'Trace ready pid (\d+)', line.strip())
                if match and args.trace:
                    assert tracer is None
                    options = args.output/'trace-options.json'
                    options.write_text(json.dumps({'os_signpost': {
                        'dynamicTracingEnabledSubsystems': ['Lexeme.GraniteCoreAI', 'STTCoreAI'],
                        'recordAllProcessesInSingleProcessMode': False}}))
                    target_options = ['--all-processes'] if args.trace_all_processes else ['--attach', match[1]]
                    tracer = subprocess.Popen(['xcrun', 'xctrace', 'record', '--device', args.device,
                        '--template', 'Core AI', '--instrument', 'Neural Engine', '--instrument', 'Metal Performance Overview',
                        '--instrument', 'os_signpost', '--recording-options', str(options), *target_options,
                        '--output', str(args.trace), '--time-limit', '180s'], stdout=trace_log, stderr=subprocess.STDOUT)
            target.wait()
            if tracer:
                if args.trace_all_processes and tracer.poll() is None:
                    tracer.send_signal(signal.SIGINT)
                tracer.wait(timeout=210)
    finally:
        # devicectl --console forwards this signal to the benchmark app.
        for child in [target, tracer]:
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
    copied = {}
    with (args.output/'transfer.log').open('w') as log:
        for suffix in ['', '.error.json', '.progress.json', '.preparation.json', '.stages.json']:
            name = 'result.json'+suffix
            copy = subprocess.run(['xcrun', 'devicectl', 'device', 'copy', 'from', '--device', args.device,
                '--domain-type', 'appDataContainer', '--domain-identifier', APP,
                '--source', 'Documents/'+remote+suffix, '--destination', str(args.output/name)],
                stdout=log, stderr=subprocess.STDOUT)
            copied[name] = copy.returncode == 0
    (args.output/'status.json').write_text(json.dumps(dict(app_launch_exit=target.returncode,
        trace_exit=tracer.returncode if tracer else None, trace=str(args.trace) if args.trace else None,
        retrieved=copied), indent=2)+'\n')
    assert target.returncode == 0 and copied['result.json'], 'app did not complete; see console/error/progress'
    report = json.loads((args.output/'result.json').read_text())
    if args.prepare_only:
        assert report['complete'] and report['prepare_only']
        print(json.dumps(report), flush=True)
        return
    assert report['complete'] and len(report['runs']) == args.runs
    interrupted = [i+1 for i, run in enumerate(report['runs'])
                   if not run.get('lifecycle', {}).get('uninterrupted_foreground', False)]
    if interrupted:
        print('Foreground continuity not confirmed; exclude these runs from clean timings:', interrupted, flush=True)
    if args.reference:
        source = json.loads(args.reference.read_text())
        reference = source['runs'][0]
        if 'segments' not in reference and 'chunks' in source:
            assert len(source['chunks']) == len(reference['token_ids'])
            reference['segments'] = [dict(start_sample=chunk['start_sample'],
                end_sample=chunk['start_sample']+chunk['sample_count'], token_ids=tokens, draft='')
                for chunk, tokens in zip(source['chunks'], reference['token_ids'])]
            reference['consumed_samples'] = sum(c['sample_count'] for c in source['chunks'])
        def signature(run):
            return [(s['start_sample'], s['end_sample'], s['token_ids']) for s in run['segments']]
        matches = [dict(run=i+1, tokens_and_boundaries_match=signature(run) == signature(reference),
                        samples_match=run['consumed_samples'] == reference['consumed_samples'],
                        drafts_match=[s['draft'] for s in run['segments']] == [s['draft'] for s in reference['segments']],
                        text_matches=run['text'] == reference['text']) for i, run in enumerate(report['runs'])]
        (args.output/'comparison.json').write_text(json.dumps(dict(reference=str(args.reference), runs=matches), indent=2)+'\n')
        print(json.dumps(matches), flush=True)
    if args.trace:
        assert tracer and tracer.returncode == 0 and args.trace.exists(), 'trace failed; see trace.log'
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
