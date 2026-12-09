"""Explicit physical-device STT benchmark; app and inputs must be installed.

Runs one app process, retrieves its report, optionally records Instruments, and
compares every segment/token against a saved Mac benchmark. No model downloads,
simulators, XCTest targets, private runtime APIs, or Lexeme data access.
"""
import argparse
import ctypes
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET

APP = 'zeropascals.GladeBenchmark'
WATCH_APP = 'zeropascals.GladeBenchmark.watch'


class RecordingStarted:
    """Public Darwin notification emitted by xctrace when recording starts."""
    def __init__(self):
        self.name = 'org.glade.trace-started.'+uuid.uuid4().hex
        self.library = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
        self.token = ctypes.c_int()
        self.library.notify_register_check.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        self.library.notify_check.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.library.notify_cancel.argtypes = [ctypes.c_int]
        if self.library.notify_register_check(self.name.encode(), ctypes.byref(self.token)) != 0:
            raise RuntimeError('Cannot register for Instruments recording-start notification')
        self.changed()  # Registration starts in the changed state; clear it before launch.

    def changed(self):
        value = ctypes.c_int()
        if self.library.notify_check(self.token, ctypes.byref(value)) != 0:
            raise RuntimeError('Cannot read Instruments recording-start notification')
        return bool(value.value)

    def wait(self, tracer, log):
        start = time.monotonic()
        while time.monotonic()-start < 60:
            if self.changed():
                return time.monotonic()-start
            if tracer.poll() is not None or 'Device got disconnected' in log.read_text():
                raise RuntimeError('Instruments ended before its recording-start notification was confirmed')
            time.sleep(0.05)
        raise RuntimeError('Instruments did not emit its recording-start notification')

    def close(self):
        self.library.notify_cancel(self.token)


def trace_device_identifier(device):
    """Instruments needs the hardware UDID, not CoreDevice's service UUID."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix='stt-trace-device-') as temporary:
        output = Path(temporary)/'details.json'
        result = subprocess.run(['xcrun','devicectl','device','info','details','--device',device,
            '--json-output',str(output),'--timeout','20'],capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError('Cannot resolve Instruments hardware UDID: '+result.stderr.strip())
        details = json.loads(output.read_text())
        udid = details.get('result',{}).get('hardwareProperties',{}).get('udid')
        if not udid:
            raise RuntimeError('CoreDevice did not report a hardware UDID for Instruments')
        return udid


def device_trace_command(device, template, options, output, notification, app_arguments, app_identifier=APP):
    """Instruments owns the launch, avoiding its broken remote attach lookup."""
    return ['xcrun', 'xctrace', 'record', '--device', trace_device_identifier(device),
            '--template', template,
            *(['--instrument', 'Neural Engine', '--instrument', 'Metal Performance Overview',
               '--instrument', 'GPU'] if template == 'Logging' else []),
            '--instrument', 'os_signpost', '--recording-options', str(options),
            '--output', str(output), '--time-limit', '180s', '--notify-tracing-started', notification,
            '--target-stdout', '-', '--env', 'STTCOREAI_BENCHMARK=1',
            '--launch', '--', app_identifier, *app_arguments]


def nemotron_expected_calls(timings, dual):
    if dual:
        return {'Nemotron encoder': len(timings['quality_encoder']),
                'Nemotron preview encoder': len(timings['preview_encoder']),
                'Nemotron subsampling': sum(len(timings[mode+'_subsampling']) for mode in ('quality', 'preview'))}
    return {f'Nemotron {stage}': len(timings[stage]) for stage in ('encoder', 'subsampling')}


def parakeet_expected_calls(metadata, segments):
    boundaries = metadata.get('encoder_stage_boundaries')
    names = [f'encoder_{i}' for i in range(len(boundaries)-1)] if boundaries else ['encoder']
    expected = {name: segments for name in names}
    if not metadata.get('fused_subsampling', False):
        expected['subsampling'] = segments
    return expected


def qwen_expected_call_groups(metadata, timings):
    """Shared block graphs use one physical entry for prefill and one-lane decode.

    The runtime records logical phase timings; validate their combined count
    against the declared context entries, including a possible cache expansion.
    """
    groups = {}
    contexts = metadata.get('decoder_context_buckets') or [metadata['context_capacity']]
    for stage, times in timings.items():
        if '/' not in stage:
            continue
        asset, operation = stage.split('/', 1)
        if metadata.get('text_block_size') and asset.startswith('text_') and operation in ('prefill', 'decode'):
            entries = tuple(f'{asset} context_{context}' for context in contexts)
        else:
            entries = (stage.replace('/', ' '),)
        groups[entries] = groups.get(entries, 0) + len(times)
    return groups


def validate_qwen_calls(metadata, timings, observed):
    groups = qwen_expected_call_groups(metadata, timings)
    allowed = {entry for entries in groups for entry in entries}
    assert set(observed) <= allowed, f'unexpected Qwen graph calls: {set(observed) - allowed}'
    for entries, count in groups.items():
        actual = sum(observed.get(entry, {}).get('calls', 0) for entry in entries)
        assert actual == count, f'trace lost Qwen graph calls for {entries}: expected {count}, got {actual}'


def segment_reference(source):
    """Normalize benchmark runs and checkpoint chunk oracles for comparison."""
    reference = dict(source['runs'][0] if 'runs' in source else source)
    if 'segments' in reference:
        return reference
    boundaries = source['chunks']
    if boundaries and isinstance(boundaries[0], int):
        start = 0
        boundaries = []
        for count in source['chunks']:
            boundaries.append(dict(start_sample=start, sample_count=count))
            start += count
    tokens = reference.get('token_ids')
    if tokens is None:
        tokens = [chunk['token_ids'] for chunk in boundaries]
    assert len(boundaries) == len(tokens), 'reference chunk/token counts disagree'
    reference['segments'] = [dict(start_sample=chunk['start_sample'],
        end_sample=chunk['start_sample']+chunk['sample_count'], token_ids=ids,
        draft=chunk.get('draft', ''))
        for chunk, ids in zip(boundaries, tokens)]
    reference['consumed_samples'] = sum(chunk['sample_count'] for chunk in boundaries)
    return reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', required=True)
    p.add_argument('--platform', choices=['iphone','watch'], default='iphone')
    p.add_argument('--app-identifier', help='Installed harness bundle identifier, when using a different signing profile')
    p.add_argument('--model', required=True, help='Relative to app Documents')
    p.add_argument('--group-model', action='store_true', help='Resolve --model in the benchmark app group')
    p.add_argument('--coreml-strategy', choices=['default','fastPrediction'], default='fastPrediction')
    p.add_argument('--prepare-reload', action='store_true', help='Measure a second Core ML preparation after releasing all model handles')
    p.add_argument('--fresh-coreml-source', action='store_true', help='Prepare a temporary unique-path copy; preserve installed sources and caches')
    p.add_argument('--decoding', choices=['tdt','ctc'], help='Parakeet hybrid decoding head')
    p.add_argument('--cpu-only', action='store_true', help='CPU-only control for Parakeet hybrid or experimental Core ML bundles')
    p.add_argument('--coreml-hybrid', help='Experimental Core ML graph directory, relative to Documents')
    p.add_argument('--coreml-concurrency', type=int, choices=range(1,5),
        help='Bounded concurrent async Core ML acoustic requests (default: 1)')
    p.add_argument('--dual-preview', action='store_true', help='Nemotron six 160ms previews per 1.12s quality update')
    p.add_argument('--native', action='store_true', help='Benchmark Lexeme transcribe.cpp; --model is a GGUF file')
    p.add_argument('--audio', required=True, help='Relative to app Documents')
    alignment = p.add_mutually_exclusive_group()
    alignment.add_argument('--text', help='Qwen supplied transcript, relative to Documents')
    alignment.add_argument('--segments', help='Qwen contiguous alignment plan JSON, relative to Documents')
    p.add_argument('--language', default='en', help='Alignment language code')
    p.add_argument('--warmup', default='jfk_rice_16k_20s.wav')
    p.add_argument('--vad', help='Optional CPU Silero directory, relative to Documents')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--settle', type=float, default=0, help='Diagnostic wait after preparation, excluded from timing')
    p.add_argument('--preparation-timeout', type=float,
        help='Reject and terminate the run if model preparation exceeds this many seconds')
    p.add_argument('--prepare-only', action='store_true', help='Diagnostic load/memory probe; no inference')
    p.add_argument('--two-pass', action='store_true', help='Recording-wide acoustic then editor pass; needs --runs 1 and --vad')
    shapes = p.add_mutually_exclusive_group()
    shapes.add_argument('--active-shapes', action='store_true', help='Retain only the selected shape per network stage (current iOS default)')
    shapes.add_argument('--all-shapes', action='store_true', help='Diagnostic control retaining every shape')
    p.add_argument('--verify-bundle', action='store_true')
    p.add_argument('--qwen-decoder', choices=['ane','gpu'], help='Diagnostic Qwen decoder placement')
    p.add_argument('--verification-manifest', help='Relative Documents manifest for read-only shared models')
    p.add_argument('--invalidate-asset-cache', help='Explicit diagnostic: invalidate only this .aimodel basename before preparation')
    p.add_argument('--respecialize', action='store_true', help='Clear cached specializations for all .aimodel assets in the bundle before preparation')
    p.add_argument('--batch-size', type=int, help='Override decoder batch size for Cohere benchmarks')
    p.add_argument('--reference', type=Path, help='Mac/source JSON with segment tokens, streaming tokens or diarization hashes')
    p.add_argument('--reference-probabilities', type=Path,
        help='Diarization reference probabilities as little-endian float32, matching the complete benchmark audio')
    p.add_argument('--output', type=Path, required=True, help='New directory for logs and reports')
    p.add_argument('--trace', type=Path, help='New local .trace path; trace timing is diagnostic')
    p.add_argument('--trace-all-processes', action='store_true', help=argparse.SUPPRESS)  # Old callers are still app-scoped.
    p.add_argument('--trace-template', default='Logging',
        help='Instruments template name or path; placement requires Neural Engine, GPU and runtime signposts')
    args = p.parse_args()
    app_identifier = args.app_identifier or (WATCH_APP if args.platform == 'watch' else APP)
    assert args.runs > 0
    if args.trace and args.prepare_only:
        p.error('--trace requires an inference run; preparation is captured separately')
    if args.coreml_hybrid and args.trace and args.platform == 'watch':
        p.error('Use run_compute_probe.py for Watch Core ML tracing; its hardware interval table omits predictions')
    # Self-contained experimental Parakeet Core ML bundles select their backend
    # from metadata.json. The app validates concurrency after reading metadata.
    if args.preparation_timeout is not None and args.preparation_timeout <= 0:
        p.error('--preparation-timeout must be positive')
    if args.native and (args.verify_bundle or args.two_pass):
        p.error('--native cannot use --verify-bundle or --two-pass')
    if args.invalidate_asset_cache and (args.native or '/' in args.invalidate_asset_cache or not args.invalidate_asset_cache.endswith('.aimodel')):
        p.error('--invalidate-asset-cache needs a Core AI .aimodel basename')
    if args.two_pass and (args.runs != 1 or not args.vad or args.trace or args.prepare_only):
        p.error('--two-pass needs --runs 1 and --vad, without --trace or --prepare-only')
    assert not args.trace or (args.trace.suffix == '.trace' and not args.trace.exists())
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"=== Model: {args.model}  audio: {args.audio}  runs: {args.runs}  "
          f"device: {args.device} ===", flush=True)
    remote = f'benchmark-{uuid.uuid4().hex}.json'
    command = ['xcrun', 'devicectl', 'device', 'process', 'launch', '--device', args.device,
               '--terminate-existing', '--console', '--environment-variables', '{"STTCOREAI_BENCHMARK":"1"}',
               app_identifier, '--', '--run-benchmark', '--group-model' if args.group_model else '--model', args.model, '--audio', args.audio,
               '--warmup', args.warmup, '--runs', str(args.runs), '--output', remote, '--exit-after-run']
    command += ['--coreml-strategy', args.coreml_strategy]
    if args.prepare_reload:
        command += ['--prepare-reload']
    if args.fresh_coreml_source:
        command += ['--fresh-coreml-source']
    if args.vad:
        command += ['--vad', args.vad]
    if args.decoding:
        command += ['--decoding', args.decoding]
    if args.cpu_only:
        command += ['--cpu-only']
    if args.coreml_hybrid:
        command += ['--coreml-hybrid', args.coreml_hybrid]
    if args.coreml_concurrency is not None:
        command += ['--coreml-concurrency', str(args.coreml_concurrency)]
    if args.text or args.segments:
        command += ['--text', args.text] if args.text else ['--segments', args.segments]
        command += ['--language', args.language]
    if args.dual_preview:
        command += ['--dual-preview']
    if args.native:
        command += ['--native']
    if args.verify_bundle:
        command += ['--verify-bundle']
    if args.qwen_decoder:
        command += ['--qwen-decoder',args.qwen_decoder]
    if args.verification_manifest:
        if not args.verify_bundle: p.error('--verification-manifest requires --verify-bundle')
        command += ['--verification-manifest',args.verification_manifest]
    if args.invalidate_asset_cache:
        command += ['--invalidate-asset-cache', args.invalidate_asset_cache]
    if args.respecialize:
        command += ['--respecialize']
    if args.batch_size is not None:
        command += ['--batch-size', str(args.batch_size)]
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
    notification = None
    if args.trace:
        # Complete potentially long first specialization without filling a
        # hardware trace. The traced relaunch loads the same model cache.
        preflight = [sys.executable, str(Path(__file__).resolve()), '--prepare-only',
                     '--output', str(args.output/'preflight')]
        for name in ['device','platform','app_identifier','model','verification_manifest','qwen_decoder','decoding','audio','warmup','vad','text','segments','language','preparation_timeout','coreml_hybrid','coreml_concurrency','coreml_strategy']:
            value = getattr(args,name)
            if value is not None: preflight += ['--'+name.replace('_','-'),str(value)]
        for name in ['dual_preview','native','verify_bundle','active_shapes','all_shapes','cpu_only','group_model']:
            if getattr(args,name): preflight += ['--'+name.replace('_','-')]
        if args.invalidate_asset_cache:
            preflight += ['--invalidate-asset-cache',args.invalidate_asset_cache]
            # Do not invalidate a second time during the traced launch.
            i = command.index('--invalidate-asset-cache'); del command[i:i+2]
        subprocess.run(preflight,check=True)
        options = args.output/'trace-options.json'
        options.write_text(json.dumps({'os_signpost': {
            'dynamicTracingEnabledSubsystems': ['Glade.STTCoreAI','Glade'],
            'recordAllProcessesInSingleProcessMode': False}}))
        notification = RecordingStarted()
        command = device_trace_command(args.device,args.trace_template,options,args.trace,
            notification.name,command[command.index(app_identifier)+2:],app_identifier)
    (args.output/'invocation.json').write_text(json.dumps(dict(command=command, remote_report=remote), indent=2)+'\n')
    tracer = None
    target = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if args.trace: tracer = target
    preparation_timer = None
    preparation_timed_out = threading.Event()
    def stop_preparation():
        preparation_timed_out.set()
        if target.poll() is None:
            target.terminate()  # devicectl forwards termination to the app.
    try:
        with (args.output/'console.log').open('w') as log, (args.output/'trace.log').open('w') as trace_log:
            for line in target.stdout:
                log.write(line); log.flush()
                heartbeat = re.match(r'^Preparing .* — (\d+) s elapsed;', line)
                if heartbeat and args.preparation_timeout is not None and preparation_timer is None:
                    remaining = max(0, args.preparation_timeout - int(heartbeat[1]))
                    preparation_timer = threading.Timer(remaining, stop_preparation)
                    preparation_timer.daemon = True
                    preparation_timer.start()
                if line.startswith('Prepared model in ') and args.preparation_timeout is not None:
                    if preparation_timer:
                        preparation_timer.cancel()
                    if float(line.split()[3]) > args.preparation_timeout:
                        stop_preparation()
                if line.startswith(('Preparing ', 'Prepared ', 'Retrying ', 'Run ', 'Warmup ', 'Two-pass:',
                                    'Verifying ', 'Verified ', 'Preparation memory', 'Idle timer',
                                    'Watch benchmark requires', 'Scene phase:', 'STT benchmark failed')):
                    print(line.strip()[:240], flush=True)
                if args.trace:
                    trace_log.write(line); trace_log.flush()
                    print(line.strip()[:240],flush=True)
                if notification and line.startswith('Starting recording'):
                    ready_seconds = notification.wait(target,args.output/'trace.log')
                    notification.close(); notification = None
                    (args.output/'trace-start.json').write_text(json.dumps(dict(
                        ready_seconds=ready_seconds,capture='launched',
                        synchronization='Instruments launches the app as part of recording; Darwin recording-start notification confirmed'),indent=2)+'\n')
            target.wait()
            if tracer:
                if tracer.poll() is None:
                    tracer.send_signal(signal.SIGINT)
                tracer.wait(timeout=210)
    finally:
        if notification: notification.close()
        if preparation_timer:
            preparation_timer.cancel()
        # devicectl --console forwards this signal to the benchmark app.
        for child in set([target, tracer]):
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
    copied = {}
    with (args.output/'transfer.log').open('w') as log:
        for suffix in ['', '.error.json', '.progress.json', '.preparation.json', '.stages.json', '.probabilities.f32']:
            name = 'result.json'+suffix
            copy = subprocess.run(['xcrun', 'devicectl', 'device', 'copy', 'from', '--device', args.device,
                '--domain-type', 'appDataContainer', '--domain-identifier', app_identifier,
                '--source', 'Documents/'+remote+suffix, '--destination', str(args.output/name)],
                stdout=log, stderr=subprocess.STDOUT)
            copied[name] = copy.returncode == 0
    (args.output/'status.json').write_text(json.dumps(dict(app_launch_exit=target.returncode,
        preparation_timeout_seconds=args.preparation_timeout,
        preparation_timed_out=preparation_timed_out.is_set(),
        trace_exit=tracer.returncode if tracer else None, trace=str(args.trace) if args.trace else None,
        retrieved=copied), indent=2)+'\n')
    assert not preparation_timed_out.is_set(), 'preparation exceeded the configured limit; configuration rejected'
    assert target.returncode == 0 and copied['result.json'], 'app did not complete; see console/error/progress'
    report = json.loads((args.output/'result.json').read_text())
    if args.prepare_only:
        assert report['complete'] and report['prepare_only']
        print('Preparation complete:',round(report['load_seconds'],3),'seconds; report',args.output/'result.json',flush=True)
        return
    assert report['complete'] and len(report['runs']) == args.runs
    interrupted = [i+1 for i, run in enumerate(report['runs'])
                   if not run.get('lifecycle', {}).get('uninterrupted_foreground', False)]
    if interrupted:
        print('Foreground continuity not confirmed; exclude these runs from clean timings:', interrupted, flush=True)
    if args.reference and report.get('bundle_metadata', {}).get('format') == 'qwen3-forced-aligner-coreai-v1':
        from compare_alignment import compare
        comparison = compare(json.loads(args.reference.read_text()), report)
        (args.output/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
        print(json.dumps(comparison), flush=True)
    elif args.reference and report.get('bundle_metadata', {}).get('format') in {
            'nemotron3-diarization-coreai-v1', 'nemotron3-diarization-coreml-v1'}:
        source = json.loads(args.reference.read_text())
        reference = source['runs'][0]
        matches = [dict(run=i+1, frames_match=run['frames'] == reference['frames'],
                        samples_match=run['consumed_samples'] == reference['consumed_samples'],
                        probability_hash_matches=run['probability_sha256'] == reference['probability_sha256'])
                   for i, run in enumerate(report['runs'])]
        (args.output/'comparison.json').write_text(json.dumps(dict(reference=str(args.reference), runs=matches), indent=2)+'\n')
        print(json.dumps(matches), flush=True)
    elif args.reference and report.get('bundle_metadata', {}).get('format') in {
            'nemotron-rnnt-streaming-coreai-v1', 'nemotron-rnnt-streaming-coreml-v1'}:
        source = json.loads(args.reference.read_text())
        reference = source['runs'][0] if 'runs' in source else source.get('source_transcript', source)
        samples = reference.get('consumed_samples', reference.get('samples'))
        matches = [dict(run=i+1, token_ids_match=run['token_ids'] == reference['token_ids'],
                        token_frames_match=run['token_frames'] == reference['token_frames'],
                        samples_match=run['consumed_samples'] == samples,
                        text_matches=run['text'] == reference['text']) for i, run in enumerate(report['runs'])]
        (args.output/'comparison.json').write_text(json.dumps(dict(reference=str(args.reference), runs=matches), indent=2)+'\n')
        print(json.dumps(matches), flush=True)
    elif args.reference:
        source = json.loads(args.reference.read_text())
        reference = segment_reference(source)
        def signature(run):
            return [(s['start_sample'], s['end_sample'], s['token_ids']) for s in run['segments']]
        matches = [dict(run=i+1, tokens_and_boundaries_match=signature(run) == signature(reference),
                        samples_match=run['consumed_samples'] == reference['consumed_samples'],
                        drafts_match=[s['draft'] for s in run['segments']] == [s['draft'] for s in reference['segments']],
                        text_matches=run['text'] == reference['text']) for i, run in enumerate(report['runs'])]
        (args.output/'comparison.json').write_text(json.dumps(dict(reference=str(args.reference), runs=matches), indent=2)+'\n')
        print(json.dumps(matches), flush=True)
    if args.reference_probabilities:
        from array import array
        import math
        if sys.byteorder != 'little':
            raise RuntimeError('Probability comparison expects little-endian float32 on this host')
        actual = array('f', (args.output/'result.json.probabilities.f32').read_bytes())
        reference = array('f', args.reference_probabilities.read_bytes())
        comparison = dict(reference=str(args.reference_probabilities), actual_values=len(actual),
                          reference_values=len(reference), shape_matches=len(actual) == len(reference),
                          actual_finite=all(map(math.isfinite, actual)),
                          reference_finite=all(map(math.isfinite, reference)))
        if comparison['shape_matches'] and comparison['actual_finite'] and comparison['reference_finite'] and actual:
            errors = [abs(a-b) for a, b in zip(actual, reference)]
            comparison.update(max_absolute_error=max(errors), mean_absolute_error=sum(errors)/len(errors),
                rms_error=math.sqrt(sum(error*error for error in errors)/len(errors)),
                threshold_0_5_agreement=sum((a>0.5) == (b>0.5) for a,b in zip(actual,reference))/len(actual))
        (args.output/'probability-comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
        print(json.dumps(comparison), flush=True)
    if args.trace:
        assert tracer and tracer.returncode == 0 and args.trace.exists(), 'trace failed; see trace.log'
        toc = args.output/'toc.xml'
        subprocess.run(['xcrun', 'xctrace', 'export', '--input', str(args.trace),
                        '--toc', '--output', str(toc)], check=True, stdout=subprocess.DEVNULL)
        summary = ET.parse(toc).find('.//summary')
        assert summary is not None, 'trace has no recording summary'
        reason = summary.findtext('end-reason', '')
        assert 'disconnect' not in reason.lower(), f'trace incomplete: {reason}; repeat placement capture'
        traced_process = ET.parse(toc).find('.//target/process')
        assert traced_process is not None and traced_process.get('type') == 'launched'
        assert traced_process.get('return-exit-status') == '0', 'traced app did not exit successfully'
        process_name = traced_process.get('name')
        assert process_name, 'trace did not identify the launched process'
        selectors = {'ane': '@schema="ane-hw-intervals"', 'gpu': '@schema="metal-gpu-intervals"',
            'signposts': '@schema="os-signpost" and contains(@dynamic-tracing-enabled-subsystems,"Glade")'}
        for name, selector in selectors.items():
            subprocess.run(['xcrun', 'xctrace', 'export', '--input', str(args.trace),
                '--xpath', f'/trace-toc/run[@number="1"]/data/table[{selector}]',
                '--output', str(args.output/(name+'.xml'))], check=True, stdout=subprocess.DEVNULL)
        placement_file = args.output/'placement.json'
        subprocess.run(['python3', str(Path(__file__).resolve().parent.parent/'Granite'/'analyze_signposts.py'),
            '--signposts', str(args.output/'signposts.xml'), '--ane', str(args.output/'ane.xml'),
            '--gpu', str(args.output/'gpu.xml'), '--process-name', process_name,
            '--output', str(placement_file)], check=True)
        placement = json.loads(placement_file.read_text())
        assert placement['recording'] is not None, 'trace missed the complete timed recording scope'
        measured = max(row['seconds'] for row in report['runs'])
        assert abs(placement['wall_seconds']-measured) < max(0.25, measured*0.05), 'trace and benchmark scopes disagree'
        if not args.native:
            assert placement['calls'] > 0, 'trace missed model execution scopes'
        timed = max(report['runs'], key=lambda row: row['seconds'])
        format_name = report.get('bundle_metadata', {}).get('format')
        expected = {}
        if format_name == 'nemotron3-diarization-coreai-v1':
            expected['Diarization update'] = len(timed['stage_timings']['encoder'])
        elif format_name == 'nemotron-rnnt-streaming-coreai-v1':
            expected = nemotron_expected_calls(timed['stage_timings'], args.dual_preview)
        elif format_name in {'parakeet-tdt-coreai-v1', 'parakeet-tdt-coreml-v1'}:
            expected = parakeet_expected_calls(report['bundle_metadata'], len(timed['segments']))
        elif format_name == 'parakeet-hybrid-coreai-v1':
            expected = {stage:len(timed['stage_timings'][stage]) for stage in ['subsampling','encoder']}
            if not args.coreml_hybrid:
                expected['Parakeet 110M decoder'] = len(timed['stage_timings']['decoder'])
        elif format_name == 'qwen3-forced-aligner-coreai-v1':
            from compare_alignment import expected_graph_calls
            expected = expected_graph_calls(report['bundle_metadata'], timed)
        elif format_name == 'qwen3-asr-coreai-v1':
            validate_qwen_calls(report['bundle_metadata'], timed['stage_timings'], placement['per_stage'])
        for stage, count in expected.items():
            assert placement['per_stage'].get(stage, {}).get('calls') == count, f'trace lost {stage} calls (expected {count})'
        print('Validated complete recording scope; ANE predictions:', placement['ane_predictions'],
              'target GPU intervals:', placement['target_gpu_intervals'], flush=True)
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
