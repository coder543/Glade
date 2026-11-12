"""Mac-only placement capture, releasing the warmed benchmark after Instruments starts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Device'))
from run_device import RecordingStarted


def main(default_codec_batch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs',type=int,default=1)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--phonemes', help='Explicit short control when the runtime bundle has no authoring fixture')
    parser.add_argument('--device', help='Optional compute policy forwarded to the benchmark')
    parser.add_argument('--codec-batch', type=int, choices=[1,2,4,8], default=default_codec_batch)
    parser.add_argument('--text-file', type=Path)
    parser.add_argument('--audio', type=Path, help='ASR benchmark input recording')
    parser.add_argument('--batch', type=int, help='Internal synthesis/decoder lane limit')
    parser.add_argument('--requests', type=int, help='Repeated complete TTS inputs')
    parser.add_argument('--allow-decoder-rounding', action='store_true',
        help='Forward the ASR harness allowance for single-versus-batched FP16 decoding')
    parser.add_argument('--encoder-concurrency', type=int, choices=[1,2,3,4],
        help='Optional ASR encoder request limit; one isolates placement scopes')
    args = parser.parse_args()
    if args.runs < 1 or args.seconds < 1:
        parser.error('Runs and recording seconds must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    ready, release = args.output/'ready', args.output/'release'
    notification = RecordingStarted()
    # Instruments records the target's environment. Pass only runtime basics;
    # shell credentials and unrelated developer settings do not belong in traces.
    environment = {key: value for key, value in os.environ.items()
        if key in ['PATH', 'HOME', 'TMPDIR', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE']}
    # Instruments writes many small files while finalizing a trace. Keep that
    # work on local storage even when the retained experiment is on a share.
    local_capture = Path(tempfile.mkdtemp(prefix='glade-coreai-trace-'))
    trace_path = local_capture/'placement.trace'
    measured = local_capture/'measurement-finished'
    trace_finished = local_capture/'trace-finished'
    copied = False
    benchmark = tracer = None
    def stop_requested(_signal, _frame):
        raise KeyboardInterrupt
    previous_termination_handler = signal.signal(signal.SIGTERM, stop_requested)
    try:
        with (args.output/'benchmark.log').open('w') as log, (args.output/'trace.log').open('w') as trace_log:
            command = [str(args.binary.resolve()), '--model', str(args.model),
                '--output', str(args.output/'benchmark.json'), '--runs', str(args.runs),
                '--ready-file', str(ready), '--release-file', str(release),
                '--measurement-finished-file', str(measured),
                '--trace-finished-file', str(trace_finished)]
            if args.phonemes is not None: command += ['--phonemes', args.phonemes]
            if args.device is not None: command += ['--device', args.device]
            if args.codec_batch is not None: command += ['--codec-batch', str(args.codec_batch)]
            if args.text_file is not None: command += ['--text-file', str(args.text_file)]
            if args.audio is not None: command += ['--audio', str(args.audio)]
            if args.batch is not None: command += ['--batch', str(args.batch)]
            if args.requests is not None: command += ['--requests', str(args.requests)]
            if args.allow_decoder_rounding: command += ['--allow-decoder-rounding']
            if args.encoder_concurrency is not None:
                command += ['--encoder-concurrency', str(args.encoder_concurrency)]
            with Path(command[0]).open('rb') as executable:
                binary_hash = hashlib.file_digest(executable, 'sha256').hexdigest()
            (args.output/'capture.json').write_text(json.dumps({
                'captured_at': datetime.now(timezone.utc).isoformat(),
                'command': command,
                'executable_sha256': binary_hash,
                'template': 'Core AI',
                'additional_instruments': ['os_signpost'],
            }, indent=2)+'\n')
            benchmark = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            deadline = time.monotonic()+180
            while not ready.exists():
                if benchmark.poll() is not None:
                    raise RuntimeError('Benchmark exited before ready; see benchmark.log')
                if time.monotonic() > deadline:
                    raise RuntimeError('Benchmark preparation exceeded three minutes')
                time.sleep(.05)
            tracer = subprocess.Popen(['xcrun', 'xctrace', 'record', '--template', 'Core AI',
                '--instrument', 'os_signpost', '--attach', str(benchmark.pid), '--time-limit', str(args.seconds)+'s',
                '--output', str(trace_path),
                '--notify-tracing-started', notification.name], stdout=trace_log, stderr=subprocess.STDOUT, env=environment)
            seconds = notification.wait(tracer, args.output/'trace.log')
            print(f'Instruments confirmed recording after {seconds:.2f}s; releasing warm benchmark', flush=True)
            release.touch()
            deadline = time.monotonic()+max(60, args.seconds+30)
            while not measured.exists():
                if benchmark.poll() is not None:
                    raise RuntimeError('Benchmark exited before the measurement-finished handshake')
                if tracer.poll() is not None:
                    raise RuntimeError('Instruments ended before measurement finished')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Benchmark measurement exceeded the recording window')
                time.sleep(.05)
            # Detach while the process and GPU resources still exist. Exiting
            # first can strand Instruments waiting for the dead process.
            if tracer.poll() is None:
                try: tracer.send_signal(signal.SIGINT)
                except ProcessLookupError: pass
            deadline = time.monotonic()+180
            while tracer.poll() is None:
                try:
                    tracer.wait(timeout=min(15, max(.1, deadline-time.monotonic())))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Instruments did not finish saving the local trace')
                    print('Waiting for Instruments to finish saving the trace', flush=True)
            if tracer.returncode: raise RuntimeError('Trace failed; see trace.log')
            trace_finished.touch()
            if benchmark.wait(timeout=30):
                raise RuntimeError('Benchmark failed during cleanup; see benchmark.log')
            subprocess.run(['xcrun','xctrace','export','--input',str(trace_path),
                '--toc','--output',str(args.output/'toc.xml')],check=True,stdout=subprocess.DEVNULL,env=environment)
            for name,schema in [('signposts','os-signpost'),('ane','ane-hw-intervals'),('gpu','metal-gpu-intervals')]:
                subprocess.run(['xcrun','xctrace','export','--input',str(trace_path),
                    '--xpath','/trace-toc/run[@number="1"]/data/table[@schema="'+schema+'"]',
                    '--output',str(args.output/(name+'.xml'))],check=True,stdout=subprocess.DEVNULL,env=environment)
            subprocess.run(['rsync','-a','--',str(trace_path),str(args.output)+'/'],check=True)
            copied = True
            print('Capture complete', flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            notification.close()
            for process in [tracer,benchmark]:
                if process is not None and process.poll() is None:
                    try: process.terminate()
                    except ProcessLookupError: pass
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try: process.kill()
                        except ProcessLookupError: pass
                        try: process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            print(f'Process {process.pid} has not exited after termination',
                                  file=sys.stderr, flush=True)
            if copied:
                shutil.rmtree(local_capture)
            elif trace_path.exists():
                print(f'Unfinished trace retained at {trace_path}', file=sys.stderr, flush=True)
            else:
                shutil.rmtree(local_capture)
        finally:
            signal.signal(signal.SIGTERM, previous_termination_handler)


if __name__ == '__main__': main()
