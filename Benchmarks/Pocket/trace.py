"""Mac-only placement capture, releasing warm synthesis after Instruments starts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Device'))
from run_device import RecordingStarted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codec-batch', type=int, default=8, choices=[1,2,4,8])
    parser.add_argument('--runs',type=int,default=20)
    parser.add_argument('--text-file',type=Path)
    parser.add_argument('--seconds',type=int,default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ready, release = args.output/'ready', args.output/'release'
    notification = RecordingStarted()
    # Instruments records the target's environment. Pass only runtime basics;
    # shell credentials and unrelated developer settings do not belong in traces.
    environment = {key: value for key, value in os.environ.items()
        if key in ['PATH', 'HOME', 'TMPDIR', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE']}
    benchmark = tracer = None
    try:
        with (args.output/'benchmark.log').open('w') as log, (args.output/'trace.log').open('w') as trace_log:
            command=[str(args.binary.resolve()), '--model', str(args.model),
                '--output', str(args.output/'benchmark.json'), '--runs', str(args.runs),
                '--codec-batch', str(args.codec_batch),
                '--ready-file', str(ready), '--release-file', str(release)]
            if args.text_file:command+=['--text-file',str(args.text_file)]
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
                '--output', str(args.output/'placement.trace'),
                '--notify-tracing-started', notification.name], stdout=trace_log, stderr=subprocess.STDOUT, env=environment)
            seconds = notification.wait(tracer, args.output/'trace.log')
            print(f'Instruments confirmed recording after {seconds:.2f}s; releasing warm synthesis', flush=True)
            release.touch()
            if benchmark.wait(timeout=60): raise RuntimeError('Benchmark failed; see benchmark.log')
            if tracer.wait(timeout=60): raise RuntimeError('Trace failed; see trace.log')
            subprocess.run(['xcrun','xctrace','export','--input',str(args.output/'placement.trace'),
                '--toc','--output',str(args.output/'toc.xml')],check=True,stdout=subprocess.DEVNULL,env=environment)
            for name,schema in [('signposts','os-signpost'),('ane','ane-hw-intervals'),('gpu','metal-gpu-intervals')]:
                selector='@schema="'+schema+'"'
                # Our statically emitted signposts live in the plain table;
                # Apple's dynamic tracing selector covers its own subsystems.
                subprocess.run(['xcrun','xctrace','export','--input',str(args.output/'placement.trace'),
                    '--xpath','/trace-toc/run[@number="1"]/data/table['+selector+']',
                    '--output',str(args.output/(name+'.xml'))],check=True,stdout=subprocess.DEVNULL,env=environment)
            print('Capture complete', flush=True)
    finally:
        notification.close()
        for process in [benchmark,tracer]:
            if process is not None and process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: process.kill();process.wait()


if __name__ == '__main__': main()
