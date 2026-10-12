"""Capture Mac hardware placement after preparation and fixture validation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Device'))
from run_device import RecordingStarted


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['binary','model','fixture','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    ready,gate=a.output/'ready',a.output/'gate'
    environment={k:v for k,v in os.environ.items() if k in ['PATH','HOME','TMPDIR','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE']}
    notification=RecordingStarted();benchmark=tracer=None
    temporary=tempfile.TemporaryDirectory(prefix='glade-nano-trace-')
    local=Path(temporary.name)
    try:
        with (a.output/'benchmark.log').open('w') as log,(a.output/'trace.log').open('w') as trace:
            benchmark=subprocess.Popen([str(a.binary.resolve()),'--model',str(a.model),'--fixture',str(a.fixture),
                '--output',str(a.output/'measurement'),'--runs','3','--ready-file',str(ready),'--run-gate',str(gate)],
                env=environment,stdout=log,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+180
            while not ready.exists():
                if benchmark.poll() is not None:raise RuntimeError('Benchmark exited before readiness; see benchmark.log')
                if time.monotonic()>deadline:raise RuntimeError('Preparation exceeded three minutes')
                time.sleep(.05)
            tracer=subprocess.Popen(['xcrun','xctrace','record','--template','Core AI','--instrument','os_signpost',
                '--attach',str(benchmark.pid),'--time-limit','15s','--output',str(local/'placement.trace'),
                '--notify-tracing-started',notification.name],env=environment,stdout=trace,stderr=subprocess.STDOUT)
            notification.wait(tracer,a.output/'trace.log');gate.touch()
            if benchmark.wait(timeout=120):raise RuntimeError('Benchmark failed; see benchmark.log')
            if tracer.wait(timeout=60):raise RuntimeError('Capture failed; see trace.log')
        for name,schema in [('operations','ODIEProfile'),('ane','ane-hw-intervals'),('gpu','metal-gpu-intervals'),('signposts','os-signpost')]:
            subprocess.run(['xcrun','xctrace','export','--input',str(local/'placement.trace'),
                '--xpath','/trace-toc/run[@number="1"]/data/table[@schema="'+schema+'"]',
                '--output',str(a.output/(name+'.xml'))],check=True,env=environment,stdout=subprocess.DEVNULL)
        print('Hardware capture complete',flush=True)
        shutil.copytree(local/'placement.trace',a.output/'placement.trace')
    finally:
        notification.close()
        for process in [benchmark,tracer]:
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        temporary.cleanup()


if __name__=='__main__':main()
