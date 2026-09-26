"""Attach hardware instruments to a sanitized, warmed native benchmark."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--telemetry',type=Path)
    p.add_argument('--preparation',action='store_true',help='Attach before preparation (benchmark must support --preparation-trace-delay)')
    p.add_argument('command',nargs=argparse.REMAINDER);args=p.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    assert command and not args.trace.exists()
    options=args.trace.with_suffix('.options.json')
    options.write_text(json.dumps({'os_signpost':{'dynamicTracingEnabledSubsystems':['Lexeme.GraniteCoreAI','STTCoreAI'],'recordAllProcessesInSingleProcessMode':False}}))
    target_log=args.trace.with_suffix('.target.log');trace_log=args.trace.with_suffix('.record.log')
    delay_option='--preparation-trace-delay' if args.preparation else '--trace-delay'
    target=subprocess.Popen([sys.executable,str(Path(__file__).with_name('run_clean.py')),*command,delay_option,'15'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    tracer=None;telemetry=None
    try:
        with target_log.open('w') as log, trace_log.open('w') as trace_output:
            for line in target.stdout:
                log.write(line);log.flush()
                if line.startswith('Trace ready pid'):
                    tracer=subprocess.Popen(['xcrun','xctrace','record','--template','Core AI','--instrument','Neural Engine','--instrument','Metal Performance Overview','--instrument','os_signpost','--recording-options',str(options),'--attach',str(target.pid),'--output',str(args.trace),'--time-limit','90s'],stdout=trace_output,stderr=subprocess.STDOUT)
                    if args.telemetry:
                        telemetry_file=args.trace.with_suffix('.telemetry.jsonl').open('w')
                        telemetry=subprocess.Popen([str(args.telemetry),'180'],stdout=telemetry_file)
                    print(line.strip(),flush=True)
                elif line.startswith('Run '):print(line.strip(),flush=True)
        status=target.wait()
        if status:raise RuntimeError(f'target exit {status}; see {target_log}')
        if tracer:
            result=tracer.wait(timeout=120)
            if result:raise RuntimeError(f'xctrace exit {result}; see {trace_log}')
    finally:
        if target.poll() is None:target.terminate();target.wait()
        if telemetry and telemetry.poll() is None:telemetry.terminate();telemetry.wait()
        if tracer and tracer.poll() is None:tracer.terminate();tracer.wait()
    print('Saved',args.trace,flush=True)
if __name__=='__main__':main()
