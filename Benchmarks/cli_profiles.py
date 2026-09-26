"""Measure fresh CLI processes, separating first use from cached whole-file runs."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runs',type=int,default=3)
    a=p.parse_args()
    command=[str(a.executable.resolve()),'--model',str(a.model),'--json',str(a.audio)]
    records=[]; expected=None
    for index in range(a.runs+1):
        start=time.perf_counter()
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        seconds=time.perf_counter()-start
        segments=[json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        assert segments, result.stdout
        if expected is None: expected=segments
        else: assert segments==expected, 'CLI outputs changed between runs'
        records.append(dict(seconds=seconds,segments=segments,stderr=result.stderr))
        print(('First process' if index==0 else f'Cached process {index}'),seconds,flush=True)
    report=dict(command=command,first_process=records[0],cached_runs=records[1:],
        median_cached_seconds=statistics.median(r['seconds'] for r in records[1:]),
        note='Whole fresh-process wall time includes cached preparation, file decode, chunk planning, all inference and JSON output. First process is excluded from the median and is not asserted to have a cold underlying ANE cache.')
    a.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
