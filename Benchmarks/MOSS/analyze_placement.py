"""Attribute recorded public hardware intervals to MOSS probe signposts."""
import argparse
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Granite'))
from analyze_trace import rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-calls',type=int,default=20)
    a=p.parse_args()
    events=[e for e in rows(a.directory/'signposts.xml') if e['subsystem']=='Glade' and e['category']=='MOSS']
    pending={};intervals=[];processes={e['process'] for e in events}
    for event in sorted(events,key=lambda e:e['time']):
        if event['event-type']=='Begin':pending[event['identifier']]=event['time']
        elif event['event-type']=='End':intervals.append((pending.pop(event['identifier']),event['time']))
    assert not pending and len(intervals)==a.expected_calls,(pending,len(intervals))
    ane=[e for e in rows(a.directory/'ane.xml') if e['event-label']=='Neural Engine Prediction']
    gpu=[e for e in rows(a.directory/'gpu.xml') if e['process'] in processes]
    counts=[]
    for start,end in intervals:
        n=[e for e in ane if start<=e['start'] and e['start']+e['duration']<=end]
        g=[e for e in gpu if start<=e['start'] and e['start']+e['duration']<=end]
        counts.append(dict(ane=len(n),gpu=len(g),gpu_ms=sum(e['duration'] for e in g)/1e6))
    result=dict(calls=len(intervals),ane_predictions=sum(e['ane'] for e in counts),
        gpu_intervals=sum(e['gpu'] for e in counts),ane_per_call=sorted({e['ane'] for e in counts}),
        gpu_per_call=sorted({e['gpu'] for e in counts}),median_gpu_ms=statistics.median(e['gpu_ms'] for e in counts),
        note='Temporal containment of public hardware intervals; not ALU occupancy.')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
