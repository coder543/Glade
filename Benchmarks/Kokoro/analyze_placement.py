"""Attribute public hardware intervals to named Kokoro stage signposts."""
import argparse
from collections import defaultdict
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
    p.add_argument('--category',default='Kokoro')
    p.add_argument('--process',default='kokoro-coreai-bench')
    p.add_argument('--expected-calls',type=int)
    args=p.parse_args();root=args.directory
    events=[e for e in rows(root/'signposts.xml') if e['subsystem']=='Glade'
        and e['category']==args.category and e['process'].startswith(args.process+' (')]
    pending={};scopes=defaultdict(list)
    for event in sorted(events,key=lambda e:e['time']):
        key=event['identifier']
        if event['event-type']=='Begin':pending[key]=(event['name'],event['time'])
        elif event['event-type']=='End':
            name,start=pending.pop(key);scopes[name].append((start,event['time']))
    if pending:raise RuntimeError('Incomplete stage scopes')
    ane=[e for e in rows(root/'ane.xml') if e['event-label']=='Neural Engine Prediction']
    gpu=[e for e in rows(root/'gpu.xml') if e['process'].startswith(args.process+' (')]
    stages={}
    for name,intervals in scopes.items():
        ns=[];gs=[];nt=[]
        for start,end in intervals:
            n=[e for e in ane if start<=e['start'] and e['start']+e['duration']<=end]
            g=[e for e in gpu if start<=e['start'] and e['start']+e['duration']<=end]
            ns.append(len(n));gs.append(len(g));nt.append(sum(e['duration'] for e in n)/1e6)
        stages[name]=dict(calls=len(intervals),ane_predictions=sum(ns),ane_predictions_per_call=sorted(set(ns)),
            gpu_intervals=sum(gs),gpu_intervals_per_call=sorted(set(gs)),median_ane_ms=statistics.median(nt))
    recorded_calls=len(json.loads((root/'benchmark.json').read_text())['seconds'])
    expected_calls=args.expected_calls if args.expected_calls is not None else recorded_calls
    if len(stages)!=4 or any(v['calls']!=expected_calls for v in stages.values()):raise RuntimeError('Incomplete calls for the four named stages')
    report=dict(stages=stages,note='ANE attribution uses temporal containment; hardware intervals are not ALU occupancy.')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
