"""Attribute public ANE/GPU intervals to Pocket graph signposts."""
import argparse,json,statistics,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Granite'))
from analyze_trace import rows

def validate_stage_counts(stages, recorded):
    graph_prefixes = ('language/', 'codec/', 'voice_encoder/')
    expected = {name: count for name, count in recorded.items() if name.startswith(graph_prefixes)}
    unknown = {name for name in recorded if not name.startswith(graph_prefixes + ('host/',))}
    if (unknown or not expected or set(stages) != set(expected)
            or any(stages[name]['calls'] != count for name, count in expected.items())):
        raise RuntimeError('Trace missed timed calls or captured unexpected stages')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.directory
    events=[e for e in rows(root/'signposts.xml') if e['subsystem']=='Glade' and e['category']=='Pocket'
        and e['process'].startswith('pocket-coreai-bench (')]
    pending={};scopes=defaultdict(list)
    for e in sorted(events,key=lambda e:e['time']):
        if e['event-type']=='Begin':pending[e['identifier']]=(e['message'],e['time'])
        elif e['event-type']=='End':
            name,start=pending.pop(e['identifier']);scopes[name].append((start,e['time']))
    if pending or not scopes:raise RuntimeError('Missing or incomplete Pocket graph scopes')
    ane=[e for e in rows(root/'ane.xml') if e['event-label']=='Neural Engine Prediction']
    gpu=[e for e in rows(root/'gpu.xml') if e['process'].startswith('pocket-coreai-bench (')]
    stages={}
    for name,intervals in scopes.items():
        ns=[];gs=[];times=[]
        for start,end in intervals:
            n=[e for e in ane if start<=e['start'] and e['start']+e['duration']<=end]
            g=[e for e in gpu if start<=e['start'] and e['start']+e['duration']<=end]
            ns.append(len(n));gs.append(len(g));times.append(sum(e['duration'] for e in n)/1e6)
        durations=[(end-start)/1e6 for start,end in intervals]
        stages[name]=dict(calls=len(intervals),ane_predictions=sum(ns),ane_predictions_per_call=sorted(set(ns)),
            gpu_intervals=sum(gs),gpu_intervals_per_call=sorted(set(gs)),median_ane_ms=statistics.median(times),
            median_graph_scope_ms=statistics.median(durations),ane_total_ms=sum(times),graph_scope_total_ms=sum(durations))
    recorded=json.loads((root/'benchmark.json').read_text())['stage_calls']
    validate_stage_counts(stages, recorded)
    report=dict(stages=stages,note='Temporal containment, GPU filtered by process; hardware intervals do not measure ALU or memory-bandwidth utilization.')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
