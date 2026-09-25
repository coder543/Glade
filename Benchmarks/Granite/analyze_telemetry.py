"""Summarize whole-engine IOReport channels strictly inside a benchmark run.

No inferred utilization, energy from zero counters, or uncapped bandwidth claim.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--telemetry',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run=json.loads(args.benchmark.read_text())['runs'][0]
    start=run['start_uptime'];end=start+run['seconds']
    samples=[json.loads(x) for x in args.telemetry.read_text().splitlines()]
    samples=[x for x in samples if start<=x['uptime'] and x['uptime']+x['seconds']<=end]
    histograms=defaultdict(lambda:defaultdict(int));energy=0
    for sample in samples:
        for channel in sample['channels']:
            if channel['group']=='Energy Model' and channel['unit']=='mJ':energy+=channel.get('value',0)
            if channel['group']=='PMP' and channel['subgroup'] in ['AF BW','DCS BW']:
                key=channel['subgroup']+'/'+channel['name']
                for state in channel['states']:histograms[key][state['name'].strip()]+=state['residency']
    records={}
    for key,bins in histograms.items():
        total=sum(bins.values())
        records[key]=dict(bins=bins,total_events=total,top_label_32GBps_event_fraction=bins.get('32GB/s',0)/max(1,total))
    report=dict(samples=len(samples),covered_seconds=sum(x['seconds'] for x in samples),histograms=records,
        energy_counter_mJ=energy,energy_counter_nonzero=bool(energy),
        note='Whole-engine telemetry, not per-process or per-operation. Events are reported as labelled by IOReport; bin-edge, top-bin saturation and sampling semantics are not calibrated. Do not infer exact GB/s or arithmetic utilization. The energy channel staying zero during ANE execution means no usable energy result.')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('samples',report['samples'],'covered seconds',report['covered_seconds'],'energy counter nonzero',bool(energy))
    for key,record in records.items():print(key,'top-labelled bin event fraction',record['top_label_32GBps_event_fraction'])
if __name__=='__main__':main()
