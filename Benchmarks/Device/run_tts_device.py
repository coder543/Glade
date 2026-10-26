"""Run explicit TTS phone qualification with clean timings and separate placement.

Ordinary text uses the common session, including its frontend and chunk planning.
Explicit --backend-only phoneme controls are a separate diagnostic measurement.
The app and verified inputs must be installed. This never changes shared models
or invalidates caches. Instruments owns traced launches; its startup notification
and complete timed scopes are validated, rather than attempting a stale-PID attach.
"""
import argparse
import json
import re
from pathlib import Path
import subprocess
import tempfile
import shutil
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from run_device import APP, RecordingStarted, device_trace_command


def copy_from(device, remote, local, log, app_identifier=APP):
    return subprocess.run(['xcrun','devicectl','device','copy','from','--device',device,
        '--domain-type','appDataContainer','--domain-identifier',app_identifier,
        '--source','Documents/'+remote,'--destination',str(local)],stdout=log,stderr=subprocess.STDOUT).returncode == 0


def analyze(root, report):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Granite'))
    from analyze_trace import rows
    all_posts = rows(root/'signposts.xml')
    targets = {e['process'] for e in all_posts if e.get('subsystem') == 'Glade'
        and e.get('category') == 'DeviceBenchmark' and e.get('name') == 'TTS recording'}
    if len(targets) != 1: raise RuntimeError('Trace does not identify one TTS target process')
    process = targets.pop()
    target_pid = re.search(r'\((\d+)\)$',process).group(1)
    posts = [e for e in all_posts if e.get('subsystem') == 'Glade' and e.get('process') == process]
    events = list({(e['identifier'],e['time'],e['event-type']):e for e in posts}.values())
    pending, intervals = {}, []
    for e in sorted(events,key=lambda e:e['time']):
        key = e['identifier'],e['name']
        if e['event-type'] == 'Begin': pending[key] = e
        elif e['event-type'] == 'End' and key in pending:
            begin = pending.pop(key)
            intervals.append(dict(name=e['name'],stage=begin.get('message') or e['name'],category=e['category'],start=begin['time'],end=e['time']))
    scopes = [e for e in intervals if e['name'] == 'TTS recording']
    if len(scopes) != len(report['runs']) or any(k[1] == 'TTS recording' for k in pending):
        raise RuntimeError('Trace missed a complete TTS recording scope')
    ane = [e for e in rows(root/'ane.xml') if e['event-label'] == 'Neural Engine Prediction']
    gpu = [e for e in rows(root/'gpu.xml') if e.get('process','').endswith(' ('+target_pid+')')]
    results = []
    for i,scope in enumerate(scopes):
        duration = (scope['end']-scope['start'])/1e9
        expected = report['runs'][i]['recording_scope_seconds']
        if abs(duration-expected) > max(.25,expected*.05):
            raise RuntimeError('Trace recording scope disagrees with benchmark timing')
        def within(e): return scope['start'] <= e['start'] and e['start']+e['duration'] <= scope['end']
        stages = {}
        for call in [e for e in intervals if e['category'] in ('Kokoro','Paradee','Pocket','MOSSCodec','MOSSNano','MingTTS') and scope['start'] <= e['start'] and e['end'] <= scope['end']]:
            name = call['stage']
            if call['category'] == 'MingTTS':
                name = {'Flow sampler':'flow/','Audio aggregator':'aggregator/'}.get(call['name'],'') + name
            counter = stages.setdefault(name,dict(calls=0,ane_predictions=0,gpu_intervals=0,ane_seconds=0,gpu_seconds=0))
            ns = [e for e in ane if call['start'] <= e['start'] and e['start']+e['duration'] <= call['end']]
            gs = [e for e in gpu if call['start'] <= e['start'] and e['start']+e['duration'] <= call['end']]
            counter['calls'] += 1; counter['ane_predictions'] += len(ns); counter['gpu_intervals'] += len(gs)
            counter['ane_seconds'] += sum(e['duration'] for e in ns)/1e9
            counter['gpu_seconds'] += sum(e['duration'] for e in gs)/1e9
        if report['family'] in ('kokoro','paradee'):
            prefix = 'Kokoro' if report['family'] == 'kokoro' else 'Paradee'
            for stage in ('text','prosody','acoustic','vocoder'):
                expected_calls = report['runs'][i].get('stage_calls',{}).get(stage,0)
                if not expected_calls or stages.get(prefix+' '+stage,{}).get('calls') != expected_calls:
                    raise RuntimeError('Trace missed expected '+prefix+' '+stage+' graph calls')
        elif report['family'] == 'pocket':
            expected_calls = {k:v for k,v in report['runs'][i].get('stage_calls',{}).items() if k.startswith(('language/','codec/'))}
            if not expected_calls or any(stages.get(k,{}).get('calls') != v for k,v in expected_calls.items()):
                raise RuntimeError('Trace missed expected Pocket graph calls')
        elif report['family'] == 'moss':
            # Bundle group geometry is qualified by the Swift loader. Require
            # every actual group in the observed set, without guessing cycles.
            if len(stages) != 17 or any(not name.startswith('codec-') for name in stages):
                raise RuntimeError('Trace did not cover all seventeen MOSS codec groups')
        elif report['family'] == 'mossNano':
            expected_calls = {k:v for k,v in report['runs'][i].get('stage_calls',{}).items()
                if k.startswith(('global/','local/'))}
            names = {'global/prefill':'GlobalPrefill','global/decode':'GlobalDecode','local/main':'LocalDecode'}
            expected_calls = {names[k]:v for k,v in expected_calls.items()}
            if not expected_calls or any(stages.get(k,{}).get('calls') != v for k,v in expected_calls.items()):
                raise RuntimeError('Trace missed expected Nano transformer calls')
            if len([name for name in stages if name.startswith('codec-')]) != 4:
                raise RuntimeError('Trace did not cover all four Nano codec groups')
        elif report['family'] == 'mossLocal':
            if len(stages) != 23 or any(not name.startswith('codec-') for name in stages):
                raise RuntimeError('Trace did not cover all twenty-three Local codec groups')
        elif report['family'] == 'mingTTS':
            expected_calls = {k:v for k,v in report['runs'][i].get('stage_calls',{}).items()
                              if k.startswith(('language-','codec-','flow/','aggregator/'))}
            observed = {k:v['calls'] for k,v in stages.items()}
            if not expected_calls or observed != expected_calls:
                raise RuntimeError('Trace missed expected Ming synthesis calls or included unexpected calls')
        ns,gs = [e for e in ane if within(e)],[e for e in gpu if within(e)]
        results.append(dict(recording_seconds=duration,ane_predictions=len(ns),target_gpu_intervals=len(gs),
            ane_seconds=sum(e['duration'] for e in ns)/1e9,stages=stages))
    result=dict(process=process,runs=results,note='ANE intervals use temporal containment; GPU is target-process filtered. Neither indicates ALU or memory-bandwidth utilization. Traced timing is diagnostic.')
    (root/'placement.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def argument_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',required=True);p.add_argument('--app-identifier',default=APP)
    p.add_argument('--family',choices=['kokoro','paradee','pocket','moss','mossLocal','mossNano','mingTTS'],required=True)
    p.add_argument('--model',required=True);p.add_argument('--input',required=True)
    p.add_argument('--phonemes',action='store_true',help='Explicit phoneme input; not a full text-to-speech measurement')
    p.add_argument('--backend-only',action='store_true',help='Native backend calls only; excludes common planning and callbacks')
    p.add_argument('--streaming',action='store_true');p.add_argument('--memory',choices=['phased','resident'],default='resident')
    p.add_argument('--batch',type=int,default=1);p.add_argument('--kv-mib',type=int,default=256);p.add_argument('--prefill',type=int,choices=range(1,129),default=128)
    p.add_argument('--language',help='Canonical language profile ID from the model metadata')
    p.add_argument('--voice');p.add_argument('--voice-audio');p.add_argument('--voice-codes')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--verification-manifest',help='Frozen local file manifest inside Documents')
    p.add_argument('--runs',type=int,default=3);p.add_argument('--settle',type=float,default=0)
    p.add_argument('--transfer-ready',help='Unique marker inside Documents; wait before preparation');p.add_argument('--prepare-only',action='store_true');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trace',action='store_true');p.add_argument('--trace-template',default='Logging')
    return p


def validate_arguments(p,a):
    if not 1<=a.runs<=20 or not 1<=a.batch<=64: p.error('Invalid repetitions/batch')
    if a.phonemes and a.family not in ('kokoro','paradee'): p.error('Only Kokoro and Paradee accept phonemes')
    if a.backend_only and (a.streaming or a.family in ('moss','mossLocal','mossNano','mingTTS')): p.error('Backend-only requires a non-streaming native backend')
    if not 0 <= a.seed < 2**64: p.error('Seed must fit UInt64')
    if a.backend_only and a.family in ('kokoro','paradee') and not a.phonemes: p.error('Backend-only controls require --phonemes')
    if a.backend_only and a.family == 'kokoro' and a.batch != 1: p.error('Backend-only Kokoro requires batch 1')
    if a.trace and a.prepare_only: p.error('Placement requires inference')


def app_arguments(a,remote):
    appargs=['--run-benchmark','--tts-family',a.family,'--model',a.model,'--tts-input',a.input,
        '--tts-memory',a.memory,'--tts-batch',str(a.batch),'--tts-kv-mib',str(a.kv_mib),'--tts-prefill',str(a.prefill),'--runs',str(a.runs),
        '--settle',str(a.settle),'--output',remote,'--exit-after-run']
    appargs += ['--tts-seed',str(a.seed)]
    if a.verification_manifest:
        appargs += ['--verify-bundle','--verification-manifest',a.verification_manifest]
    for attr,flag in [('phonemes','--tts-phonemes'),('backend_only','--tts-backend-only'),('streaming','--tts-streaming'),('prepare_only','--prepare-only')]:
        if getattr(a,attr): appargs.append(flag)
    for attr,flag in [('language','--tts-language'),('voice','--tts-voice'),('voice_audio','--tts-voice-audio'),('voice_codes','--tts-voice-codes'),('transfer_ready','--tts-transfer-ready')]:
        if getattr(a,attr): appargs += [flag,getattr(a,attr)]
    return appargs


def benchmark_scope(a):
    return 'backend-only' if a.backend_only else 'phonemes-to-audio' if a.phonemes else 'text-to-audio'


def validate_report_scope(a,report):
    expected=benchmark_scope(a)
    if report.get('benchmark_scope') != expected:
        raise RuntimeError('Phone report does not confirm requested '+expected+' timing scope; update the harness')
    if report.get('input_kind') != ('phonemes' if a.phonemes else 'text'):
        raise RuntimeError('Phone report input kind disagrees with the requested timing scope')
    if report.get('native_control') is not a.backend_only or report.get('includes_chunk_planning') is not (not a.backend_only):
        raise RuntimeError('Phone report excluded requested chunk planning or used an unexpected native control')
    if expected == 'text-to-audio' and report.get('includes_text_frontend') is not True:
        raise RuntimeError('Text-to-audio measurement must include the text frontend')
    if a.language and report.get('requested_language') != a.language:
        raise RuntimeError('Phone report did not confirm requested language')
    if a.voice and report.get('requested_voice') != a.voice:
        raise RuntimeError('Phone report did not confirm requested voice')
    if a.family == 'pocket':
        if a.language and report.get('selected_language') != a.language:
            raise RuntimeError('Phone prepared a different Pocket language profile')
        if a.voice and report.get('selected_voice') != a.voice:
            raise RuntimeError('Phone prepared a different Pocket voice preset')


def main():
    p=argument_parser();a=p.parse_args();validate_arguments(p,a)
    a.output.mkdir(parents=True,exist_ok=False)
    remote='tts-'+uuid.uuid4().hex+'.json'
    appargs=app_arguments(a,remote)
    notification=None
    trace_marker=None
    local_capture=None
    archived=False
    trace_path=a.output/'placement.trace'
    proc=None
    try:
        if a.trace:
            # Build a concrete preparation command with the same model/options.
            preparation=list(sys.argv[1:]);preparation.remove('--trace')
            i=preparation.index('--output');preparation[i+1]=str(a.output/'preflight')
            subprocess.run([sys.executable,str(Path(__file__).resolve()),*preparation,'--prepare-only'],check=True)
            local_capture=Path(tempfile.mkdtemp(prefix='glade-tts-phone-trace-'))
            trace_path=local_capture/'placement.trace'
            opts=a.output/'trace-options.json';opts.write_text(json.dumps({'os_signpost':{'dynamicTracingEnabledSubsystems':['Glade'],'recordAllProcessesInSingleProcessMode':False}}))
            trace_marker='tts-trace-ready-'+uuid.uuid4().hex+'.txt'
            appargs += ['--trace-ready-file',trace_marker]
            notification=RecordingStarted()
            command=device_trace_command(a.device,a.trace_template,opts,trace_path,notification.name,appargs,a.app_identifier)
            # MOSS generation may take more than the generic STT capture limit.
            command[command.index('--time-limit')+1]='600s'
        else:
            command=['xcrun','devicectl','device','process','launch','--device',a.device,'--terminate-existing','--console',
                '--environment-variables','{"STTCOREAI_BENCHMARK":"1"}',a.app_identifier,'--',*appargs]
        (a.output/'invocation.json').write_text(json.dumps(dict(command=command,remote_report=remote,benchmark_scope=benchmark_scope(a)),indent=2)+'\n')
        with (a.output/'console.log').open('w') as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,text=True)
            if notification:
                started=notification.wait(proc,a.output/'console.log')
                print('Instruments recording confirmed after',round(started,2),'seconds',flush=True)
                ready=a.output/'trace-ready.txt';ready.write_text('Recording started\n')
                subprocess.run(['xcrun','devicectl','device','copy','to','--device',a.device,
                    '--domain-type','appDataContainer','--domain-identifier',a.app_identifier,
                    '--source',str(ready),'--destination','Documents/'+trace_marker],
                    check=True,stdout=log,stderr=subprocess.STDOUT)
            last=0
            while proc.poll() is None:
                if time.monotonic()-last>10:
                    lines=(a.output/'console.log').read_text().splitlines()
                    if lines: print(lines[-1],flush=True)
                    last=time.monotonic()
                time.sleep(.5)
            retrieved={}
            for suffix,key in [('', 'result.json'),('.error.json','error.json'),('.progress.json','progress.json'),('.wav','audio.wav'),('.warmup.json','warmup.json')]:
                retrieved[key]=copy_from(a.device,remote+suffix,a.output/key,log,a.app_identifier)
        (a.output/'status.json').write_text(json.dumps(dict(exit=proc.returncode,retrieved=retrieved),indent=2)+'\n')
        if proc.returncode or not retrieved['result.json']: raise RuntimeError('Phone benchmark failed; see console/error report')
        report=json.loads((a.output/'result.json').read_text())
        validate_report_scope(a,report)
        if a.prepare_only: print('Prepared in',round(report['preparation_seconds'],3),'seconds');return
        if not report.get('complete') or len(report.get('runs',[])) != a.runs: raise RuntimeError('Incomplete repetitions')
        if any(not r['lifecycle']['uninterrupted_foreground'] for r in report['runs']): raise RuntimeError('Foreground interrupted; do not publish clean timing')
        if a.trace:
            if 'Device got disconnected' in (a.output/'console.log').read_text(): raise RuntimeError('Instruments disconnected; trace is invalid')
            subprocess.run(['xcrun','xctrace','export','--input',str(trace_path),'--toc','--output',str(a.output/'toc.xml')],check=True,stdout=subprocess.DEVNULL)
            for name,schema in [('signposts','os-signpost'),('ane','ane-hw-intervals'),('gpu','metal-gpu-intervals')]:
                subprocess.run(['xcrun','xctrace','export','--input',str(trace_path),'--xpath',f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]','--output',str(a.output/(name+'.xml'))],check=True,stdout=subprocess.DEVNULL)
            print(json.dumps(analyze(a.output,report),indent=2),flush=True)
            subprocess.run(['rsync','-a','--',str(trace_path),str(a.output)+'/'],check=True)
            archived=True
        runs=sorted(report['runs'],key=lambda r:r['seconds']);median=runs[len(runs)//2]
        print(benchmark_scope(a),'median:',round(median['seconds'],4),'seconds,',round(median['rtfx'],2),'RTFx',flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
        if notification:notification.close()
        if local_capture is not None:
            if archived:shutil.rmtree(local_capture)
            else:print('Unfinished local trace retained at',trace_path,file=sys.stderr)

if __name__=='__main__':main()
