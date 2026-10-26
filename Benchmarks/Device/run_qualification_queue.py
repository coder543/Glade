"""Run sequential qualification jobs while the disposable iOS harness stays awake.

The plan contains id/arguments plus optional transfers (source, logical destination).
Transfers and their input arguments are staged in a fresh session directory under
Documents. A separate ready marker commits each job only after copy completes.
Never replaces shared models, invalidates caches, or removes container content.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import unicodedata
import uuid

from run_device import APP


def relative(value):
    parts = value.split('/')
    if not value or value.startswith('/') or any(p in ('', '.', '..') for p in parts):
        raise ValueError('Expected a relative Documents path')
    return value


DOCUMENT_PATHS = {'--model', '--audio', '--warmup', '--verification-manifest',
                  '--tts-input', '--tts-voice-audio', '--tts-voice-codes'}


def owned_destination(queue, destination):
    destination = relative(destination)
    if not destination.startswith(queue+'/'):
        raise ValueError('Transfers must stay inside the new qualification session')
    return destination


def prepare_jobs(jobs, queue):
    """Validate all transfers before launch; existing Documents inputs remain read-only."""
    relative(queue)
    ids = [job['id'] for job in jobs]
    if not jobs or len(ids) != len({i.casefold() for i in ids}) or any(
            not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', i) for i in ids):
        raise ValueError('Plan needs distinct, safe job IDs')
    destinations = []
    for job in jobs:
        for transfer in job.get('transfers', []):
            source = Path(transfer['source'])
            if not source.exists():
                raise ValueError('Transfer source does not exist: '+str(source))
            destination = relative(transfer['destination'])
            key = unicodedata.normalize('NFC', destination).casefold()
            if any(key == old or key.startswith(old+'/') or old.startswith(key+'/')
                   for old in destinations):
                raise ValueError('Transfer destinations overlap: '+destination)
            destinations.append(key)
    result = []
    for job in jobs:
        arguments = list(job['arguments'])
        index = 0
        while index < len(arguments):
            option = arguments[index]
            if option in DOCUMENT_PATHS:
                if index+1 >= len(arguments):
                    raise ValueError('Missing path for '+option)
                value = relative(arguments[index+1])
                key = unicodedata.normalize('NFC', value).casefold()
                if any(key == dest or key.startswith(dest+'/') or dest.startswith(key+'/')
                       for dest in destinations):
                    arguments[index+1] = queue+'/inputs/'+value
                index += 2
            else:
                index += 1
        transfers = [dict(source=t['source'], destination=owned_destination(
            queue, queue+'/inputs/'+relative(t['destination']))) for t in job.get('transfers', [])]
        result.append(dict(id=job['id'], arguments=arguments, transfers=transfers))
    return result


def terminal_status(status, job_id):
    if status.get('id') != job_id:
        raise ValueError('Qualification acknowledgement has the wrong job identity')
    if status.get('state') not in ('running', 'complete', 'failed', 'rejected'):
        raise ValueError('Unknown qualification acknowledgement state')
    return status['state'] != 'running'


def run(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,47}', args.queue):
        raise ValueError('Invalid queue prefix')
    args.queue += "-"+uuid.uuid4().hex
    jobs = prepare_jobs(json.loads(args.plan.read_text()), args.queue)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'session.json').write_text(json.dumps(dict(queue=args.queue))+'\n')
    (args.output/'plan.json').write_text(json.dumps(jobs, indent=2)+'\n')
    base = ['xcrun', 'devicectl', 'device']
    domain = ['--device', args.device, '--domain-type', 'appDataContainer', '--domain-identifier', APP]
    results = []
    with (args.output/'transfer.log').open('w') as transfers, (args.output/'console.log').open('w') as console:
        def to_device(source, destination):
            destination = owned_destination(args.queue, destination)
            subprocess.run(base+['copy', 'to', *domain, '--source', str(source.resolve()),
                '--destination', 'Documents/'+relative(destination)], check=True,
                stdout=transfers, stderr=subprocess.STDOUT)

        def from_device(source, destination):
            return subprocess.run(base+['copy', 'from', *domain, '--source', 'Documents/'+relative(source),
                '--destination', str(destination)], stdout=transfers,
                stderr=subprocess.STDOUT).returncode == 0

        worker = subprocess.Popen(base+['process', 'launch', '--device', args.device,
            '--terminate-existing', '--console', '--json-output', str(args.output/'launch.json'), '--environment-variables', '{"STTCOREAI_BENCHMARK":"1"}',
            APP, '--', '--run-benchmark', '--benchmark-queue', args.queue, '--exit-after-run'],
            stdout=console, stderr=subprocess.STDOUT)
        try:
            for job in jobs:
                job_root = args.output/job['id']
                job_root.mkdir()
                for transfer in job.get('transfers', []):
                    to_device(Path(transfer['source']), transfer['destination'])
                payload = job_root/'job.json'
                payload.write_text(json.dumps({k: job[k] for k in ('id', 'arguments')})+'\n')
                remote = args.queue+'/'+job['id']+'.job.json'
                to_device(payload, remote)
                marker = job_root/'ready'
                marker.write_text('ready\n')
                to_device(marker, remote+'.ready')
                print('START', job['id'], flush=True)
                started = time.monotonic()
                last_progress = None
                while time.monotonic()-started < args.timeout:
                    if worker.poll() is not None:
                        raise RuntimeError('Benchmark process exited during '+job['id']+'; reports/console preserved')
                    report = args.queue+'/'+job['id']+'.json'
                    status_file = job_root/'status.json'
                    if from_device(remote+'.status.json', status_file):
                        status = json.loads(status_file.read_text())
                        if terminal_status(status, job['id']):
                            def required(remote, local):
                                for attempt in range(3):
                                    if from_device(remote, local):
                                        return
                                raise RuntimeError('Required qualification artifact not retrieved: '+remote)
                            if status['state'] == 'complete':
                                required(report, job_root/'result.json')
                                measured = json.loads((job_root/'result.json').read_text())
                                if measured.get('complete') is not True:
                                    raise RuntimeError('Report is incomplete for '+job['id'])
                                options = job['arguments']
                                if '--prepare-only' not in options:
                                    repetitions = int(options[options.index('--runs')+1]) if '--runs' in options else 3
                                    if len(measured.get('runs', [])) != repetitions:
                                        raise RuntimeError('Report has wrong repetition count: '+job['id'])
                                    if '--tts-family' in options:
                                        required(report+'.wav', job_root/'result.wav')
                            optional = {}
                            for suffix in ('.error.json', '.progress.json', '.preparation.json', '.warmup.json', '.stages.json'):
                                optional[suffix] = from_device(report+suffix, job_root/('result.json'+suffix))
                            results.append(dict(**status, optional_artifacts=optional))
                            (args.output/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
                            print(status['state'].upper(), job['id'], status.get('error', ''), flush=True)
                            break
                    progress_file = job_root/'progress.json'
                    if from_device(report+'.progress.json', progress_file):
                        progress = json.loads(progress_file.read_text())
                        if progress != last_progress:
                            print(job['id'], json.dumps(progress, separators=(',', ':')), flush=True)
                            last_progress = progress
                    time.sleep(15)
                else:
                    raise TimeoutError('Qualification job timed out: '+job['id'])
            if args.keep_awake and all(item['state'] == 'complete' for item in results):
                print('All reports retrieved; keeping the harness awake until the next benchmark launch', flush=True)
                worker.wait()
                return
            marker = args.output/'stop'
            marker.write_text('stop\n')
            to_device(marker, args.queue+'/stop')
            worker.wait(timeout=60)
            if worker.returncode:
                raise RuntimeError('Qualification worker exited unsuccessfully')
        finally:
            if worker.poll() is None:
                launch = args.output/'launch.json'
                try:
                    if launch.exists():
                        pid = json.loads(launch.read_text()).get('result', {}).get('process', {}).get('processIdentifier')
                        if isinstance(pid, int) and pid > 0:
                            subprocess.run(base+['process', 'terminate', '--device', args.device, '--pid', str(pid)],
                                stdout=transfers, stderr=subprocess.STDOUT, timeout=20)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait(timeout=10)

    if any(item['state'] != 'complete' for item in results):
        raise RuntimeError('One or more qualification jobs failed; see summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--queue', required=True, help='Documents queue prefix (a unique session suffix is appended)')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keep-awake', action='store_true', help='After successful jobs, wait in the foreground until the next launch')
    parser.add_argument('--timeout', type=float, default=7200, help='Per-job seconds, including specialization')
    run(parser.parse_args())
