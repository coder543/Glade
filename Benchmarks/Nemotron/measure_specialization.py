"""Counterbalanced, sequential Core AI per-model cache-cleared preparation.

Every sample gets a new process. The public API deletes only each tested
asset's ANE-preferred entry; lower-level Apple compiler caches may survive.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--names', nargs='+', default=['single-matched', 'dual', 'quad'])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    allowed = {'PATH','HOME','TMPDIR','USER','LOGNAME','SHELL','LANG','PWD',
               '__CF_USER_TEXT_ENCODING','DEVELOPER_DIR','SDKROOT','XDG_CACHE_HOME'}
    env = {k:v for k,v in os.environ.items() if k in allowed or k.startswith('LC_')}
    for trial in range(a.rounds):
        names = a.names[trial % len(a.names):]+a.names[:trial % len(a.names)]
        for name in names:
            for cold in [True, False]:
                label = f'{trial+1}-{name}-'+('cleared' if cold else 'cached')
                print('BEGIN', label, flush=True)
                cmd = [str(a.executable.resolve()), '--specialization-only', '--model', str(a.root/name),
                       '--output', str(a.output/(label+'.json'))]
                if cold: cmd.append('--clear-model-cache')
                with (a.output/(label+'.log')).open('w') as log:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
                report = json.loads((a.output/(label+'.json')).read_text())
                print('DONE', label, f'{report["total_preparation_seconds"]:.3f}s', flush=True)
    reports = {p.stem:json.loads(p.read_text()) for p in a.output.glob('*.json')}
    (a.output/'all-results.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__ == '__main__': main()
