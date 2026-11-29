"""Bounded T4 workers for the fixed BC pilot. Only evaluation reads held-out records."""
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import modal

if Path('/root/project').exists():
    sys.path.insert(0, '/root/project')

from infra.modal_app import PROJECT, RETRIES, image, volume
from infra.modal_longer_beats import hourly_compute, rates

app = modal.App('bailandopp-bc-pilot')
remote_image = image
for panel, folder in [('adaptation', 'demonstrations'), ('validation', 'validation'),
                      ('reserved_test', 'reserved_test')]:
    data = Path('data/bc_exploration') / folder
    manifest = Path('reports/bc_exploration') / (panel + '_tokens.json')
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / manifest, remote_path='/root/project/' + str(manifest))

TIMEOUT = {'bc': 600, 'rl': 3000, 'rl_plus_bc': 3300, 'evaluation': 1800}
STARTUP = 90
IDLE = 2


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192),
              timeout=3300, startup_timeout=STARTUP, scaledown_window=IDLE,
              retries=RETRIES, max_containers=6, volumes={'/vol': volume})
def worker(run_id: str, stage: str):
    volume.reload()
    root = Path('/vol/runs') / run_id
    output = root / stage
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with (output / 'worker.log').open('x') as log:
        command = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.run_bc_pilot', str(root), stage]
        with subprocess.Popen(command, cwd='/root/project', stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
            code = process.wait()
    seconds = monotonic() - started
    volume.commit()
    if code:
        raise ValueError(f'{stage} failed with exit {code}')
    return seconds


def retrieve(run_id, stage, root):
    remote = f'runs/{run_id}/{stage}'
    dest = root / stage
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(remote):
        name = Path(entry.path).name
        if name.endswith(('.json', '.npy', '.log', '.pt')):
            tmp = dest / (name + '.partial')
            with tmp.open('wb') as output:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    output.write(chunk)
            tmp.replace(dest / name)


@app.local_entrypoint()
def main():
    cfg = json.loads((PROJECT / 'configs/bc_pilot.json').read_text())
    training = [(f'{arm}-{seed}', TIMEOUT[arm]) for arm, seed in product(cfg['arms'], cfg['seeds'])]
    hourly = float(hourly_compute(rates()))
    max_seconds = sum(t for _, t in training) + TIMEOUT['evaluation'] + (len(training)+1)*(STARTUP+IDLE)
    ceiling = max_seconds * hourly / 3600
    if ceiling > 4:
        raise ValueError('Worker reservation exceeds $4.00 compute')
    run_id = 'bc-pilot-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root = PROJECT / 'runs/bc_pilot' / run_id
    root.mkdir(parents=True)
    ledger = dict(run_id=run_id, hourly_usd=hourly, max_worker_compute_usd=ceiling, stages={})

    def save():
        (root / 'launch.json').write_text(json.dumps(ledger, indent=2) + '\n')

    def launch(stage, timeout):
        call = worker.with_options(timeout=timeout).spawn(run_id, stage)
        ledger['stages'][stage] = dict(call_id=call.object_id, timeout=timeout)
        save()
        return call

    print(f'{run_id} worker compute reservation ${ceiling:.2f}', flush=True)
    calls = [(stage, launch(stage, timeout)) for stage, timeout in training]
    for stage, call in calls:
        ledger['stages'][stage]['seconds'] = call.get()
        save()
    call = launch('evaluation', TIMEOUT['evaluation'])
    ledger['stages']['evaluation']['seconds'] = call.get()
    save()
    for stage in ledger['stages']:
        retrieve(run_id, stage, root)
