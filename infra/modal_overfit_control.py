"""Bounded T4 workers for the single-condition PPO overfit control: one container per arm, train then evaluate.

Nothing here runs without an explicit budget: --cap-usd has no default, and the launch is refused when the
reservation (timeout x arms x hourly price) exceeds it. The project GPU budget was spent before this control
(AGENTS.md section 4), so the cap must be a figure the team agreed for it.

modal run -m infra.modal_overfit_control --smoke --cap-usd 0.30                        # 1 round + 8-draw evaluation
modal run --detach -m infra.modal_overfit_control --arms study2,loose --cap-usd 3.60   # 24 rounds per arm, in parallel
modal run -m infra.modal_overfit_control --retrieve-only                               # fetch results if the launcher died
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import modal

if Path('/root/project').exists():
    sys.path.insert(0, '/root/project')
from infra.modal_bc_pilot import PROJECT, remote_image, volume
from infra.modal_longer_beats import hourly_compute, rates

app = modal.App('bailandopp-overfit-control')
RUNS = PROJECT/'runs/overfit_control'
REMOTE = 'runs/overfit_control'
remote_image = (remote_image
                .add_local_dir(PROJECT/'data/track_b/aist_expanded', remote_path='/root/project/data/track_b/aist_expanded')
                .add_local_file(PROJECT/'reports/track_b/aist_expanded_tokens.json',
                                remote_path='/root/project/reports/track_b/aist_expanded_tokens.json'))
TIMEOUT = dict(full=8400, smoke=900)


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), retries=0,
              timeout=9000, startup_timeout=120, scaledown_window=2, max_containers=20, volumes={'/vol': volume})
def worker(arm: str, name: str, rounds: int, draws: int, checkpoints: str, job: str = ''):
    volume.reload()
    root = Path('/vol')/REMOTE
    out = root/name
    out.mkdir(parents=True, exist_ok=True)
    base = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.overfit_control', str(root)]
    common = (['--job', job] if job else ['--arm', arm])+['--name', name, '--gpu']
    steps = []
    if not (out/'complete.json').exists():
        steps.append(base+['train']+common+['--rounds', str(rounds)])
    steps.append(base+['eval']+common+['--actors', 'frozen', 'final', '--conditions', 'train', 'delay', 'other_start',
                                        'heldout', '--draws', str(draws), '--tag', 'final'])
    if checkpoints:
        steps.append(base+['eval']+common+['--actors']+checkpoints.split(',')+['--conditions', 'train',
                                                                               '--draws', str(draws), '--tag', 'checkpoints'])
    start = monotonic()
    code = 0
    try:
        with (out/'worker.log').open('a') as log:
            for cmd in steps:
                with subprocess.Popen(cmd, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True) as process:
                    done = 0
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line.rstrip(), flush=True)
                        if line.startswith(arm+' '):
                            # A finished round has already written training.json and state.pt atomically.
                            done += 1
                            if done % 4 == 0:
                                volume.commit()
                    code = process.wait()
                volume.commit()
                if code:
                    break
    finally:
        volume.commit()
    if code:
        raise ValueError('Overfit control worker failed: '+name)
    return monotonic()-start


def retrieve(name):
    dest = RUNS/name
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(REMOTE+'/'+name):
        path = Path(entry.path)
        if path.suffix in {'.json', '.log'} or path.name == 'actor.pt':
            with (dest/path.name).open('wb') as out:
                for part in volume.read_file(entry.path):
                    out.write(part)


@app.local_entrypoint()
def main(cap_usd: float = 0.0, arms: str = 'study2,loose', jobs: str = '', smoke: bool = False,
         checkpoints: bool = False, retrieve_only: bool = False):
    spec = json.loads((PROJECT/'configs/overfit_control.json').read_text())
    named = jobs.split(',') if jobs else []          # entries of spec['jobs']; otherwise the two primary arms
    names = named or arms.split(',')
    assert all(n in (spec['jobs'] if named else spec['arms']) for n in names)
    if retrieve_only:
        # Recovery path when the local launcher died: the workers commit to the volume on their own.
        for name in names:
            retrieve(name)
        return
    def arm_of(n):
        return spec['jobs'][n]['arm'] if named else n
    if smoke:
        first = names[0]
        plan = [(arm_of(first), 'smoke_gpu_'+first if named else 'smoke_gpu', 1, 8, '', first if named else '', TIMEOUT['smoke'])]
    else:
        every = spec['checkpoint_every']
        plan = []
        for n in names:
            rounds = spec['jobs'][n]['rounds'] if named else spec['rounds']
            marks = ','.join('r%03d' % r for r in range(every, rounds, every)) if checkpoints else ''
            # Primary arms keep the timeout they were launched with; named jobs allow 330 s per round.
            plan.append((arm_of(n), n, rounds, spec['eval']['draws'], marks, n if named else '',
                         rounds*330+1500 if named else TIMEOUT['full']))
    jobs = plan
    price = float(hourly_compute(rates()))
    reserve = sum(j[6]+122 for j in jobs)*price/3600
    print('overfit control: %d job(s), reserves $%.2f at $%.3f/h; cap $%.2f' % (len(jobs), reserve, price, cap_usd))
    if reserve > cap_usd:
        raise ValueError('Reservation $%.2f exceeds the agreed cap $%.2f' % (reserve, cap_usd))
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger = RUNS/('modal_launch_%s.json' % stamp)       # one file per launch: launches cannot overwrite each other
    record = dict(utc=stamp, app_id=app.app_id, smoke=smoke, hourly_usd=price, reserved_usd=reserve, cap_usd=cap_usd, jobs={})

    def save():
        ledger.write_text(json.dumps(record, indent=2)+'\n')
    calls = []
    for arm, name, rounds, draws, marks, job, timeout in jobs:
        call = worker.with_options(timeout=timeout).spawn(arm, name, rounds, draws, marks, job)
        record['jobs'][name] = dict(arm=arm, call_id=call.object_id, timeout=timeout, rounds=rounds)
        save()
        calls.append((name, call))
    failures = []
    for name, call in calls:
        try:
            seconds = call.get()
            record['jobs'][name].update(seconds=seconds, usd=(seconds+122)*price/3600)
        except Exception as exc:  # keep collecting the other arm
            record['jobs'][name]['error'] = repr(exc)[:500]
            failures.append(name)
        save()
        try:
            retrieve(name)
        except Exception as exc:
            record['jobs'][name]['retrieve_error'] = repr(exc)[:300]
            save()
    if failures:
        raise ValueError('Failed jobs: '+','.join(failures))
