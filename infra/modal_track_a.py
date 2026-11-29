"""Bound and record Track A T4 calls across smoke, validation, replication and test."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import modal

if Path('/root/project').exists():
    sys.path.insert(0,'/root/project')
from infra.modal_bc_pilot import PROJECT, RETRIES, remote_image, volume
from infra.modal_longer_beats import hourly_compute, rates
from scripts.track_a_protocol import run_id

app = modal.App('bailandopp-track-a')
ROOT = PROJECT/'runs/track_a'
RUN = run_id()
external = ROOT/'external'
if external.is_dir() and (external/'manifest.json').exists():
    remote_image = remote_image.add_local_dir(external,remote_path='/root/project/runs/track_a/external',
                                               ignore=['*.wav'])
TIMEOUT = {'smoke': 450, 'validation': 2400, 'replicate': 2400, 'short': 2400, 'locked': 1200}


@app.function(image=remote_image,gpu='T4',cpu=(2,2),memory=(8192,8192),retries=RETRIES,
              timeout=3000,startup_timeout=120,scaledown_window=2,max_containers=4,volumes={'/vol':volume})
def worker(study: str, stage: str, lock: str):
    volume.reload()
    root = Path('/vol/runs/track_a')/study
    out = root/stage
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    with (out/'worker.log').open('x') as log:
        cmd = ['/opt/legacy/bin/python','-u','-m','scripts.track_a_run',str(root),stage,'--lock',lock]
        with subprocess.Popen(cmd,cwd='/root/project',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(),flush=True)
            code = process.wait()
    volume.commit()
    if code:
        raise ValueError('Track A worker failed: '+stage)
    return monotonic()-start


def retrieve(stage):
    dest = ROOT/RUN/stage
    dest.mkdir(parents=True,exist_ok=True)
    for entry in volume.listdir('runs/track_a/'+RUN+'/'+stage):
        path = Path(entry.path)
        if path.suffix in {'.json','.npy','.log'}:
            with (dest/path.name).open('wb') as out:
                for part in volume.read_file(entry.path):
                    out.write(part)


@app.local_entrypoint()
def main(phase: str='smoke'):
    cfg = json.loads((PROJECT/'configs/track_a_study.json').read_text())
    root = ROOT/RUN
    root.mkdir(parents=True,exist_ok=True)
    lock = '{}'
    if phase == 'smoke':
        assert (PROJECT/'reports/track_a/cpu_checks.json').is_file()
        stages = ['smoke']
    elif phase == 'short':
        assert json.loads((root/'scale_decision.json').read_text())['scale']
        assert (ROOT/'cpu/short-smoke/complete.json').is_file()
        short = json.loads((PROJECT/'configs/track_a_short.json').read_text())
        stages = [a+'-'+str(s) for a in short['arms'] for s in cfg['seeds']]
    elif phase in ('validation','replicate'):
        assert (root/'smoke/complete.json').is_file()
        seed = cfg['screen_seed'] if phase=='validation' else cfg['seeds'][1]
        stages = [arm+'-'+str(seed) for arm in cfg['arms']]
    else:
        lock = (root/'lock.json').read_text()
        arm = json.loads(lock)['arm']
        stages = ['locked-'+a for a in ['selected','bc','rl','rl_plus_bc']]
        if phase=='locked':
            assert (root/(arm+'-43')/'complete.json').is_file() and (external/'manifest.json').is_file()
    timeout = TIMEOUT[phase]
    price = float(hourly_compute(rates()))
    reserve = (timeout+122)*len(stages)*price/3600
    ledger = root/('launch-'+phase+'.json')
    history = json.loads(ledger.read_text()) if ledger.exists() else []
    other = [entry for path in root.glob('launch*.json') if path!=ledger for entry in json.loads(path.read_text())]
    if sum(x['reserved_usd'] for x in history+other)+reserve > 14:
        raise ValueError('Cumulative worker reservation exceeds Track A cap')
    record = dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),hourly_usd=price,
                  reserved_usd=reserve,app_id=app.app_id,stages={})
    history.append(record)
    def save():
        tmp = ledger.with_suffix('.tmp')
        tmp.write_text(json.dumps(history,indent=2)+'\n')
        tmp.replace(ledger)
    save()
    calls = []
    for stage in stages:
        call = worker.with_options(timeout=timeout).spawn(RUN,stage,lock)
        record['stages'][stage] = dict(call_id=call.object_id,timeout=timeout)
        save()
        calls.append((stage,call))
    for stage,call in calls:
        record['stages'][stage]['seconds'] = call.get()
        save()
        retrieve(stage)
    if phase == 'locked':
        for seed in cfg['seeds']:
            stage = arm+'-'+str(seed)
            dest = root/stage/'actor.pt'
            tmp = dest.with_suffix('.partial')
            checksum = hashlib.sha256()
            with tmp.open('wb') as out:
                for part in volume.read_file('runs/track_a/'+RUN+'/'+stage+'/actor.pt'):
                    out.write(part)
                    checksum.update(part)
            if checksum.hexdigest()!=json.loads((dest.parent/'complete.json').read_text())['sha256']:
                raise ValueError('Retrieved checkpoint differs from training endpoint')
            tmp.replace(dest)
