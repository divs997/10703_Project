"""Bounded T4 workers for Track A study2 (smoke, two-seed validation screen, locked test)."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import modal

if Path('/root/project').exists():
    sys.path.insert(0, '/root/project')
from infra.modal_bc_pilot import PROJECT, RETRIES, remote_image, volume
from infra.modal_longer_beats import hourly_compute, rates

app = modal.App('bailandopp-track-a-study2')
ROOT = PROJECT/'runs/track_a'
RUN = 'study2'
external = ROOT/'external'
remote_image = (remote_image
                .add_local_dir(external, remote_path='/root/project/runs/track_a/external', ignore=['*.wav'])
                .add_local_dir(PROJECT/'data/track_b/aist_expanded', remote_path='/root/project/data/track_b/aist_expanded')
                .add_local_dir(PROJECT/'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test',
                               ignore=['*.wav'])
                .add_local_file(PROJECT/'reports/track_b/aist_expanded_tokens.json',
                                remote_path='/root/project/reports/track_b/aist_expanded_tokens.json')
                .add_local_file(PROJECT/'reports/track_b/finedance_test_manifest.json',
                                remote_path='/root/project/reports/track_b/finedance_test_manifest.json'))
DEFAULT_TIMEOUT = {'smoke': 1500, 'screen': 5400, 'locked': 2400}


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), retries=RETRIES,
              timeout=9600, startup_timeout=120, scaledown_window=2, max_containers=6, volumes={'/vol': volume})
def worker(stage: str, lock: str, config: str = 'configs/track_a_study2.json'):
    import os
    volume.reload()
    root = Path('/vol/runs/track_a')/RUN
    out = root/stage
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    with (out/'worker.log').open('x') as log:
        cmd = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.track_a_study2_run', str(root), stage, '--lock', lock]
        env = dict(os.environ, TRACK_A_STUDY2_CONFIG=config)
        with subprocess.Popen(cmd, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=env) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
            code = process.wait()
    volume.commit()
    if code:
        raise ValueError('Track A study2 worker failed: '+stage)
    return monotonic()-start


def retrieve(stage, binary=()):
    dest = ROOT/RUN/stage
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir('runs/track_a/'+RUN+'/'+stage):
        path = Path(entry.path)
        if path.suffix in {'.json', '.npy', '.log'} or path.name in binary:
            with (dest/path.name).open('wb') as out:
                for part in volume.read_file(entry.path):
                    out.write(part)


@app.local_entrypoint()
def main(phase: str = 'smoke', only: str = ''):
    config = 'configs/track_a_study2b.json' if phase == 'screen2' else 'configs/track_a_study2.json'
    CFG = json.loads((PROJECT/config).read_text())
    TIMEOUT = dict(CFG.get('timeouts', DEFAULT_TIMEOUT), screen_retry=9000, screen2=9000)
    # The user raised the study2 budget after the first screen; study2b records the new cap.
    CAP = json.loads((PROJECT/'configs/track_a_study2b.json').read_text())['budget_usd']
    root = ROOT/RUN
    root.mkdir(parents=True, exist_ok=True)
    lock = '{}'
    if phase == 'smoke':
        assert (PROJECT/'reports/track_a/study2/cpu_checks.json').is_file()
        assert (root/'cpu/smoke/complete.json').is_file()
        stages = ['smoke']
    elif phase in ('screen', 'screen_retry', 'screen2'):
        assert (root/'smoke/complete.json').is_file()
        stages = [a+'-'+str(s) for a in CFG['arms'] for s in CFG['seeds']]
    elif phase == 'locked':
        lock = (PROJECT/'configs/track_a_locked_study2.json').read_text()
        assert json.loads(lock) == json.loads((root/'lock.json').read_text())
        config = json.loads(lock)['config']
        CFG = json.loads((PROJECT/config).read_text())
        stages = ['locked']
    else:
        raise ValueError(phase)
    if only:
        stages = [s for s in stages if s in only.split(',')]
    timeout = TIMEOUT[phase]
    price = float(hourly_compute(rates()))
    reserve = (timeout+122)*len(stages)*price/3600
    ledger = root/('launch-'+phase+'.json')
    history = json.loads(ledger.read_text()) if ledger.exists() else []
    other = [e for p in root.glob('launch*.json') if p != ledger for e in json.loads(p.read_text())]
    cancelled = {}
    for path in root.glob('cancelled-*.json'):
        for entry in json.loads(path.read_text()):
            for name, info in entry['stages'].items():
                cancelled[entry['app_id'], name] = info['cancelled_seconds']

    def committed(entry):
        # Finished or cancelled stages count their measured seconds (+ startup/idle allowance);
        # failed or in-flight stages count their full reservation.
        total = 0.0
        for name, info in entry['stages'].items():
            seconds = info.get('seconds', cancelled.get((entry['app_id'], name)))
            span = info['timeout'] if seconds is None else seconds
            total += (span+122)*entry['hourly_usd']/3600
        return total if entry['stages'] else entry['reserved_usd']
    spent = sum(committed(e) for e in history+other)
    print('study2 committed so far: $%.2f; this launch reserves $%.2f; cap $%.2f' % (spent, reserve, CAP))
    if spent+reserve > CAP:
        raise ValueError('Cumulative study2 worker reservation %.2f + %.2f exceeds $%.2f' % (spent, reserve, CAP))
    record = dict(phase=phase, config=config, utc=datetime.now(timezone.utc).isoformat(), hourly_usd=price,
                  reserved_usd=reserve, app_id=app.app_id, stages={})
    history.append(record)

    def save():
        tmp = ledger.with_suffix('.tmp')
        tmp.write_text(json.dumps(history, indent=2)+'\n')
        tmp.replace(ledger)
    save()
    calls = []
    for stage in stages:
        call = worker.with_options(timeout=timeout).spawn(stage, lock, config)
        record['stages'][stage] = dict(call_id=call.object_id, timeout=timeout)
        save()
        calls.append((stage, call))
    failures = []
    for stage, call in calls:
        try:
            record['stages'][stage]['seconds'] = call.get()
        except Exception as exc:  # keep collecting the other stages
            record['stages'][stage]['error'] = repr(exc)[:500]
            failures.append(stage)
        save()
        try:
            retrieve(stage)
        except Exception as exc:
            record['stages'][stage]['retrieve_error'] = repr(exc)[:300]
            save()
    if phase == 'locked' and not failures:
        arm = json.loads(lock)['arm']
        for seed in CFG['seeds']:
            stage = arm+'-'+str(seed)
            dest = root/stage/'actor.pt'
            tmp = dest.with_suffix('.partial')
            checksum = hashlib.sha256()
            with tmp.open('wb') as out:
                for part in volume.read_file('runs/track_a/'+RUN+'/'+stage+'/actor.pt'):
                    out.write(part)
                    checksum.update(part)
            if checksum.hexdigest() != json.loads((dest.parent/'complete.json').read_text())['sha256']:
                raise ValueError('Retrieved checkpoint differs from training endpoint')
            tmp.replace(dest)
    if failures:
        raise ValueError('Failed stages: '+','.join(failures))
