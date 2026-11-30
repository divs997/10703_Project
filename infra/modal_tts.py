"""Bounded Modal T4 launcher for test-time search (Best-of-N / SMC). Zero training, isolated outputs.

modal run -m infra.modal_tts --config configs/tts_smoke.json --stages smoke --policies frozen --max-budget-usd 0.5
Each (stage, policy) pair runs in its own T4 container. Outputs land in runs/test_time_search/<run_id>/.
A cumulative spend ledger is kept at runs/test_time_search/ledger.json.
"""
from __future__ import annotations

from datetime import datetime, timezone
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

app = modal.App('bailandopp-test-time-search')

remote_image = image
for panel, folder in [('adaptation', 'demonstrations'), ('validation', 'validation'), ('reserved_test', 'reserved_test')]:
    data = Path('data/bc_exploration') / folder
    manifest = Path('reports/bc_exploration') / f'{panel}_tokens.json'
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / manifest, remote_path='/root/project/' + str(manifest))
remote_image = (
    remote_image
    .add_local_dir(PROJECT / 'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test')
    .add_local_file(PROJECT / 'reports/track_b/finedance_test_manifest.json',
                    remote_path='/root/project/reports/track_b/finedance_test_manifest.json')
)

STARTUP = 90
IDLE = 2
LEDGER = PROJECT / 'runs/test_time_search/ledger.json'


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), timeout=3600,
              startup_timeout=STARTUP, scaledown_window=IDLE, retries=RETRIES, max_containers=6,
              volumes={'/vol': volume})
def worker(run_id: str, config_rel: str, stage: str, policy: str, verify: bool = False):
    volume.reload()
    root = Path('/vol/runs/test_time_search') / run_id
    out = root / stage / policy
    out.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    commands = []
    if verify:
        commands.append(['/opt/legacy/bin/python', '-u', '-m', 'scripts.tts_verify_cpu', '--gpu',
                         '--out', str(out / 'gpu_verification.json')])
    commands.append(['/opt/legacy/bin/python', '-u', '-m', 'scripts.tts_run', config_rel, str(root), stage, policy])
    code = 0
    with (out / 'worker.log').open('w') as log:
        for command in commands:
            with subprocess.Popen(command, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(f'[{stage}/{policy}] {line.rstrip()}', flush=True)
                code = process.wait()
            if code:
                break
    seconds = monotonic() - started
    volume.commit()
    if code:
        raise ValueError(f'{stage}/{policy} failed with exit {code}')
    return seconds


def retrieve(run_id: str, stage: str, policy: str, local_root: Path):
    remote = f'runs/test_time_search/{run_id}/{stage}/{policy}'
    dest = local_root / stage / policy
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(remote):
        name = Path(entry.path).name
        if name.endswith(('.json', '.npy', '.log')):
            tmp = dest / (name + '.partial')
            with tmp.open('wb') as fh:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    fh.write(chunk)
            tmp.replace(dest / name)


def _ledger():
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return dict(runs={}, total_worker_seconds=0.0, total_usd=0.0)


@app.local_entrypoint()
def main(config: str = 'configs/tts_smoke.json', stages: str = 'smoke', policies: str = 'frozen',
         max_budget_usd: float = 0.5, timeout: int = 1800, run_id: str = '', verify: bool = False):
    cfg = json.loads((PROJECT / config).read_text())
    stage_list = [s for s in stages.split(',') if s]
    policy_list = [p for p in policies.split(',') if p]
    for s in stage_list:
        if s not in cfg['stages']:
            raise ValueError(f'Unknown stage {s}')
        if any(p in ('reserved_test', 'finedance_test') for p in cfg['stages'][s]['panels']) and not cfg.get('allow_test'):
            raise ValueError('Refusing locked test panels: config allow_test is false')
    for p in policy_list:
        if p not in cfg['policies']:
            raise ValueError(f'Unknown policy {p}')
    jobs = [(s, p) for s in stage_list for p in policy_list]
    hourly = float(hourly_compute(rates()))
    ceiling = len(jobs) * (timeout + STARTUP + IDLE) * hourly / 3600
    if ceiling > max_budget_usd:
        raise ValueError(f'Reservation ${ceiling:.2f} exceeds max_budget_usd=${max_budget_usd:.2f}')
    ledger_all = _ledger()
    run_id = run_id or f'{cfg.get("study", "tts")}-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    local_root = PROJECT / 'runs/test_time_search' / run_id
    local_root.mkdir(parents=True, exist_ok=True)
    ledger = dict(run_id=run_id, config=config, hourly_usd=hourly, reserved_usd=ceiling, jobs={})
    (local_root / 'launch.json').write_text(json.dumps(ledger, indent=2) + '\n')
    print(f'Launching {run_id}: {len(jobs)} jobs, prior spend ${ledger_all["total_usd"]:.3f}, '
          f'reserved ceiling ${ceiling:.2f}', flush=True)
    calls = [((s, p), worker.with_options(timeout=timeout).spawn(run_id, config, s, p, verify and s == stage_list[0])) for s, p in jobs]
    failures = []
    for (s, p), call in calls:
        key = f'{s}/{p}'
        try:
            sec = call.get()
            ledger['jobs'][key] = dict(seconds=sec, usd=sec * hourly / 3600)
            print(f'Completed {key} in {sec:.1f}s (${sec * hourly / 3600:.4f})', flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append(key)
            ledger['jobs'][key] = dict(error=str(exc)[:500], seconds=float(timeout))
            print(f'FAILED {key}: {exc}', flush=True)
        try:
            retrieve(run_id, s, p, local_root)
        except Exception as exc:  # noqa: BLE001
            print(f'retrieve failed for {key}: {exc}', flush=True)
    total = sum(j.get('seconds', 0.0) for j in ledger['jobs'].values())
    ledger.update(total_worker_seconds=total, estimated_usd=total * hourly / 3600)
    (local_root / 'launch.json').write_text(json.dumps(ledger, indent=2) + '\n')
    ledger_all = _ledger()  # re-read: concurrent launches may have finished meanwhile
    ledger_all['runs'][run_id] = dict(seconds=total, usd=ledger['estimated_usd'], config=config, stages=stage_list,
                                      policies=policy_list)
    ledger_all['total_worker_seconds'] = sum(r['seconds'] for r in ledger_all['runs'].values())
    ledger_all['total_usd'] = sum(r['usd'] for r in ledger_all['runs'].values())
    LEDGER.write_text(json.dumps(ledger_all, indent=2) + '\n')
    print(f'Finished {run_id}: ${ledger["estimated_usd"]:.4f} (cumulative ${ledger_all["total_usd"]:.4f}); '
          f'failures={failures}', flush=True)
