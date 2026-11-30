"""Bounded Modal T4 launcher for the zero-training diagnostics study (read-only w.r.t. all earlier phases).

Each plan job (one locked endpoint x its evaluation conditions) runs in its own T4 container with the legacy
PyTorch 1.6.0+cu101 runtime. Checkpoints are read from the shared volume and hash-verified by the worker.
Outputs: /vol/runs/diagnostics/<run_id>/<job>/  ->  runs/diagnostics/<run_id>/<job>/

  conda run --no-capture-output -n 10703 modal run -m infra.modal_diag --plan runs/diagnostics/plan_v1.json \
      --max-budget-usd 2.5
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

app = modal.App('bailandopp-diagnostics')

remote_image = image
for panel, folder in [('validation', 'validation'), ('reserved_test', 'reserved_test')]:
    data = Path('data/bc_exploration') / folder
    manifest = Path('reports/bc_exploration') / f'{panel}_tokens.json'
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / manifest, remote_path='/root/project/' + str(manifest))
remote_image = (
    remote_image
    .add_local_dir(PROJECT / 'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test',
                   ignore=['**/*.wav'])
    .add_local_file(PROJECT / 'reports/track_b/finedance_test_manifest.json',
                    remote_path='/root/project/reports/track_b/finedance_test_manifest.json')
    .add_local_dir(PROJECT / 'runs/diagnostics/features', remote_path='/root/project/runs/diagnostics/features')
    .add_local_dir(PROJECT / 'runs/diagnostics/plans', remote_path='/root/project/runs/diagnostics/plans')
)

STARTUP = 120
IDLE = 2
SEC_PER_ROLLOUT = 2.0        # conservative T4 reservation (150-action rollout incl. dual-head KL + scoring)
LOAD_SECONDS = 120


def job_seconds(plan: dict, job: str) -> float:
    total = LOAD_SECONDS + 30.0  # teacher-forced pass
    for c in plan['jobs'][job]['conditions']:
        if c['name'] == 'repro_locked':
            total += 48 * SEC_PER_ROLLOUT
            continue
        songs = len(plan['panels'][c['panel']][:c.get('limit_songs') or None])
        frac = 1.0 if c['panel'] == 'reserved_test' else 88 / 150
        total += songs * len(plan['starts']) * c['draws'] * SEC_PER_ROLLOUT * frac
    return total


@app.function(
    image=remote_image,
    gpu='T4',
    cpu=(2, 2),
    memory=(8192, 8192),
    timeout=5400,
    startup_timeout=STARTUP,
    scaledown_window=IDLE,
    retries=RETRIES,
    max_containers=8,
    volumes={'/vol': volume},
)
def worker(run_id: str, plan_rel: str, job: str):
    volume.reload()
    root = Path('/vol/runs/diagnostics') / run_id
    output = root / job
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    command = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.diag_eval', plan_rel, str(root), job]
    with (output / 'worker.log').open('w') as log:
        with subprocess.Popen(command, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{job}] {line.rstrip()}', flush=True)
            code = process.wait()
    seconds = monotonic() - started
    volume.commit()
    if code:
        raise ValueError(f'{job} failed with exit {code}')
    return seconds


def retrieve(run_id: str, job: str, local_root: Path):
    remote = f'runs/diagnostics/{run_id}/{job}'
    dest = local_root / job
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(remote):
        name = Path(entry.path).name
        if name.endswith(('.json', '.npz', '.log')):
            tmp = dest / (name + '.partial')
            with tmp.open('wb') as out:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    out.write(chunk)
            tmp.replace(dest / name)


@app.local_entrypoint()
def main(plan: str = 'runs/diagnostics/plans/plan_v1.json', max_budget_usd: float = 2.5, run_id: str = '',
         jobs: str = ''):
    plan_path = PROJECT / plan
    spec = json.loads(plan_path.read_text())
    selected = [j for j in spec['jobs'] if not jobs or j in jobs.split(',')]
    hourly = float(hourly_compute(rates()))
    timeouts = {j: int(max(600, 1.5 * job_seconds(spec, j))) for j in selected}
    expected = sum(job_seconds(spec, j) + STARTUP / 2 for j in selected) * hourly / 3600
    ceiling = sum(t + STARTUP + IDLE for t in timeouts.values()) * hourly / 3600
    print(f'Plan {plan}: {len(selected)} jobs, expected ${expected:.2f}, timeout ceiling ${ceiling:.2f} '
          f'(hourly ${hourly:.4f})', flush=True)
    if expected > max_budget_usd:
        raise ValueError(f'Expected cost ${expected:.2f} exceeds max_budget_usd=${max_budget_usd:.2f}')

    run_id = run_id or f'diag_{spec["tag"]}-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    local_root = PROJECT / 'runs/diagnostics' / run_id
    local_root.mkdir(parents=True, exist_ok=True)
    ledger_path = local_root / 'launch.json'
    ledger = dict(run_id=run_id, plan=plan, hourly_usd=hourly, expected_usd=expected, ceiling_usd=ceiling, jobs={})

    def save():
        ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')

    calls = []
    for j in selected:
        call = worker.with_options(timeout=timeouts[j]).spawn(run_id, plan, j)
        ledger['jobs'][j] = dict(call_id=call.object_id, timeout=timeouts[j])
        calls.append((j, call))
    save()
    for j, call in calls:
        try:
            sec = call.get()
            ledger['jobs'][j]['seconds'] = sec
            print(f'Completed {j} in {sec:.1f}s (${sec * hourly / 3600:.4f})', flush=True)
        except Exception as exc:  # keep collecting the others; record failure
            ledger['jobs'][j]['error'] = repr(exc)
            print(f'FAILED {j}: {exc!r}', flush=True)
        save()
        retrieve(run_id, j, local_root)
    total = sum(v.get('seconds', 0.0) for v in ledger['jobs'].values())
    ledger['total_worker_seconds'] = total
    ledger['estimated_compute_usd'] = total * hourly / 3600
    save()
    print(f'Finished {run_id}: worker seconds={total:.1f}, estimated compute=${ledger["estimated_compute_usd"]:.4f}',
          flush=True)
