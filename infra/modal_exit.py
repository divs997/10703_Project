"""Bounded Modal T4 launcher for Expert Iteration (ExIt). Legacy Python 3.8 / PyTorch 1.6.0+cu101 runtime.

Modes (each job = one T4 container; outputs /vol/runs/expert_iteration/<run_id>/<job>/ -> runs/expert_iteration/<run_id>/):
  smoke : GPU exactness checks + SMC/N=1 buffer throughput + training/eval throughput (tiny)
  buffer: Stage 1 SMC-8 expert buffer + Frozen N=1 + pi_0 cache on the 38 training songs
  train : one job per (arm, seed) from --config
  eval  : one job per plan job from --plan

  conda run -n 10703 modal run -m infra.modal_exit --mode buffer --run-id buffer_v1 --timeout 2400 --max-budget-usd 0.6

Spend guard: the launch is refused if (timeout + startup + idle) x jobs x hourly exceeds --max-budget-usd, or if the
cumulative ExIt ledger (runs/expert_iteration/ledger.json) plus that reservation would exceed HARD_CAP_USD.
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

HARD_CAP_USD = 5.0
STARTUP = 120
IDLE = 2
LEDGER = PROJECT / 'runs/expert_iteration/ledger.json'
VOL_ROOT = 'runs/expert_iteration'

app = modal.App('bailandopp-expert-iteration')

remote_image = image
for panel in ('validation', 'reserved_test'):
    data = Path('data/bc_exploration') / panel
    manifest = Path('reports/bc_exploration') / f'{panel}_tokens.json'
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / manifest, remote_path='/root/project/' + str(manifest))
remote_image = (
    remote_image
    .add_local_dir(PROJECT / 'data/track_b/aist_expanded', remote_path='/root/project/data/track_b/aist_expanded')
    .add_local_file(PROJECT / 'reports/track_b/aist_expanded_tokens.json',
                    remote_path='/root/project/reports/track_b/aist_expanded_tokens.json')
    .add_local_dir(PROJECT / 'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test',
                   ignore=['**/*.wav'])
    .add_local_file(PROJECT / 'reports/track_b/finedance_test_manifest.json',
                    remote_path='/root/project/reports/track_b/finedance_test_manifest.json')
    .add_local_dir(PROJECT / 'runs/expert_iteration/plans', remote_path='/root/project/runs/expert_iteration/plans')
)

PY = '/opt/legacy/bin/python'


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), timeout=7200,
              startup_timeout=STARTUP, scaledown_window=IDLE, retries=RETRIES, max_containers=10,
              volumes={'/vol': volume})
def worker(run_id: str, job: str, commands: list):
    volume.reload()
    out = Path('/vol') / VOL_ROOT / run_id / job
    out.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    code = 0
    with (out / 'worker.log').open('a') as log:
        for command in commands:
            command = [c.replace('{RUN}', f'/vol/{VOL_ROOT}/{run_id}') for c in command]
            t0 = monotonic()
            log.write(f'$ {" ".join(command)}\n')
            with subprocess.Popen(command, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(f'[{job}] {line.rstrip()}', flush=True)
                code = process.wait()
            log.write(f'# exit {code} after {monotonic() - t0:.1f}s\n')
            volume.commit()
            if code:
                break
    seconds = monotonic() - started
    volume.commit()
    return dict(seconds=seconds, code=code)


def retrieve(run_id: str, local_root: Path, prefix: str = ''):
    remote = f'{VOL_ROOT}/{run_id}' + (f'/{prefix}' if prefix else '')
    for entry in volume.listdir(remote, recursive=True):
        rel = entry.path[len(VOL_ROOT) + len(run_id) + 2:]
        name = Path(entry.path).name
        if '_runner' in entry.path or not name.endswith(('.json', '.npz', '.log')):
            continue
        dest = local_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + '.partial')
        with tmp.open('wb') as fh:
            for chunk in volume.read_file(entry.path):
                fh.write(chunk)
        tmp.replace(dest)


def _ledger():
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return dict(runs={}, total_worker_seconds=0.0, total_usd=0.0)


def build_jobs(mode, config, arms, seeds, plan, jobs_sel, extra):
    m = PY, '-u', '-m'
    if mode == 'smoke_verify':
        return {'smoke_verify': [
            [*m, 'scripts.exit_verify', '--buffer', '{RUN}/smoke/buffer', '--out', '{RUN}/smoke/verify_gpu.json']]}
    if mode == 'smoke_fp32':
        b = ['--buffer', '{RUN}/smoke/buffer', '--epochs', '1', '--skip-eval']
        return {'smoke_fp32': [
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/fp32', 'sft_head_b', '42', '--max-batches', '30'] + b,
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/fp32', 'sft_repr_b', '42', '--max-batches', '30'] + b,
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/fp32', 'dpo_head_b', '42', '--max-batches', '1'] + b,
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/fp32', 'dpo_repr_b', '42', '--max-batches', '1'] + b,
        ]}
    if mode == 'smoke':
        return {'smoke_train': [
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/train', 'sft_head_b', '42', '--epochs', '1',
             '--max-batches', '60', '--buffer', '{RUN}/smoke/buffer', '--eval-limit-songs', '1'],
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/train', 'sft_repr_b', '42', '--epochs', '1',
             '--max-batches', '60', '--buffer', '{RUN}/smoke/buffer', '--eval-limit-songs', '1'],
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/train', 'dpo_repr_b', '42', '--epochs', '1',
             '--max-batches', '2', '--buffer', '{RUN}/smoke/buffer', '--eval-limit-songs', '1'],
            [*m, 'scripts.exit_train', 'configs/exit_screen.json', '{RUN}/smoke/train', 'dpo_head_b', '42', '--epochs', '1',
             '--max-batches', '2', '--buffer', '{RUN}/smoke/buffer', '--eval-limit-songs', '1'],
            [*m, 'scripts.exit_eval', plan, '{RUN}/smoke/eval', 'frozen', '--limit-songs', '2'],
        ]}
    if mode == 'buffer':
        return {'buffer': [[*m, 'scripts.exit_buffer', config, '{RUN}/buffer'] + extra]}
    if mode == 'train':
        return {f'{a}-{s}': [[*m, 'scripts.exit_train', config, '{RUN}', a, str(s)] + extra]
                for a in arms for s in seeds}
    if mode == 'eval':
        spec = json.loads((PROJECT / plan).read_text())
        return {j: [[*m, 'scripts.exit_eval', plan, '{RUN}', j] + extra]
                for j in spec['jobs'] if not jobs_sel or j in jobs_sel}
    raise ValueError(mode)


@app.local_entrypoint()
def main(mode: str = 'smoke', config: str = '', arms: str = '', seeds: str = '42', plan: str = '', jobs: str = '',
         run_id: str = '', timeout: int = 1800, max_budget_usd: float = 0.5, extra: str = ''):
    job_cmds = build_jobs(mode, config, [a for a in arms.split(',') if a], [int(s) for s in seeds.split(',') if s],
                          plan, [j for j in jobs.split(',') if j], [e for e in extra.split(' ') if e])
    hourly = float(hourly_compute(rates()))
    ceiling = len(job_cmds) * (timeout + STARTUP + IDLE) * hourly / 3600
    ledger_all = _ledger()
    if ceiling > max_budget_usd:
        raise ValueError(f'Reservation ${ceiling:.2f} exceeds max_budget_usd=${max_budget_usd:.2f}')
    if ledger_all['total_usd'] + ceiling > HARD_CAP_USD:
        raise ValueError(f'Cumulative ExIt spend ${ledger_all["total_usd"]:.3f} + reservation ${ceiling:.2f} '
                         f'would exceed the ${HARD_CAP_USD:.2f} cap')
    run_id = run_id or f'exit_{mode}-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    local_root = PROJECT / VOL_ROOT / run_id
    local_root.mkdir(parents=True, exist_ok=True)
    launch = dict(run_id=run_id, mode=mode, config=config, plan=plan, hourly_usd=hourly, reserved_usd=ceiling,
                  timeout=timeout, jobs={j: dict(commands=c) for j, c in job_cmds.items()})
    launch_file = local_root / f'launch_{mode}_{"_".join(sorted(job_cmds))[:80]}.json'
    (launch_file).write_text(json.dumps(launch, indent=2) + '\n')
    print(f'Launching {run_id}: {len(job_cmds)} jobs, prior ExIt spend ${ledger_all["total_usd"]:.3f}, '
          f'reserved ceiling ${ceiling:.2f} (hourly ${hourly:.4f})', flush=True)
    calls = [(j, worker.with_options(timeout=timeout).spawn(run_id, j, c)) for j, c in job_cmds.items()]
    failures = []
    for j, call in calls:
        try:
            res = call.get()
            sec = res['seconds']
            launch['jobs'][j].update(seconds=sec, usd=sec * hourly / 3600, exit_code=res['code'])
            if res['code']:
                failures.append(j)
                print(f'FAILED {j}: exit {res["code"]} after {sec:.1f}s (${sec * hourly / 3600:.4f})', flush=True)
            else:
                print(f'Completed {j} in {sec:.1f}s (${sec * hourly / 3600:.4f})', flush=True)
        except Exception as exc:  # noqa: BLE001  (timeout / infrastructure: charge the full reservation)
            failures.append(j)
            launch['jobs'][j].update(error=str(exc)[:500], seconds=float(timeout), usd=timeout * hourly / 3600)
            print(f'FAILED {j}: {exc}', flush=True)
        launch_file.write_text(json.dumps(launch, indent=2) + '\n')
    try:
        retrieve(run_id, local_root)
    except Exception as exc:  # noqa: BLE001
        print(f'retrieve failed: {exc}', flush=True)
    total = sum(v.get('seconds', 0.0) for v in launch['jobs'].values())
    launch.update(total_worker_seconds=total, estimated_usd=total * hourly / 3600)
    launch_file.write_text(json.dumps(launch, indent=2) + '\n')
    ledger_all = _ledger()
    key = f'{run_id}:{mode}:' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + ':' + ','.join(sorted(job_cmds))
    ledger_all['runs'][key] = dict(seconds=total, usd=launch['estimated_usd'], jobs=list(job_cmds),
                                   failures=failures)
    ledger_all['total_worker_seconds'] = sum(r['seconds'] for r in ledger_all['runs'].values())
    ledger_all['total_usd'] = sum(r['usd'] for r in ledger_all['runs'].values())
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger_all, indent=2) + '\n')
    print(f'Finished {run_id} [{mode}]: ${launch["estimated_usd"]:.4f} (cumulative ExIt ${ledger_all["total_usd"]:.4f}); '
          f'failures={failures}', flush=True)
