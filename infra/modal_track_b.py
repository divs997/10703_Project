"""Bounded Modal T4 launcher for Track B experiments (strictly isolated from bc_pilot and Track A)."""
from __future__ import annotations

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

app = modal.App('bailandopp-track-b')

# Build Track B remote image extending the shared base image with Track B staged data + pilot panels
remote_image = image
for panel, folder in [
    ('adaptation', 'demonstrations'),
    ('validation', 'validation'),
    ('reserved_test', 'reserved_test'),
]:
    data = Path('data/bc_exploration') / folder
    manifest = Path('reports/bc_exploration') / f'{panel}_tokens.json'
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / manifest, remote_path='/root/project/' + str(manifest))

# Add Track B expanded AIST++ pool (38 MB) and FineDance external test panel (15 MB) + manifests
remote_image = (
    remote_image
    .add_local_dir(PROJECT / 'data/track_b/aist_expanded', remote_path='/root/project/data/track_b/aist_expanded')
    .add_local_dir(PROJECT / 'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test')
    .add_local_file(PROJECT / 'reports/track_b/aist_expanded_tokens.json',
                    remote_path='/root/project/reports/track_b/aist_expanded_tokens.json')
    .add_local_file(PROJECT / 'reports/track_b/finedance_test_manifest.json',
                    remote_path='/root/project/reports/track_b/finedance_test_manifest.json')
)

# Also optionally bundle baseline bc-42 & bc-43 checkpoints (read-only) for exact FineDance & video comparison
BC_PILOT_DIR = PROJECT / 'runs/bc_pilot/bc-pilot-20261128T204458712468Z'
for _seed in (42, 43):
    _ckpt = BC_PILOT_DIR / f'bc-{_seed}/actor.pt'
    if _ckpt.exists():
        remote_image = remote_image.add_local_file(
            _ckpt,
            remote_path=f'/root/project/assets/track_b_ref_bc{_seed}.pt',
        )

STARTUP = 90
IDLE = 2


def _stage_timeout(algo: str, rounds: int) -> int:
    if algo == 'bc_expanded_kl':
        return max(600, rounds * 15)
    return max(2400, min(5400, (rounds + 6) * 110))


@app.function(
    image=remote_image,
    gpu='T4',
    cpu=(2, 2),
    memory=(8192, 8192),
    timeout=5400,
    startup_timeout=STARTUP,
    scaledown_window=IDLE,
    retries=RETRIES,
    max_containers=6,
    volumes={'/vol': volume},
)
def worker(run_id: str, config_rel: str, stage: str, extra_ckpts: list[str] = []):
    volume.reload()
    root = Path('/vol/runs/track_b') / run_id
    output = root / stage
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    command = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.track_b_train', config_rel, str(root), stage]
    for item in extra_ckpts:
        command.extend(['--extra-ckpt', item])
    with (output / 'worker.log').open('w') as log:
        with subprocess.Popen(
            command, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{stage}] {line.rstrip()}', flush=True)
            code = process.wait()
    seconds = monotonic() - started
    volume.commit()
    if code:
        raise ValueError(f'{stage} failed with exit {code}')
    return seconds


def retrieve(run_id: str, stage: str, local_root: Path):
    remote = f'runs/track_b/{run_id}/{stage}'
    dest = local_root / stage
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(remote):
        name = Path(entry.path).name
        if name.endswith(('.json', '.npy', '.log', '.pt')):
            tmp = dest / (name + '.partial')
            with tmp.open('wb') as out:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    out.write(chunk)
            tmp.replace(dest / name)


@app.local_entrypoint()
def main(
    config: str = 'configs/track_b_val_ablation.json',
    eval_stage: str = 'validation_eval',
    max_budget_usd: float = 6.0,
    include_ref_bc42: bool = False,
    run_id: str = '',
    skip_train: bool = False,
):
    cfg_path = PROJECT / config
    cfg = json.loads(cfg_path.read_text())
    if eval_stage == 'locked_test_eval' and not cfg.get('allow_test', False):
        raise ValueError('Refusing locked_test_eval when config allow_test is false!')

    training = []
    if not skip_train:
        for arm_name, arm_cfg in cfg['arms'].items():
            for seed in cfg['seeds']:
                t_out = _stage_timeout(arm_cfg['algo'], int(arm_cfg.get('rounds', cfg['rounds'])))
                training.append((f'{arm_name}-{seed}', t_out))

    eval_timeout = 3600 if eval_stage == 'locked_test_eval' else 1200
    hourly = float(hourly_compute(rates()))
    max_seconds = sum(t for _, t in training) + eval_timeout + (len(training) + 1) * (STARTUP + IDLE)
    ceiling = max_seconds * hourly / 3600
    if ceiling > max_budget_usd:
        raise ValueError(f'Worker reservation ${ceiling:.2f} exceeds max_budget_usd=${max_budget_usd:.2f}')

    if not run_id:
        study = cfg.get('study', 'track_b')
        run_id = f'{study}-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')

    local_root = PROJECT / 'runs/track_b' / run_id
    local_root.mkdir(parents=True, exist_ok=True)
    ledger_path = local_root / 'launch.json'
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
    else:
        ledger = dict(
            run_id=run_id,
            config=config,
            eval_stage=eval_stage,
            hourly_usd=hourly,
            max_worker_compute_usd=ceiling,
            stages={},
        )

    def save():
        ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')

    def launch(stage, timeout, extra_ckpts=()):
        call = worker.with_options(timeout=timeout).spawn(run_id, config, stage, list(extra_ckpts))
        ledger['stages'][stage] = dict(call_id=call.object_id, timeout=timeout)
        save()
        return call

    print(f'Launching {run_id}: {len(training)} training workers + {eval_stage} '
          f'(hourly=${hourly:.4f}, reserved ceiling=${ceiling:.2f})', flush=True)

    if training:
        calls = [(stage, launch(stage, t_out)) for stage, t_out in training]
        for stage, call in calls:
            sec = call.get()
            ledger['stages'][stage]['seconds'] = sec
            save()
            print(f'Completed {stage} in {sec:.1f}s (${sec * hourly / 3600:.4f})', flush=True)
            retrieve(run_id, stage, local_root)

    extra_ckpts = (
        [
            'bc_pilot-42=/root/project/assets/track_b_ref_bc42.pt',
            'bc_pilot-43=/root/project/assets/track_b_ref_bc43.pt',
        ]
        if include_ref_bc42 else []
    )
    eval_call = launch(eval_stage, eval_timeout, extra_ckpts=extra_ckpts)
    eval_sec = eval_call.get()
    ledger['stages'][eval_stage]['seconds'] = eval_sec
    total_sec = sum(v.get('seconds', 0.0) for v in ledger['stages'].values())
    ledger['total_worker_seconds'] = total_sec
    ledger['estimated_compute_usd'] = total_sec * hourly / 3600
    save()
    retrieve(run_id, eval_stage, local_root)
    print(f'Finished {run_id}! Total worker seconds={total_sec:.1f}s, '
          f'estimated compute=${ledger["estimated_compute_usd"]:.4f} -> {local_root}', flush=True)
