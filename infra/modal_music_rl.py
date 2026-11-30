"""Bounded Modal T4 launcher for the musicality-RL study (legacy Python 3.8 / PyTorch 1.6.0+cu101 worker).

Isolation: reads Track B / bc_exploration data read-only; writes only to the Modal volume path
runs/musicality_rl/<run_id>/ and locally to runs/musicality_rl/<run_id>/.

Examples:
  # validation screen: train every arm x seed in the config, then CRN-evaluate on validation + val_ext
  conda run --no-capture-output -n 10703 modal run -m infra.modal_music_rl --config configs/music_rl_screen.json \
      --panels validation,val_ext --max-budget-usd 4.0
  # evaluation only (existing run), selected endpoints, locked test panels (config must set allow_test)
  conda run --no-capture-output -n 10703 modal run -m infra.modal_music_rl --config configs/music_rl_final.json \
      --run-id <id> --skip-train --panels reserved_test,finedance_test --max-budget-usd 2.0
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

app = modal.App('bailandopp-music-rl')

remote_image = image
for folder, manifest in [('validation', 'validation'), ('reserved_test', 'reserved_test')]:
    data = Path('data/bc_exploration') / folder
    man = Path('reports/bc_exploration') / f'{manifest}_tokens.json'
    remote_image = remote_image.add_local_dir(PROJECT / data, remote_path='/root/project/' + str(data))
    remote_image = remote_image.add_local_file(PROJECT / man, remote_path='/root/project/' + str(man))
remote_image = (
    remote_image
    .add_local_dir(PROJECT / 'data/track_b/aist_expanded', remote_path='/root/project/data/track_b/aist_expanded')
    .add_local_dir(PROJECT / 'data/track_b/finedance_test', remote_path='/root/project/data/track_b/finedance_test',
                   ignore=['*.wav'])
    .add_local_file(PROJECT / 'reports/track_b/aist_expanded_tokens.json',
                    remote_path='/root/project/reports/track_b/aist_expanded_tokens.json')
    .add_local_file(PROJECT / 'reports/track_b/finedance_test_manifest.json',
                    remote_path='/root/project/reports/track_b/finedance_test_manifest.json')
)
# Read-only reference endpoints (Track B dpo_gated, both seeds) for evaluation only.
TRACK_B = PROJECT / 'runs/track_b/track_b_final_locked-20261128T235729Z'
REFS = {}
for _arm in ('dpo_gated',):
    for _s in (42, 43):
        _p = TRACK_B / f'{_arm}-{_s}/actor.pt'
        if _p.exists():
            remote_image = remote_image.add_local_file(_p, remote_path=f'/root/project/assets/music_rl_ref/{_arm}-{_s}.pt')
            REFS[f'trackb_{_arm}-{_s}'] = f'/root/project/assets/music_rl_ref/{_arm}-{_s}.pt'

STARTUP = 90
IDLE = 2
SEC_PER_ROUND = {'head': 36, 'music_trans': 68, 'lora_base': 58}   # measured in screen 1 (T4)
SEC_PER_ROLLOUT = {'validation': 1.5, 'val_ext': 1.5, 'reserved_test': 1.5, 'finedance_test': 0.95}


@app.function(image=remote_image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), timeout=7200,
              startup_timeout=STARTUP, scaledown_window=IDLE, retries=RETRIES, max_containers=8,
              volumes={'/vol': volume})
def worker(run_id: str, config_rel: str, stage: str, ckpt: str = ''):
    volume.reload()
    root = Path('/vol/runs/musicality_rl') / run_id
    out = root / stage.replace(':', '_')
    out.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    cmd = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.music_rl_train', config_rel, str(root), stage]
    if ckpt:
        cmd += ['--ckpt', ckpt]
    with (out / 'worker.log').open('w') as log:
        with subprocess.Popen(cmd, cwd='/root/project', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(f'[{stage}] {line.rstrip()}', flush=True)
            code = proc.wait()
    volume.commit()
    if code:
        raise ValueError(f'{stage} failed with exit {code}')
    return monotonic() - started


def retrieve(run_id: str, stage_dir: str, local_root: Path):
    remote = f'runs/musicality_rl/{run_id}/{stage_dir}'
    dest = local_root / stage_dir
    dest.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(remote):
        name = Path(entry.path).name
        if name.endswith(('.json', '.log', '.pt')):
            tmp = dest / (name + '.partial')
            with tmp.open('wb') as f:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    f.write(chunk)
            tmp.replace(dest / name)


@app.local_entrypoint()
def main(config: str = 'configs/music_rl_screen.json', panels: str = 'validation,val_ext',
         max_budget_usd: float = 4.0, run_id: str = '', skip_train: bool = False, arms: str = '',
         endpoints: str = '', include_refs: bool = True, include_frozen: bool = True):
    cfg = json.loads((PROJECT / config).read_text())
    panel_list = [p for p in panels.split(',') if p]
    if any(p in ('reserved_test', 'finedance_test') for p in panel_list) and not cfg.get('allow_test', False):
        raise ValueError('Refusing test panels: config allow_test is false')
    arm_names = [a for a in (arms.split(',') if arms else cfg['arms'])]
    train = [] if skip_train else [(a, s) for a in arm_names for s in cfg['seeds']]
    hourly = float(hourly_compute(rates()))

    # endpoints to evaluate
    ev = cfg['eval']
    n_cond = len(ev['conditions'])
    per_ep = 0.0
    for p in panel_list:
        n_songs = {'validation': 4, 'val_ext': 8, 'reserved_test': 8, 'finedance_test': 12}[p]
        per_ep += n_songs * 2 * int(ev['draws_per_start']) * n_cond * SEC_PER_ROLLOUT[p]
    eps = []
    if include_frozen:
        eps.append(('frozen', ''))
    if endpoints:
        for e in endpoints.split(';'):
            if '=' in e:                      # explicit name=<volume path relative to /vol/runs/musicality_rl>
                n, rel = e.split('=', 1)
                eps.append((n, f'/vol/runs/musicality_rl/{rel}'))
            elif e in REFS:
                eps.append((e, REFS[e]))
            else:
                eps.append((e, f'/vol/runs/musicality_rl/{{run}}/train_{e.rsplit("-", 1)[0]}_{e.rsplit("-", 1)[1]}/adapt.pt'))
    else:
        eps += [(f'{a}-{s}', f'/vol/runs/musicality_rl/{{run}}/train_{a}_{s}/adapt.pt')
                for a in arm_names for s in cfg['seeds']]
        if include_refs:
            eps += [(k, v) for k, v in REFS.items() if int(k[-2:]) in cfg['seeds']]
    def _sec(a):
        arm = cfg['arms'][a]
        sec = int(arm.get('rounds', cfg['rounds'])) * SEC_PER_ROUND[arm.get('adapt', 'head')]
        sec *= int(arm.get('batch', cfg['batch'])) / 16.0
        return sec * (1.3 if float(arm.get('demo_weight', 0.0)) > 0 else 1.0)
    t_train = {(a, s): _sec(a) for a, s in train}
    expected = (sum(t_train.values()) + per_ep * len(eps) + (len(train) + len(eps)) * STARTUP / 2) * hourly / 3600
    ceiling = (sum(1.6 * t for t in t_train.values()) + 1.6 * per_ep * len(eps)
               + (len(train) + len(eps)) * (STARTUP + IDLE)) * hourly / 3600
    print(f'{len(train)} training jobs, {len(eps)} eval endpoints x {panel_list}: expected ${expected:.2f}, '
          f'timeout ceiling ${ceiling:.2f} (hourly ${hourly:.4f})', flush=True)
    if expected > max_budget_usd:
        raise ValueError(f'Expected ${expected:.2f} exceeds max_budget_usd=${max_budget_usd:.2f}')

    run_id = run_id or f"{cfg['study']}-" + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    local_root = PROJECT / 'runs/musicality_rl' / run_id
    local_root.mkdir(parents=True, exist_ok=True)
    ledger_path = local_root / 'launch.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(
        run_id=run_id, config=config, hourly_usd=hourly, jobs={})
    ledger.setdefault('launches', []).append(dict(panels=panel_list, train=[f'{a}-{s}' for a, s in train],
                                                  endpoints=[e for e, _ in eps], expected_usd=expected,
                                                  ceiling_usd=ceiling))

    def save():
        ledger['total_worker_seconds'] = sum(j.get('seconds', 0.0) for j in ledger['jobs'].values())
        ledger['estimated_compute_usd'] = ledger['total_worker_seconds'] * hourly / 3600
        ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')

    save()
    calls = []
    for a, s in train:
        stage = f'train:{a}:{s}'
        c = worker.with_options(timeout=int(1.6 * t_train[(a, s)]) + 300).spawn(run_id, config, stage)
        ledger['jobs'][stage] = dict(call_id=c.object_id)
        calls.append((stage, c))
    save()
    for stage, c in calls:
        sec = c.get()
        ledger['jobs'][stage]['seconds'] = sec
        save()
        print(f'Completed {stage} in {sec:.0f}s (${sec * hourly / 3600:.3f})', flush=True)
        retrieve(run_id, stage.replace(':', '_'), local_root)

    calls = []
    for name, ck in eps:
        stage = f'eval:{name}:{",".join(panel_list)}'
        c = worker.with_options(timeout=int(1.6 * per_ep) + 300).spawn(run_id, config, stage,
                                                                       ck.replace('{run}', run_id))
        ledger['jobs'][stage] = dict(call_id=c.object_id)
        calls.append((stage, c))
    save()
    for stage, c in calls:
        sec = c.get()
        ledger['jobs'][stage]['seconds'] = sec
        save()
        print(f'Completed {stage} in {sec:.0f}s (${sec * hourly / 3600:.3f})', flush=True)
        retrieve(run_id, stage.replace(':', '_'), local_root)
    print(f'Finished {run_id}: total ${ledger["estimated_compute_usd"]:.3f} -> {local_root}', flush=True)
