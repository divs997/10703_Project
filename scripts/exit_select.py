"""Apply the pre-registered validation selection rule (configs/exit_screen.json `note`/`selection`) to the screen runs.

For each family (sft_head, sft_repr, dpo_head, dpo_repr) pick the (config, epoch) maximizing validation
F1@100 - phase_null subject to stationary <= 0.02, rms_jerk <= 1.15 x Frozen val, 0 duplicate pairs; ties within
0.005 broken by the larger validation Delta_shift250 = F1(matched, draws 0-3) - F1(+250 ms).
Writes reports/expert_iteration/screen_*.csv and configs/exit_locked.json (seed 42 = the selected screen checkpoint,
seed 43 = retrained with the identical config for the selected number of epochs).

Usage: python -m scripts.exit_select <screen_run_dir> <frozen_val_dir>
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

from scripts.exit_common import EXIT_REPORTS, ROOT, save_json

FAMILY = {'sft_head': 'exit_sft_head', 'sft_repr': 'exit_sft_repr', 'dpo_head': 'exit_dpo_head',
          'dpo_repr': 'exit_dpo_repr'}


def val_stats(edir: Path, max_m=4, max_s=2):
    # same CRN slots for every endpoint (Frozen's val run has more draws; restrict to the screen's slots)
    m = [r for r in json.loads((edir / 'val_matched.json').read_text()) if r['draw'] < max_m]
    s = [r for r in json.loads((edir / 'val_shift250.json').read_text()) if r['draw'] < max_s]

    def song_mean(rows, key, max_draw=None):
        acc = {}
        for r in rows:
            if max_draw is None or r['draw'] < max_draw:
                acc.setdefault(r['song'], []).append(r[key] if key != 'gain' else r['f1_100ms'] - r['phase_null_f1_100'])
        return float(np.mean([np.mean(v) for v in acc.values()]))
    dup = 0
    groups = {}
    for r in m:
        groups.setdefault((r['song'], r['start']), []).append(r['code_sha256'])
    dup = sum(len(g) - len(set(g)) for g in groups.values())
    return dict(f1_100ms=song_mean(m, 'f1_100ms'), phase_null=song_mean(m, 'phase_null_f1_100'),
                phase_gain=song_mean(m, 'gain'), bas=song_mean(m, 'bas'), alt_f1=song_mean(m, 'alt_f1_100ms'),
                rms_jerk=song_mean(m, 'rms_jerk'), stationary=song_mean(m, 'stationary_fraction'),
                kl_rev=song_mean(m, 'mean_kl_rev'),
                delta_shift250=song_mean(m, 'f1_100ms', 1 + max(r['draw'] for r in s)) - song_mean(s, 'f1_100ms'), duplicate_pairs=dup)


def main():
    screen, frozen_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((ROOT / 'configs/exit_screen.json').read_text())
    sel = cfg['selection']
    fz = val_stats(frozen_dir)
    rows = [dict(arm='frozen', epoch=0, family='frozen', **fz)]
    for run in sorted(p for p in screen.iterdir() if p.is_dir() and (p / 'train_log.json').exists()):
        log = json.loads((run / 'train_log.json').read_text())
        arm = run.name.rsplit('-', 1)[0]
        fam = '_'.join(arm.split('_')[:2])
        for e in log['epochs']:
            edir = run / f'val_e{e["epoch"]}'
            if not (edir / 'val_matched.json').exists():
                continue
            st = val_stats(edir)
            train = {k: e.get(k) for k in ('nll', 'kl', 'loss', 'acc', 'margin', 'seconds', 'updates')}
            rows.append(dict(arm=arm, epoch=e['epoch'], family=fam, run=run.name, val_human_dnll=e['val'].get(
                'val_human_nll_delta'), **st, **{f'train_{k}': v for k, v in train.items() if v is not None}))
    for r in rows:
        r['eligible'] = bool(r['stationary'] <= sel['max_stationary'] and
                             r['rms_jerk'] <= sel['max_jerk_ratio'] * fz['rms_jerk'] and r['duplicate_pairs'] == 0)
    chosen = {}
    for fam in FAMILY:
        cand = [r for r in rows if r['family'] == fam and r['eligible']]
        if not cand:
            continue
        best = max(r['phase_gain'] for r in cand)
        tied = [r for r in cand if best - r['phase_gain'] < sel['tie']]
        chosen[fam] = max(tied, key=lambda r: (r['delta_shift250'], r['phase_gain']))
    for r in rows:
        r['selected'] = any(c is r for c in chosen.values())
    EXIT_REPORTS.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (EXIT_REPORTS / 'screen_validation.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    arms, seed42 = {}, {}
    for fam, r in chosen.items():
        a = dict(cfg['arms'][r['arm']], epochs=int(r['epoch']), eval_epochs=[int(r['epoch'])],
                 selected_from=f"{r['arm']} epoch {r['epoch']}")
        arms[FAMILY[fam]] = a
        ck = screen / r['run'] / f'endpoint_e{r["epoch"]}.pt'
        seed42[FAMILY[fam]] = dict(path=str(ck.relative_to(ROOT)) if ck.exists() else str(ck),
                                   vol_path=f'runs/expert_iteration/{screen.name}/{r["run"]}/endpoint_e{r["epoch"]}.pt')
        print(f"{fam}: {r['arm']} epoch {r['epoch']} val F1={r['f1_100ms']:.4f} gain={r['phase_gain']:+.4f} "
              f"dShift={r['delta_shift250']:+.4f} (frozen gain {fz['phase_gain']:+.4f})")
    locked = dict(cfg, study='exit_locked', note=cfg['note'] + ' LOCKED from ' + screen.name, arms=arms,
                  seed42_from_screen=seed42, seeds=[42, 43])
    save_json(ROOT / 'configs/exit_locked.json', locked)
    save_json(EXIT_REPORTS / 'screen_selection.json', dict(frozen_val=fz, chosen={k: v for k, v in chosen.items()}))


if __name__ == '__main__':
    main()
