"""ExIt Stage 1 audit (CPU): is the SMC-8 expert buffer genuinely phase-locked and clean?

Decodes every buffer trajectory locally (deterministic SepVQVAER), re-scores it with the locked metric code, checks
that the CPU F1 matches the GPU-scored value, and reports per kind (SMC-8 winner / Frozen N=1):
  F1@100, F1@50, BAS, alt end-effector F1, phase null (tau in [-1 s, 1 s]), F1 - null, rms_jerk,
  stationary_fraction, root_travel, events/s, duplicate pairs within (song, start), pi_0 log-prob per step,
plus song-level paired SMC - Frozen contrasts (bootstrap CI, sign-flip p). Writes reports/expert_iteration/buffer_*.

Usage: python -m scripts.exit_audit runs/expert_iteration/<run>/buffer
"""
from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.beat_metrics import score_motion
from scripts.diag_common import contrast_row
from scripts.exit_common import EXIT_REPORTS, FIRST, STARTS, STOP, phase_null, save_json, training_songs
from scripts.tts_search import alt_beat_metrics


def write_csv(path, rows):
    keys = list(rows[0])
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def main():
    bdir = Path(sys.argv[1])
    rows = json.loads((bdir / 'buffer.json').read_text())
    songs = training_songs()
    native = {}
    man = json.loads((Path('reports/track_b/aist_expanded_tokens.json')).read_text())
    # mirror TrackBRunner.load_expanded_adaptation: first record (sorted by name) that is RL-eligible and >= STOP frames
    for r in sorted(man['records'], key=lambda x: x['record']):
        if r['song'] in native or not r.get('rl_eligible', False):
            continue
        with np.load(r['artifact']) as d:
            if len(d['music']) >= STOP:
                native[r['song']] = d['music'][:, 53].copy()
    from scripts.bc_update_probe import load_local_models
    torch.set_num_threads(8)
    out = []
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        max_err = 0.0
        for i in range(0, len(rows), 16):
            chunk = rows[i:i + 16]
            codes = torch.tensor([[STARTS[r['start']]] + r['codes'] for r in chunk]).long()
            with torch.no_grad():
                raw = decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).numpy()
            for j, r in enumerate(chunk):
                beats = native[r['song']]
                stop = FIRST + 8 * len(r['codes'])
                if stop > len(raw[j]) or stop > len(beats) or not np.isin(beats, [0, 1]).all():
                    raise ValueError(f'support: raw {raw[j].shape} beats {beats.shape} stop {stop} '
                                     f'nonbinary={np.unique(beats)[:5]}')
                m = score_motion(raw[j], beats, FIRST, stop, full=True)
                alt = alt_beat_metrics(raw[j], beats, FIRST, stop)
                max_err = max(max_err, abs(m['f1_100ms'] - r['f1_100ms']))
                null = phase_null(m['motion_events'], beats, FIRST, stop)
                out.append(dict(kind=r['kind'], song=r['song'], genre=r['song'][1:3], start=r['start'], run=r['run'],
                                f1_100ms=m['f1_100ms'], f1_50ms=m['f1_50ms'], bas=m['bas'],
                                alt_f1_100ms=alt['alt_f1_100ms'], phase_null=null, phase_gain=m['f1_100ms'] - null,
                                rms_jerk=m['rms_jerk'], stationary_fraction=m['stationary_fraction'],
                                root_travel=m['root_travel'], events_per_s=m['motion_events_per_s'],
                                pi0_logp_per_step=r['pi0_logp_mean'], code_sha256=r['code_sha256'],
                                gpu_f1_100ms=r['f1_100ms']))
            print(f'decoded {min(i + 16, len(rows))}/{len(rows)}', flush=True)
    assert sorted({o['song'] for o in out}) == songs or len(songs) != 38
    EXIT_REPORTS.mkdir(parents=True, exist_ok=True)
    write_csv(EXIT_REPORTS / 'buffer_trajectories.csv', out)
    metrics = ['f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'phase_null', 'phase_gain', 'rms_jerk',
               'stationary_fraction', 'root_travel', 'events_per_s', 'pi0_logp_per_step']
    summary, by_song = {}, defaultdict(dict)
    for kind in ('smc8', 'frozen_n1'):
        R = [o for o in out if o['kind'] == kind]
        per_song = defaultdict(list)
        for o in R:
            per_song[o['song']].append(o)
        for s, v in per_song.items():
            by_song[s][kind] = {m: float(np.mean([x[m] for x in v])) for m in metrics}
        dup = 0
        groups = defaultdict(list)
        for o in R:
            groups[(o['song'], o['start'])].append(o['code_sha256'])
        for g in groups.values():
            dup += sum(a == b for a, b in combinations(g, 2))
        summary[kind] = {m: float(np.mean([by_song[s][kind][m] for s in per_song])) for m in metrics}
        summary[kind].update(n=len(R), songs=len(per_song), duplicate_pairs=int(dup),
                             songs_above_null=int(sum(by_song[s][kind]['phase_gain'] > 0 for s in per_song)),
                             trajectories_above_null=int(sum(o['phase_gain'] > 0 for o in R)))
    contrasts = []
    for m in metrics:
        d = [by_song[s]['smc8'][m] - by_song[s]['frozen_n1'][m] for s in sorted(by_song)]
        contrasts.append(contrast_row('smc8 - frozen_n1', m, d))
    for kind in ('smc8', 'frozen_n1'):
        d = [by_song[s][kind]['phase_gain'] for s in sorted(by_song)]
        contrasts.append(contrast_row(f'{kind}: F1 - phase_null', 'phase_gain', d))
    genre = defaultdict(lambda: defaultdict(list))
    for o in out:
        genre[(o['genre'], o['kind'])]['f1'].append(o['f1_100ms'])
        genre[(o['genre'], o['kind'])]['gain'].append(o['phase_gain'])
    genre_rows = [dict(genre=g, kind=k, n=len(v['f1']), f1_100ms=float(np.mean(v['f1'])),
                       phase_gain=float(np.mean(v['gain']))) for (g, k), v in sorted(genre.items())]
    write_csv(EXIT_REPORTS / 'buffer_audit_contrasts.csv', contrasts)
    write_csv(EXIT_REPORTS / 'buffer_audit_by_genre.csv', genre_rows)
    write_csv(EXIT_REPORTS / 'buffer_audit_summary.csv', [dict(kind=k, **v) for k, v in summary.items()])
    save_json(EXIT_REPORTS / 'buffer_audit.json', dict(summary=summary, contrasts=contrasts, cpu_gpu_f1_max_err=max_err,
                                                       buffer_dir=str(bdir)))
    for k, v in summary.items():
        print(k, {m: round(x, 4) if isinstance(x, float) else x for m, x in v.items()})
    for c in contrasts:
        print(f"{c['contrast']:28s} {c['metric']:20s} {c['delta']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] "
              f"p={c['p_signflip']:.4g} {c['n_positive']}/{c['n_units']}")
    print('CPU-vs-GPU F1 max err', max_err)


if __name__ == '__main__':
    main()
