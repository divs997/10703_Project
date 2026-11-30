"""Analyze the zero-training diagnostics (Q1-Q5) and write reports/diagnostics/{*.csv,*.png,summary.json}.

Inputs (all produced by scripts/diag_*.py; prior-phase artifacts are only read):
  runs/diagnostics/oracle/oracle_rows.json        (Q1, CPU)
  runs/diagnostics/nulls_cpu/locked_nulls.json    (Q2 zero-GPU nulls on locked rollouts)
  runs/diagnostics/features/aist_librosa*         (Q3 features)
  runs/diagnostics/<run_id>/<job>/*               (GPU: rt_matched, rt_shift150/250, rt_swap, rt_librosa, fd_matched,
                                                   *_steps.npz KL anatomy, teacher_forced.npz, diversity.npz)

Run: conda run -n 10703 /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps:. \
     python -m scripts.diag_analyze runs/diagnostics/<run_id>"
"""
from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from scripts.diag_common import (
    DIAG_REPORTS, DIAG_RUNS, FD_STOP, FIRST, LABEL, ROOT, STOP, TEST_SONGS, beat_frames, contrast_row,
    hier_bootstrap, native_beats, paired_bootstrap, save_json, score_vs, signflip_p,
)

COLORS = {'frozen': '#52514e', 'bc_only': '#2a78d6', 'ppo_causal_kl3': '#eb6834', 'dpo_gated': '#1baf7a',
          'dpo_curated_demos': '#eda100', 'awr_expanded': '#e87ba4', 'dpo_gated_v2': '#6250d6',
          'human_raw': '#008300', 'human_vq': '#e34948'}
SHORT = {'frozen': 'Frozen', 'bc_only': 'BC\nonly', 'ppo_causal_kl3': 'PPO\nKL3 (A)', 'dpo_gated': 'DPO\ngated',
         'dpo_curated_demos': 'DPO +\ncurated', 'awr_expanded': 'AWR\nexpanded', 'dpo_gated_v2': 'DPO\ngated v2',
         'human_raw': 'Human\nraw', 'human_vq': 'Human\nVQ recon'}
FAMILIES = ['frozen', 'bc_only', 'ppo_causal_kl3', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded', 'dpo_gated_v2']
METRICS = ('f1_100ms', 'f1_50ms', 'bas')
SHIFTS = np.arange(-60, 61)
OUT = DIAG_REPORTS
summary = {}


# ============================================================ io helpers
def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def load_run(run: Path):
    jobs = {}
    for d in sorted(p for p in run.iterdir() if p.is_dir() and (p / 'complete.json').exists()):
        fam, seed = (d.name.rsplit('-', 1) + [None])[:2] if d.name != 'frozen' else ('frozen', None)
        conds = {}
        for f in d.glob('*.json'):
            if f.name in ('complete.json',) or f.name.endswith('.partial'):
                continue
            conds[f.stem] = json.loads(f.read_text())
        jobs[d.name] = dict(family=fam, seed=seed, dir=d, conds=conds)
    return jobs


def fam_jobs(jobs, fam):
    return [j for j, v in jobs.items() if v['family'] == fam]


def per_slot(jobs, fam, cond, metric, max_draw=None, fn=None):
    """{(song,start,draw): value averaged over training seeds} for one family/condition."""
    acc = defaultdict(list)
    for j in fam_jobs(jobs, fam):
        for r in jobs[j]['conds'].get(cond, []):
            if max_draw is not None and r['draw'] >= max_draw:
                continue
            v = fn(r) if fn else r[metric]
            acc[(r['song'], r['start'], r['draw'])].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def per_song(slot_vals):
    acc = defaultdict(list)
    for (s, _, _), v in slot_vals.items():
        acc[s].append(v)
    return {s: float(np.mean(v)) for s, v in sorted(acc.items())}


def song_table(slot_vals):
    """[songs, slots] matrix for hierarchical bootstrap."""
    songs = sorted({k[0] for k in slot_vals})
    slots = sorted({(k[1], k[2]) for k in slot_vals})
    return songs, np.array([[slot_vals[(s, a, b)] for a, b in slots] for s in songs])


# ============================================================ beat helpers
_BEATS = {}


def beats_of(song, source='native'):
    key = (song, source)
    if key not in _BEATS:
        if song.startswith('fd_'):
            man = json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())
            row = next(r for r in man['records'] if r['song'] == song)
            with np.load(ROOT / row['artifact']) as d:
                _BEATS[key] = d['music'][:, 53].copy()
        elif source == 'librosa':
            with np.load(DIAG_RUNS / 'features/aist_librosa' / f'{song}.npz') as d:
                _BEATS[key] = d['music'][:, 53].copy()
        else:
            panel = 'reserved_test' if song in TEST_SONGS else 'validation'
            _BEATS[key] = native_beats(panel, song)
    return _BEATS[key]


def _greedy_hits(music, motion, tol):
    """Maximum order-preserving matching with |m - d| <= tol (greedy is exact for interval windows on a line)."""
    j, k = 0, 0
    for m in music:
        while j < len(motion) and motion[j] < m - tol:
            j += 1
        if j < len(motion) and motion[j] <= m + tol:
            k += 1
            j += 1
    return k


def fast_score(motion, music, start=FIRST, stop=STOP):
    """Exact fast equivalent of beat_metrics.score_events for f1_100ms / f1_50ms / bas (verified in verify_fast)."""
    music = np.sort(np.asarray(music, dtype=np.int64))
    motion = np.sort(np.asarray(motion, dtype=np.int64))
    music = music[(music >= start) & (music < stop)]
    motion = motion[(motion >= start) & (motion < stop)]
    n, m = len(music), len(motion)
    if not n:
        return dict(f1_100ms=None, f1_50ms=None, bas=None)
    if not m:
        return dict(f1_100ms=0.0, f1_50ms=0.0, bas=0.0)
    dist = np.abs(music[:, None] - motion[None, :]).min(axis=1)
    return dict(f1_100ms=2 * _greedy_hits(music, motion, 6) / (n + m), f1_50ms=2 * _greedy_hits(music, motion, 3) / (n + m),
                bas=float(np.exp(-dist ** 2 / 18).mean()))


def verify_fast(n=3000):
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(n):
        mu = np.sort(rng.choice(np.arange(0, 1300), size=rng.integers(5, 60), replace=False))
        mo = np.sort(rng.choice(np.arange(0, 1300), size=rng.integers(0, 60), replace=False))
        a, b = fast_score(mo, mu), score_vs(mo, mu)
        for k in METRICS:
            if a[k] is None or b[k] is None:
                assert a[k] == b[k]
            else:
                worst = max(worst, abs(a[k] - b[k]))
    assert worst < 1e-12, worst
    return worst


def rescore(r, source='native', shift=0, stop=None):
    stop = stop or (FD_STOP if r['song'].startswith('fd_') else STOP)
    return fast_score(r['motion_events'], beat_frames(beats_of(r['song'], source), shift), FIRST, stop)


def phase_null(r, source='native', stop=None, metric='f1_100ms'):
    return float(np.mean([rescore(r, source, s, stop)[metric] for s in SHIFTS[::4]]))


# ============================================================ plotting
def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e',
                         'ytick.color': '#52514e', 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6,
                         'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 150, 'savefig.dpi': 200,
                         'lines.linewidth': 2})
    return plt


# ============================================================ Q1
def q1(jobs):
    d = json.loads((DIAG_RUNS / 'oracle/oracle_rows.json').read_text())
    rows = d['rows']
    table = []
    for panel in ('reserved_test', 'validation'):
        for kind in ('human_raw', 'human_vq'):
            R = [r for r in rows if r['panel'] == panel and r['kind'] == kind]
            null = float(np.mean([np.mean(r['phase_curve_f1_100']) for r in R]))
            f1 = float(np.mean([r['f1_100ms'] for r in R]))
            table.append(dict(panel=panel, entity=kind, n_songs=len(R), draws_per_song=1, f1_100ms=f1,
                              f1_50ms=float(np.mean([r['f1_50ms'] for r in R])),
                              bas=float(np.mean([r['bas'] for r in R])),
                              rms_jerk=float(np.mean([r['rms_jerk'] for r in R])),
                              stationary_fraction=float(np.mean([r['stationary_fraction'] for r in R])),
                              root_travel=float(np.mean([r['root_travel'] for r in R])),
                              events_per_s=float(np.mean([r['motion_events_per_s'] for r in R])),
                              phase_null_f1_100=null, phase_lock_gain=f1 - null))
    # policies, high-draw reserved test (GPU), with fresh phase null on every rollout
    pol_curves = {}
    for fam in FAMILIES:
        if not fam_jobs(jobs, fam):
            continue
        R = [r for j in fam_jobs(jobs, fam) for r in jobs[j]['conds']['rt_matched']]
        curves = np.array([[rescore(r, shift=s)['f1_100ms'] for s in SHIFTS] for r in R])
        pol_curves[fam] = curves.mean(axis=0)
        f1 = float(np.mean(list(per_song(per_slot(jobs, fam, 'rt_matched', 'f1_100ms')).values())))
        table.append(dict(panel='reserved_test', entity=fam, n_songs=8, draws_per_song=len(R) // 8,
                          f1_100ms=f1,
                          f1_50ms=float(np.mean(list(per_song(per_slot(jobs, fam, 'rt_matched', 'f1_50ms')).values()))),
                          bas=float(np.mean(list(per_song(per_slot(jobs, fam, 'rt_matched', 'bas')).values()))),
                          rms_jerk=float(np.mean([r['rms_jerk'] for r in R])),
                          stationary_fraction=float(np.mean([r['stationary_fraction'] for r in R])),
                          root_travel=float(np.mean([r['root_travel'] for r in R])),
                          events_per_s=float(np.mean([r['motion_events_per_s'] for r in R])),
                          phase_null_f1_100=float(curves.mean()), phase_lock_gain=f1 - float(curves.mean())))
    write_csv('q1_oracle_ceiling.csv', table)
    per_song_rows = [dict(panel=r['panel'], song=r['song'], kind=r['kind'], f1_100ms=r['f1_100ms'],
                          f1_50ms=r['f1_50ms'], bas=r['bas'], rms_jerk=r['rms_jerk'],
                          stationary_fraction=r['stationary_fraction'], root_travel=r['root_travel'],
                          events_per_s=r['motion_events_per_s'], mpjpe_vs_raw=r['mpjpe_vs_raw'],
                          music_beats=r['music_beats'], phase_null_f1_100=float(np.mean(r['phase_curve_f1_100'])))
                     for r in rows]
    write_csv('q1_oracle_by_song.csv', per_song_rows)
    disp = np.concatenate([np.asarray(v) for v in d['displacement_frames'].values()])
    A = d['adaptation']
    raw = np.array([a['raw_f1_100ms'] for a in A])
    vq = np.array([a['vq_f1_100ms'] for a in A])
    write_csv('q1_adaptation_raw_vs_vq.csv', A)
    tv = {r['entity']: r for r in table if r['panel'] == 'reserved_test'}
    s = dict(
        test_human_raw_f1=tv['human_raw']['f1_100ms'], test_human_vq_f1=tv['human_vq']['f1_100ms'],
        test_vq_loss=tv['human_vq']['f1_100ms'] - tv['human_raw']['f1_100ms'],
        test_vq_loss_f1_50=tv['human_vq']['f1_50ms'] - tv['human_raw']['f1_50ms'],
        test_vq_loss_bas=tv['human_vq']['bas'] - tv['human_raw']['bas'],
        adaptation_raw_f1=float(raw.mean()), adaptation_vq_f1=float(vq.mean()),
        adaptation_vq_loss=float((vq - raw).mean()), adaptation_raw_vq_corr=float(np.corrcoef(raw, vq)[0, 1]),
        adaptation_vq_loss_ci=paired_bootstrap(vq - raw)[1:],
        event_displacement_median_abs_frames=float(np.median(np.abs(disp))),
        event_displacement_mean_abs_ms=float(np.abs(disp).mean() * 1000 / 60),
        event_within_50ms=float((np.abs(disp) <= 3).mean()), event_within_100ms=float((np.abs(disp) <= 6).mean()),
        event_displacement_mean_signed_ms=float(disp.mean() * 1000 / 60),
        test_mpjpe=float(np.mean([r['mpjpe_vs_raw'] for r in rows if r['kind'] == 'human_vq' and r['panel'] == 'reserved_test'])),
        human_song_swap=d['swap'], table=table)
    nulls = np.array([a['vq_phase_null_f1_100'] for a in A])
    s['adaptation_vq_phase_null'] = float(nulls.mean())
    s['adaptation_vq_gain_over_null'] = contrast_row('adaptation VQ human F1 - phase null', 'f1_100ms', list(vq - nulls))
    by_song = defaultdict(list)
    for a, g in zip(A, vq - nulls):
        by_song[a['song']].append(g)
    s['adaptation_vq_gain_over_null_song_level'] = contrast_row('per-song mean', 'f1_100ms', [float(np.mean(v)) for v in by_song.values()])
    for kind, key in (('human_raw', 'test_raw'), ('human_vq', 'test_vq')):
        R = [r for r in rows if r['kind'] == kind and r['panel'] == 'reserved_test']
        s[f'{key}_gain_over_null'] = contrast_row(f'{kind} - phase null', 'f1_100ms',
                                                  [r['f1_100ms'] - float(np.mean(r['phase_curve_f1_100'])) for r in R])
    for fam in ('frozen', 'dpo_gated', 'dpo_curated_demos'):
        if fam in tv:
            s[f'{fam}_gap_to_raw'] = tv['human_raw']['f1_100ms'] - tv[fam]['f1_100ms']
            s[f'{fam}_gap_to_vq'] = tv['human_vq']['f1_100ms'] - tv[fam]['f1_100ms']
    summary['q1'] = s

    plt = plt_setup()
    # ceiling chart: F1 and its phase null per entity
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ents = ['human_raw', 'human_vq'] + [f for f in FAMILIES if f in tv]
    for i, e in enumerate(ents):
        r = tv[e]
        ax.plot([i, i], [r['phase_null_f1_100'], r['f1_100ms']], color='#c3c2b7', lw=2, zorder=1)
        ax.scatter(i, r['phase_null_f1_100'], s=36, facecolor='white', edgecolor=COLORS[e], lw=1.6, zorder=2)
        ax.scatter(i, r['f1_100ms'], s=48, color=COLORS[e], zorder=3, edgecolor='white', lw=1)
        ax.annotate(f'{r["f1_100ms"]:.3f}', (i, r['f1_100ms']), xytext=(0, 7), textcoords='offset points',
                    ha='center', fontsize=7.5, color='#0b0b0b')
    ax.set_xticks(range(len(ents)))
    ax.set_xticklabels([SHORT[e] for e in ents], fontsize=7.5)
    ax.set_ylabel('F1@100 ms (reserved test)')
    ax.set_title('Beat F1 vs. its phase-randomized null (open = null, filled = matched)', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q1_ceiling.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    hum = {k: np.mean([r['phase_curve_f1_100'] for r in rows if r['kind'] == k and r['panel'] == 'reserved_test'], axis=0)
           for k in ('human_raw', 'human_vq')}
    ax = axes[0]
    for k, c in list(hum.items()) + [(f, pol_curves[f]) for f in ('frozen', 'dpo_gated', 'dpo_curated_demos') if f in pol_curves]:
        ax.plot(SHIFTS * 1000 / 60, c, color=COLORS[k], label=LABEL[k], lw=1.6 if k.startswith('human') else 2,
                ls='--' if k == 'human_vq' else '-')
    ax.axvline(0, color='#8a8984', lw=0.8)
    ax.set_xlabel('beat-track shift τ (ms)')
    ax.set_ylabel('F1@100 ms')
    ax.set_title('Phase curve F1(τ)', fontsize=9, loc='left')
    ax.legend(fontsize=6.5, loc='lower left')
    ax = axes[1]
    ax.hist(np.clip(disp, -20, 20) * 1000 / 60, bins=np.arange(-20.5, 21.5, 1) * 1000 / 60, color=COLORS['human_vq'],
            edgecolor='white', lw=0.5)
    ax.axvspan(-50, 50, color='#e6e5e0', zorder=0)
    ax.set_xlabel('VQ-recon minus raw event time (ms)')
    ax.set_ylabel('motion events')
    ax.set_title('Event displacement from VQ tokenization', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q1_phase_and_displacement.png')
    plt.close(fig)


# ============================================================ Q2
Q2_CONDS = [('rt_matched', 0), ('rt_shift150', 9), ('rt_shift250', 15), ('rt_swap', 0)]


def q2(jobs):
    out_rows, contrast, lag_rows = [], [], []
    fams = [f for f in FAMILIES if fam_jobs(jobs, f) and 'rt_swap' in jobs[fam_jobs(jobs, f)[0]]['conds']]
    deltas = {}
    for fam in fams:
        vals = {}
        for cond, _ in Q2_CONDS:
            for m in METRICS:
                vals[(cond, m)] = per_slot(jobs, fam, cond, m, max_draw=4)
        # tracking: shifted rollouts rescored against beats shifted by the same amount
        for cond, s in Q2_CONDS[1:3]:
            vals[(cond + '_track', 'f1_100ms')] = per_slot(jobs, fam, cond, None, 4, fn=lambda r, s=s: rescore(r, shift=s)['f1_100ms'])
        # phase null of matched rollouts
        vals[('null', 'f1_100ms')] = per_slot(jobs, fam, 'rt_matched', None, 4, fn=lambda r: phase_null(r))
        row = dict(policy=fam)
        for (cond, m), v in vals.items():
            row[f'{cond}:{m}'] = float(np.mean(list(per_song(v).values())))
        out_rows.append(row)
        for cond, _ in Q2_CONDS[1:]:
            for m in METRICS:
                a, b = per_song(vals[('rt_matched', m)]), per_song(vals[(cond, m)])
                diffs = [a[s] - b[s] for s in a]
                deltas[(fam, cond, m)] = dict(zip(a, diffs))
                contrast.append(dict(policy=fam, **contrast_row(f'matched - {cond}', m, diffs)))
        a, b = per_song(vals[('rt_matched', 'f1_100ms')]), per_song(vals[('null', 'f1_100ms')])
        contrast.append(dict(policy=fam, **contrast_row('matched - phase_null', 'f1_100ms', [a[s] - b[s] for s in a])))
        # lag curves: mean F1(tau) for each condition (all rollouts, draws<4)
        for cond, s in Q2_CONDS:
            R = [r for j in fam_jobs(jobs, fam) for r in jobs[j]['conds'][cond] if r['draw'] < 4]
            curve = np.array([[rescore(r, shift=t)['f1_100ms'] for t in range(-30, 46)] for r in R]).mean(axis=0)
            lag_rows.append(dict(policy=fam, condition=cond, shift_frames=s,
                                 peak_lag_frames=int(np.arange(-30, 46)[curve.argmax()]),
                                 peak_f1=float(curve.max()), f1_at_0=float(curve[30]),
                                 curve=json.dumps([round(float(x), 5) for x in curve])))
    # difference-in-differences vs frozen
    for fam in fams:
        if fam == 'frozen':
            continue
        for cond, _ in Q2_CONDS[1:]:
            for m in METRICS:
                d = [deltas[(fam, cond, m)][s] - deltas[('frozen', cond, m)][s] for s in deltas[(fam, cond, m)]]
                contrast.append(dict(policy=fam, **contrast_row(f'DiD vs frozen: matched - {cond}', m, d)))
    # curve-alignment test: lag delta that best aligns the shifted-condition phase curve with the matched one.
    # A music-following policy gives delta ~= +9 (150 ms) / +15 (250 ms); a cadence-only policy gives delta ~= 0.
    taus = np.arange(-45, 61)
    align_rows = []
    for fam in fams:
        per = {}
        for cond in ('rt_matched', 'rt_shift150', 'rt_shift250', 'rt_swap'):
            acc = defaultdict(list)
            for j in fam_jobs(jobs, fam):
                for r in jobs[j]['conds'][cond]:
                    if r['draw'] < 4:
                        acc[r['song']].append([rescore(r, shift=t)['f1_100ms'] for t in taus])
            per[cond] = {s: np.mean(v, axis=0) for s, v in acc.items()}
        songs = sorted(per['rt_matched'])
        core = (taus >= -30) & (taus <= 30)

        def best_delta(cond, idx):
            m = np.mean([per['rt_matched'][songs[i]] for i in idx], axis=0)
            c = np.mean([per[cond][songs[i]] for i in idx], axis=0)
            scores = []
            for d in range(-14, 15):
                a = m[core]
                b = c[np.isin(taus, taus[core] + d)]
                scores.append(np.corrcoef(a, b)[0, 1])
            return int(np.arange(-14, 15)[int(np.argmax(scores))]), float(np.max(scores))

        rng = np.random.default_rng(0)
        for cond, target in (('rt_shift150', 9), ('rt_shift250', 15), ('rt_swap', None)):
            d0, r0 = best_delta(cond, range(len(songs)))
            boots = [best_delta(cond, rng.integers(0, len(songs), len(songs)))[0] for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            align_rows.append(dict(policy=fam, condition=cond, target_lag_frames=target, best_lag_frames=d0,
                                   best_lag_ms=d0 * 1000 / 60, align_corr=r0, boot_lo=float(lo), boot_hi=float(hi),
                                   frac_boot_within_3f_of_target=(float(np.mean([abs(b - target) <= 3 for b in boots]))
                                                                  if target else None),
                                   frac_boot_within_3f_of_zero=float(np.mean([abs(b) <= 3 for b in boots]))))
    write_csv('q2_curve_alignment.csv', align_rows)
    write_csv('q2_music_causality.csv', out_rows)
    write_csv('q2_contrasts.csv', contrast)
    write_csv('q2_lag_curves.csv', lag_rows)
    # locked (draws=3) zero-GPU nulls
    ln = json.loads((DIAG_RUNS / 'nulls_cpu/locked_nulls.json').read_text())['panels']
    locked = []
    for panel, by in ln.items():
        for name, R in by.items():
            f1 = np.mean([r['f1_100ms'] for r in R])
            locked.append(dict(panel=panel, endpoint=name, f1_100ms=float(f1),
                               phase_null=float(np.mean([np.mean(r['curve_f1_100']) for r in R])),
                               score_swap_null=float(np.mean([r['swap_f1_100'] for r in R])),
                               bas=float(np.mean([r['bas'] for r in R])),
                               bas_phase_null=float(np.mean([np.mean(r['curve_bas']) for r in R])),
                               bas_score_swap=float(np.mean([r['swap_bas'] for r in R]))))
    write_csv('q2_locked_scoring_nulls.csv', locked)
    summary['q2'] = dict(table=out_rows, contrasts=contrast, lags=[{k: v for k, v in r.items() if k != 'curve'} for r in lag_rows])

    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    cond_style = {'rt_matched': ('matched', 'o', 1.0), 'rt_shift150': ('+150 ms', 's', 0.75),
                  'rt_shift250': ('+250 ms', 'D', 0.55), 'rt_swap': ('swapped song', 'X', 0.4)}
    for i, row in enumerate(out_rows):
        fam = row['policy']
        for k, (cond, (lab, mk, alpha)) in enumerate(cond_style.items()):
            ax.scatter(i + (k - 1.5) * 0.16, row[f'{cond}:f1_100ms'], marker=mk, s=34, color=COLORS[fam], alpha=alpha,
                       edgecolor='white', lw=0.6, label=lab if i == 0 else None, zorder=3)
        ax.hlines(row['null:f1_100ms'], i - 0.35, i + 0.35, color='#0b0b0b', lw=1, ls=':', zorder=2,
                  label='phase null' if i == 0 else None)
    ax.set_xticks(range(len(out_rows)))
    ax.set_xticklabels([SHORT[r['policy']] for r in out_rows], fontsize=7)
    ax.set_ylabel('F1@100 ms vs. true beats')
    ax.set_title('Conditioning interventions (reserved test, 4 draws)', fontsize=9, loc='left')
    leg = ax.legend(fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    for h in leg.legend_handles:
        h.set_color('#52514e')
    ax = axes[1]
    for lr in lag_rows:
        if lr['condition'] in ('rt_matched', 'rt_shift250') and lr['policy'] in ('frozen', 'dpo_gated'):
            c = np.convolve(json.loads(lr['curve']), np.ones(5) / 5, mode='same')
            ax.plot(np.arange(-30, 46)[2:-2] * 1000 / 60, c[2:-2], color=COLORS[lr['policy']],
                    ls='-' if lr['condition'] == 'rt_matched' else '--', lw=1.6,
                    label=f"{LABEL[lr['policy']]} ({'matched' if lr['condition'] == 'rt_matched' else '+250 ms'})")
    ax.axvline(0, color='#8a8984', lw=0.8)
    ax.axvline(250, color='#8a8984', lw=0.8, ls=':')
    ax.set_xlabel('beat-track shift τ (ms)')
    ax.set_ylabel('F1@100 ms')
    ax.set_title('Does motion follow delayed music? (5-frame smoothed)', fontsize=9, loc='left')
    ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q2_music_causality.png')
    plt.close(fig)


# ============================================================ Q3
def q3(jobs):
    fams = [f for f in FAMILIES if fam_jobs(jobs, f) and 'rt_librosa' in jobs[fam_jobs(jobs, f)[0]]['conds']]
    cells = {
        'A20_native': ('rt_matched', lambda r: rescore(r, 'native')['f1_100ms']),
        'A12_native': ('rt_matched', lambda r: rescore(r, 'native', stop=FD_STOP)['f1_100ms']),
        'A12_native_cond_librosa_beats': ('rt_matched', lambda r: rescore(r, 'librosa', stop=FD_STOP)['f1_100ms']),
        'L12_librosa_cond_native_beats': ('rt_librosa', lambda r: rescore(r, 'native', stop=FD_STOP)['f1_100ms']),
        'L12_librosa': ('rt_librosa', lambda r: rescore(r, 'librosa', stop=FD_STOP)['f1_100ms']),
        'L20_librosa': ('rt_librosa', lambda r: rescore(r, 'librosa')['f1_100ms']),
        'FD12': ('fd_matched', lambda r: r['f1_100ms']),
        'A12_native_null': ('rt_matched', lambda r: phase_null(r, 'native', FD_STOP)),
        'L12_librosa_null': ('rt_librosa', lambda r: phase_null(r, 'librosa', FD_STOP)),
        'FD12_null': ('fd_matched', lambda r: phase_null(r)),
        'A12_bas_native': ('rt_matched', lambda r: rescore(r, 'native', stop=FD_STOP)['bas']),
        'L12_bas_librosa': ('rt_librosa', lambda r: rescore(r, 'librosa', stop=FD_STOP)['bas']),
        'FD12_bas': ('fd_matched', lambda r: r['bas']),
    }
    songvals = {}
    table = []
    for fam in fams:
        row = dict(policy=fam)
        for cell, (cond, fn) in cells.items():
            md = None if cond == 'fd_matched' else 4
            songvals[(fam, cell)] = per_song(per_slot(jobs, fam, cond, None, md, fn=fn))
            row[cell] = float(np.mean(list(songvals[(fam, cell)].values())))
        row['A12_gain_over_null'] = row['A12_native'] - row['A12_native_null']
        row['L12_gain_over_null'] = row['L12_librosa'] - row['L12_librosa_null']
        row['FD12_gain_over_null'] = row['FD12'] - row['FD12_null']
        table.append(row)
    write_csv('q3_feature_shift.csv', table)
    contrasts = []
    for fam in fams:
        if fam == 'frozen':
            continue
        for cell in ('A20_native', 'A12_native', 'L12_librosa', 'FD12', 'A12_bas_native', 'L12_bas_librosa', 'FD12_bas'):
            a, b = songvals[(fam, cell)], songvals[('frozen', cell)]
            contrasts.append(dict(policy=fam, **contrast_row(f'{cell}: policy - frozen', cell, [a[s] - b[s] for s in a])))
        # extractor effect on the policy's advantage (paired over the 8 AIST songs)
        dA = {s: songvals[(fam, 'A12_native')][s] - songvals[('frozen', 'A12_native')][s] for s in TEST_SONGS}
        dL = {s: songvals[(fam, 'L12_librosa')][s] - songvals[('frozen', 'L12_librosa')][s] for s in TEST_SONGS}
        contrasts.append(dict(policy=fam, **contrast_row('advantage(librosa pipeline) - advantage(native)', 'f1_100ms',
                                                         [dL[s] - dA[s] for s in TEST_SONGS])))
    write_csv('q3_contrasts.csv', contrasts)
    # decomposition (policy advantage over frozen, seeds averaged)
    dec = []
    T = {r['policy']: r for r in table}
    for fam in fams:
        if fam == 'frozen':
            continue
        adv = {c: T[fam][c] - T['frozen'][c] for c in ('A20_native', 'A12_native', 'L12_librosa', 'FD12')}
        dec.append(dict(policy=fam, adv_A20_native=adv['A20_native'], adv_A12_native=adv['A12_native'],
                        adv_L12_librosa=adv['L12_librosa'], adv_FD12=adv['FD12'],
                        extractor_shift_effect=adv['L12_librosa'] - adv['A12_native'],
                        dataset_ood_effect=adv['FD12'] - adv['L12_librosa'],
                        total_change_A20_to_FD=adv['FD12'] - adv['A20_native']))
    write_csv('q3_decomposition.csv', dec)
    lib = json.loads((DIAG_RUNS / 'features/aist_librosa_manifest.json').read_text())['rows']
    write_csv('q3_librosa_vs_native_features.csv', lib)
    summary['q3'] = dict(table=table, decomposition=dec, contrasts=contrasts)

    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    stages = [('A12_native', 'AIST++ native\n(12 s)'), ('A12_native_cond_librosa_beats', 'native cond.\nLibrosa beats'),
              ('L12_librosa_cond_native_beats', 'Librosa cond.\nnative beats'), ('L12_librosa', 'AIST++ Librosa\n(12 s)'),
              ('FD12', 'FineDance-12\nLibrosa')]
    for fam in fams:
        ys = [T[fam][c] for c, _ in stages]
        ax.plot(range(len(stages)), ys, marker='o', ms=5, color=COLORS[fam], label=LABEL[fam],
                lw=2.4 if fam in ('frozen', 'dpo_gated', 'awr_expanded') else 1.2,
                alpha=1 if fam in ('frozen', 'dpo_gated', 'awr_expanded') else 0.7)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([s for _, s in stages], fontsize=7.5)
    ax.set_ylabel('F1@100 ms')
    ax.set_title('From native AIST++ features to FineDance: feature-extractor vs. dataset shift', fontsize=9, loc='left')
    ax.legend(fontsize=6.5, ncol=3, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q3_feature_shift.png')
    plt.close(fig)


# ============================================================ Q4
def q4(jobs):
    from scripts.track_b_rewards import token_diversity_metrics
    feats = {}
    for j, v in jobs.items():
        p = v['dir'] / 'diversity.npz'
        if p.exists():
            with np.load(p) as d:
                feats[j] = {k: d[k] for k in d.files}
    if not feats:
        print('Q4: no diversity.npz found (run scripts.diag_diversity first)')
        return
    allk = np.concatenate([f['kin'] for f in feats.values()])
    allg = np.concatenate([f['man'] for f in feats.values()])
    kmu, ksd = allk.mean(0), allk.std(0) + 1e-10
    gmu, gsd = allg.mean(0), allg.std(0) + 1e-10
    # frozen per-group reference mean speed (for a policy-independent slow-draw threshold)
    fz = feats['frozen']
    fz_med = {(s, st): float(np.median(fz['mean_speed'][(fz['songs'] == s) & (fz['starts'] == st)]))
              for s, st in zip(fz['group_songs'], fz['group_starts'])}

    def pdist(X):
        return float(np.mean([np.linalg.norm(X[a] - X[b]) for a, b in combinations(range(len(X)), 2)]))

    group_rows = []
    for j, f in feats.items():
        fam = jobs[j]['family']
        for gi, (s, st) in enumerate(zip(f['group_songs'], f['group_starts'])):
            m = (f['songs'] == s) & (f['starts'] == st)
            sig, ms, stat = f['sig'][m], f['mean_speed'][m], f['stationary'][m]
            keep = np.argsort(ms)[1:]                       # trim the single slowest draw (symmetric for all)
            slow = (ms < 0.6 * fz_med[(s, st)]) | (stat > 0.05)
            P, Ps = f['pose_l2'][gi], f['pose_l2_shift'][gi]
            iu = np.triu_indices(len(ms), 1)
            ku = np.triu_indices(len(keep), 1)
            group_rows.append(dict(
                job=j, policy=fam, song=str(s), start=int(st), n_draws=int(m.sum()),
                speed_distance=pdist(sig), speed_distance_trim_slowest=pdist(sig[keep]),
                speed_distance_no_slow=pdist(sig[~slow]) if (~slow).sum() >= 2 else np.nan,
                speed_distance_shape=pdist(sig / ms[:, None]),
                mean_speed_spread=pdist(ms[:, None]),
                mean_speed=float(ms.mean()), min_draw_speed=float(ms.min()), cv_speed=float(ms.std() / ms.mean()),
                slow_draws=int(slow.sum()), stationary=float(stat.mean()),
                pose_l2=float(P[iu].mean()), pose_l2_shift=float(Ps[iu].mean()),
                pose_l2_trim_slowest=float(P[np.ix_(keep, keep)][ku].mean()),
                pose_l2_min_pair=float(P[iu].min()),
                dist_k=pdist((f['kin'][m] - kmu) / ksd), dist_g=pdist((f['man'][m] - gmu) / gsd),
                dist_k_trim_slowest=pdist(((f['kin'][m] - kmu) / ksd)[keep]),
            ))
    write_csv('q4_diversity_by_group.csv', group_rows)
    metrics = ['speed_distance', 'speed_distance_trim_slowest', 'speed_distance_no_slow', 'speed_distance_shape',
               'mean_speed_spread', 'pose_l2', 'pose_l2_shift', 'pose_l2_trim_slowest', 'dist_k', 'dist_k_trim_slowest',
               'dist_g', 'mean_speed', 'cv_speed', 'min_draw_speed', 'slow_draws', 'stationary']
    fam_song = {}
    for fam in FAMILIES:
        G = [g for g in group_rows if g['policy'] == fam]
        if not G:
            continue
        for mname in metrics:
            acc = defaultdict(list)
            for g in G:
                acc[g['song']].append(g[mname])
            fam_song[(fam, mname)] = {s: float(np.nanmean(v)) for s, v in acc.items()}
    # token entropy (Track A per-draw-frequency definition is not reproduced; Track B pooled definition here)
    tok = {}
    for fam in FAMILIES:
        ent = defaultdict(list)
        for j in fam_jobs(jobs, fam):
            R = jobs[j]['conds'].get('rt_matched', [])
            for s in TEST_SONGS:
                codes = np.asarray([r['codes'] for r in R if r['song'] == s])
                if len(codes):
                    t = token_diversity_metrics(codes)
                    ent[s].append((t['token_entropy_mean'], t['unique_4gram_ratio']))
        if ent:
            tok[fam] = (float(np.mean([np.mean([e[0] for e in v]) for v in ent.values()])),
                        float(np.mean([np.mean([e[1] for e in v]) for v in ent.values()])))
    table, contr = [], []
    for fam in FAMILIES:
        if (fam, 'speed_distance') not in fam_song:
            continue
        row = dict(policy=fam)
        for mname in metrics:
            v = float(np.mean(list(fam_song[(fam, mname)].values())))
            row[mname] = v
            if fam != 'frozen' and mname not in ('slow_draws', 'stationary', 'cv_speed', 'min_draw_speed'):
                row[mname + '_pct_frozen'] = 100 * v / float(np.mean(list(fam_song[('frozen', mname)].values())))
        if fam in tok:
            row['token_entropy'], row['unique_4gram'] = tok[fam]
        table.append(row)
        if fam != 'frozen':
            for mname in ('speed_distance', 'speed_distance_trim_slowest', 'speed_distance_shape', 'pose_l2',
                          'pose_l2_shift', 'dist_k', 'dist_g', 'mean_speed_spread', 'min_draw_speed'):
                a, b = fam_song[(fam, mname)], fam_song[('frozen', mname)]
                contr.append(dict(policy=fam, **contrast_row(f'{mname}: policy - frozen', mname, [a[s] - b[s] for s in a])))
    write_csv('q4_diversity.csv', table)
    write_csv('q4_contrasts.csv', contr)
    # draw-level speed table for the three songs named in the question
    draw_rows = []
    for j, f in feats.items():
        for s, st, d, ms, stt in zip(f['songs'], f['starts'], f['draws'], f['mean_speed'], f['stationary']):
            draw_rows.append(dict(job=j, policy=jobs[j]['family'], song=str(s), start=int(st), draw=int(d),
                                  mean_speed=float(ms), stationary=float(stt)))
    write_csv('q4_draw_speeds.csv', draw_rows)
    summary['q4'] = dict(table=table, contrasts=contr)

    plt = plt_setup()
    show = ['speed_distance', 'speed_distance_trim_slowest', 'speed_distance_shape', 'mean_speed_spread', 'pose_l2',
            'pose_l2_shift', 'dist_k', 'dist_g']
    labels = ['speed dist.\n(locked)', 'speed dist.\n(drop slowest)', 'speed dist.\n(shape only)', 'mean-speed\nspread',
              'pose L2', 'pose L2\n(shift-tol.)', 'Dist_k\n(kinetic)', 'Dist_g\n(geometric)']
    fams = [r['policy'] for r in table if r['policy'] != 'frozen']
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    w = 0.8 / len(fams)
    for i, fam in enumerate(fams):
        r = next(x for x in table if x['policy'] == fam)
        ax.bar(np.arange(len(show)) + (i - (len(fams) - 1) / 2) * w, [r[m + '_pct_frozen'] - 100 for m in show],
               width=w * 0.88, color=COLORS[fam], label=LABEL[fam], bottom=100)
    ax.axhline(100, color='#0b0b0b', lw=1)
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('% of Frozen (same-prompt draws)')
    ax.set_title('Which diversity collapses? (reserved test, 8 draws per start)', fontsize=9, loc='left')
    ax.legend(fontsize=6.5, ncol=3, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q4_diversity.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    pf = ['frozen', 'bc_only', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded']
    for ax, song in zip(axes, ('mJB0', 'mJB3', 'mLO0')):
        for i, fam in enumerate(pf):
            v = [r['mean_speed'] for r in draw_rows if r['policy'] == fam and r['song'] == song]
            x = i + (np.random.default_rng(i).random(len(v)) - 0.5) * 0.45
            ax.scatter(x, v, s=9, color=COLORS[fam], alpha=0.75, edgecolor='none')
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color='#0b0b0b', lw=1)
        ax.set_xticks(range(len(pf)))
        ax.set_xticklabels([SHORT[f] for f in pf], fontsize=6)
        ax.set_title(song, fontsize=9, loc='left')
    axes[0].set_ylabel('per-draw mean joint speed')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q4_draw_speeds.png')
    plt.close(fig)


# ============================================================ Q5
def q5(jobs):
    tests = {s: beat_frames(beats_of(s)) for s in TEST_SONGS}
    centers = 8 * (np.arange(150) + 1) + 3.5          # frame centre of token generated at action k
    dist = {s: np.abs(centers[:, None] - b[None, :]).min(axis=1) for s, b in tests.items()}
    bins = [(0, 4, 'beat inside token'), (4, 8, '4-8 frames'), (8, 1e9, '>8 frames (off-beat)')]
    endpoint_rows, bin_rows, curve_rows = [], [], []
    for j, v in sorted(jobs.items()):
        p = v['dir'] / 'rt_matched_steps.npz'
        if not p.exists():
            continue
        with np.load(p) as d:
            S = {k: d[k] for k in d.files}
        R = v['conds']['rt_matched']
        D = np.stack([dist[r['song']] for r in R])                # [N,150]
        tf = np.load(v['dir'] / 'teacher_forced.npz')
        test_idx = [i for i, s in enumerate(tf['songs']) if str(s) in TEST_SONGS]
        f1 = np.mean(list(per_song({(r['song'], r['start'], r['draw']): r['f1_100ms'] for r in R}).values()))
        row = dict(job=j, policy=v['family'], seed=v['seed'],
                   kl_fwd_theta_ref_per_step=float(S['kl_fwd'].sum(-1).mean()),
                   kl_rev_ref_theta_per_step=float(S['kl_rev'].sum(-1).mean()),
                   kl_rev_seq_nats=float(S['kl_rev'].sum(-1).sum(-1).mean()),
                   kl_fwd_seq_nats=float(S['kl_fwd'].sum(-1).sum(-1).mean()),
                   kl_rev_upper=float(S['kl_rev'][..., 0].mean()), kl_rev_lower=float(S['kl_rev'][..., 1].mean()),
                   kl_fwd_upper=float(S['kl_fwd'][..., 0].mean()), kl_fwd_lower=float(S['kl_fwd'][..., 1].mean()),
                   kl_rev_p95_step=float(np.percentile(S['kl_rev'].sum(-1), 95)),
                   kl_rev_top5pct_share=float(np.sort(S['kl_rev'].sum(-1).ravel())[::-1][:int(0.05 * S['kl_rev'][..., 0].size)].sum()
                                              / max(S['kl_rev'].sum(), 1e-12)),
                   ent_theta_upper=float(S['ent_theta'][..., 0].mean()), ent_theta_lower=float(S['ent_theta'][..., 1].mean()),
                   ent_ref_upper=float(S['ent_ref'][..., 0].mean()), ent_ref_lower=float(S['ent_ref'][..., 1].mean()),
                   delta_entropy=float((S['ent_theta'] - S['ent_ref']).sum(-1).mean()),
                   log_ratio_sampled=float((S['logp_theta'] - S['logp_ref']).sum(-1).mean()),
                   argmax_agree=float(S['argmax_agree'].mean()),
                   human_dnll_test=float((tf['nll_theta'][test_idx] - tf['nll_ref'][test_idx]).sum(-1).mean()),
                   human_dnll_all=float((tf['nll_theta'] - tf['nll_ref']).sum(-1).mean()),
                   human_dnll_upper=float((tf['nll_theta'] - tf['nll_ref'])[..., 0].mean()),
                   human_dnll_lower=float((tf['nll_theta'] - tf['nll_ref'])[..., 1].mean()),
                   human_kl_rev=float(tf['kl_rev'].sum(-1).mean()),
                   f1_100ms=float(f1))
        for lo, hi, name in bins:
            mask = (D > lo) & (D <= hi) if lo > 0 else (D <= hi)
            for br, bname in ((0, 'upper'), (1, 'lower')):
                bin_rows.append(dict(job=j, policy=v['family'], bin=name, branch=bname,
                                     kl_rev=float(S['kl_rev'][..., br][mask].mean()),
                                     kl_fwd=float(S['kl_fwd'][..., br][mask].mean()),
                                     delta_entropy=float((S['ent_theta'] - S['ent_ref'])[..., br][mask].mean()),
                                     frac_steps=float(mask.mean())))
            row[f'kl_rev[{name}]'] = float(S['kl_rev'].sum(-1)[mask].mean())
        near = S['kl_rev'].sum(-1)[D <= 4].mean()
        off = S['kl_rev'].sum(-1)[D > 8].mean()
        row['near_over_off_ratio'] = float(near / off) if off > 0 else np.nan
        # per-song near/off ratio for a paired test
        ratios = []
        for s in TEST_SONGS:
            m = np.array([r['song'] == s for r in R])
            k = S['kl_rev'][m].sum(-1)
            Ds = D[m]
            ratios.append(np.log(k[Ds <= 4].mean() / k[Ds > 8].mean()) if (Ds > 8).any() and k[Ds > 8].mean() > 0 else np.nan)
        row['log_near_off_by_song'] = json.dumps([round(float(x), 4) if x == x else None for x in ratios])
        endpoint_rows.append(row)
        for dd in range(0, 16, 2):
            m = (D >= dd) & (D < dd + 2)
            if m.any():
                curve_rows.append(dict(job=j, policy=v['family'], beat_dist_frames=dd,
                                       kl_rev=float(S['kl_rev'].sum(-1)[m].mean())))
    write_csv('q5_kl_by_endpoint.csv', endpoint_rows)
    write_csv('q5_kl_by_beat_bin.csv', bin_rows)
    write_csv('q5_kl_beat_curve.csv', curve_rows)
    near_off = []
    for r in endpoint_rows:
        if r['policy'] == 'frozen':
            continue
        lr = [x for x in json.loads(r['log_near_off_by_song']) if x is not None]
        near_off.append(dict(job=r['job'], **contrast_row('log KL(near beat)/KL(off beat)', 'kl_rev', lr)))
    write_csv('q5_near_vs_off_beat_tests.csv', near_off)

    # ------------- high-draw CIs (reserved test 16 draws/song, FineDance 16 draws/track)
    ci_rows = []
    for panel, cond in (('reserved_test', 'rt_matched'), ('finedance_test', 'fd_matched')):
        fz = {m: per_slot(jobs, 'frozen', cond, m) for m in METRICS}
        for fam in FAMILIES:
            if fam == 'frozen' or not fam_jobs(jobs, fam) or cond not in jobs[fam_jobs(jobs, fam)[0]]['conds']:
                continue
            for m in METRICS:
                pv = per_slot(jobs, fam, cond, m)
                common = sorted(set(pv) & set(fz[m]))
                ps, fs = per_song({k: pv[k] for k in common}), per_song({k: fz[m][k] for k in common})
                diffs = [ps[s] - fs[s] for s in ps]
                slot_diff = {k: pv[k] - fz[m][k] for k in common}
                _, tbl = song_table(slot_diff)
                hm, hlo, hhi = hier_bootstrap(tbl)
                seeds = {}
                for j in fam_jobs(jobs, fam):
                    pj = per_song({(r['song'], r['start'], r['draw']): r[m] for r in jobs[j]['conds'][cond]})
                    seeds[jobs[j]['seed']] = float(np.mean(list(pj.values())))
                ci_rows.append(dict(panel=panel, policy=fam, metric=m, draws_per_song=tbl.shape[1],
                                    policy_mean=float(np.mean(list(ps.values()))),
                                    frozen_mean=float(np.mean(list(fs.values()))),
                                    **{k: v for k, v in contrast_row('policy - frozen', m, diffs).items()
                                       if k not in ('contrast', 'metric')},
                                    hier_ci_lo=hlo, hier_ci_hi=hhi,
                                    seed_means=json.dumps(seeds)))
    write_csv('q5_high_draw_cis.csv', ci_rows)
    summary['q5'] = dict(endpoints=endpoint_rows, near_off=near_off, high_draw=ci_rows)

    plt = plt_setup()
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
    ax = axes[0]
    for fam in FAMILIES[1:]:
        C = [c for c in curve_rows if c['policy'] == fam]
        if not C:
            continue
        xs = sorted({c['beat_dist_frames'] for c in C})
        ys = [np.mean([c['kl_rev'] for c in C if c['beat_dist_frames'] == x]) for x in xs]
        ax.plot(np.array(xs) * 1000 / 60, ys, color=COLORS[fam], label=LABEL[fam], lw=1.6)
    ax.set_yscale('log')
    ax.set_xlabel('token distance to nearest beat (ms)')
    ax.set_ylabel('KL(π0‖πθ) per step (nats)')
    ax.set_title('Where policies drift', fontsize=9, loc='left')
    ax.legend(fontsize=5.5)
    ax = axes[1]
    fams = [f for f in FAMILIES[1:] if any(r['policy'] == f for r in endpoint_rows)]
    for i, fam in enumerate(fams):
        E = [r for r in endpoint_rows if r['policy'] == fam]
        up = np.mean([r['kl_rev_upper'] for r in E])
        lo = np.mean([r['kl_rev_lower'] for r in E])
        ax.bar(i - 0.18, up, 0.34, color=COLORS[fam])
        ax.bar(i + 0.18, lo, 0.34, color=COLORS[fam], alpha=0.45)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([SHORT[f] for f in fams], fontsize=6.5)
    ax.set_ylabel('KL(π0‖πθ) per branch-step')
    ax.set_title('Upper (solid) / lower (light)', fontsize=9, loc='left')
    ax = axes[2]
    for r in endpoint_rows:
        if r['policy'] == 'frozen':
            continue
        seen = r['policy'] in [t.get_label() for t in ax.collections]
        ax.scatter(r['kl_rev_seq_nats'], r['human_dnll_test'], s=30, color=COLORS[r['policy']], edgecolor='white', lw=0.6,
                   label=None if seen else r['policy'])
    ax.axhline(0, color='#8a8984', lw=0.8)
    ax.set_xscale('log')
    ax.set_xticks([0.2, 0.5, 1, 2])
    ax.set_xticklabels(['0.2', '0.5', '1', '2'])
    ax.minorticks_off()
    ax.set_xlabel('KL(π0‖πθ) per sequence (nats)')
    ax.set_ylabel('Δ held-out human NLL (nats/step)')
    ax.set_title('Drift vs. human likelihood', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q5_kl_anatomy.png')
    plt.close(fig)

    # forest plot of high-draw CIs
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    fams = [f for f in FAMILIES[1:] if any(r['policy'] == f for r in ci_rows)]
    for ax, panel in zip(axes, ('reserved_test', 'finedance_test')):
        for i, fam in enumerate(fams):
            r = next((x for x in ci_rows if x['panel'] == panel and x['policy'] == fam and x['metric'] == 'f1_100ms'), None)
            if r is None:
                continue
            ax.plot([r['ci_lo'], r['ci_hi']], [i, i], color=COLORS[fam], lw=2)
            ax.scatter(r['delta'], i, color=COLORS[fam], s=36, zorder=3, edgecolor='white')
            ax.annotate(f"p={r['p_signflip']:.3f}", (r['ci_hi'], i), xytext=(4, -3), textcoords='offset points', fontsize=6.5,
                        color='#52514e')
        ax.axvline(0, color='#0b0b0b', lw=0.8)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([LABEL[f] for f in fams], fontsize=7)
        ax.set_xlabel('Δ F1@100 vs Frozen (song-level 95% CI)')
        ax.set_title('AIST++ reserved test' if panel == 'reserved_test' else 'FineDance-12', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_q5_high_draw_cis.png')
    plt.close(fig)


# ============================================================ cross-question synthesis
def synthesis(jobs):
    from scipy.stats import spearmanr
    E = {r['job']: r for r in summary['q5']['endpoints']}
    fz_rt = per_song(per_slot(jobs, 'frozen', 'rt_matched', 'f1_100ms'))
    fz_fd = per_song(per_slot(jobs, 'frozen', 'fd_matched', 'f1_100ms'))
    rows = []
    for j, v in jobs.items():
        if v['family'] == 'frozen' or j not in E:
            continue
        rt = per_song({(r['song'], r['start'], r['draw']): r['f1_100ms'] for r in v['conds']['rt_matched']})
        row = dict(job=j, policy=v['family'], kl_rev_seq_nats=E[j]['kl_rev_seq_nats'],
                   human_dnll_test=E[j]['human_dnll_test'], delta_entropy=E[j]['delta_entropy'],
                   d_f1_aist=float(np.mean([rt[s] - fz_rt[s] for s in rt])))
        if 'fd_matched' in v['conds']:
            fd = per_song({(r['song'], r['start'], r['draw']): r['f1_100ms'] for r in v['conds']['fd_matched']})
            row['d_f1_fd'] = float(np.mean([fd[s] - fz_fd[s] for s in fd]))
        rows.append(row)
    write_csv('synthesis_endpoints.csv', rows)
    corr = []
    for x in ('kl_rev_seq_nats', 'human_dnll_test', 'delta_entropy'):
        for y in ('d_f1_aist', 'd_f1_fd'):
            R = [r for r in rows if y in r]
            rho, p = spearmanr([r[x] for r in R], [r[y] for r in R])
            corr.append(dict(x=x, y=y, n=len(R), spearman_rho=float(rho), p=float(p)))
    write_csv('synthesis_correlations.csv', corr)
    # pooled extractor-shift effect across the four fine-tuned Q3 policies (per song, averaged over policies)
    fams = [f for f in ('bc_only', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded') if fam_jobs(jobs, f)]
    cell = lambda fam, cond, src: per_song(per_slot(jobs, fam, cond, None, 4,
                                                    fn=lambda r: rescore(r, src, stop=FD_STOP)['f1_100ms']))
    fzA, fzL = cell('frozen', 'rt_matched', 'native'), cell('frozen', 'rt_librosa', 'librosa')
    eff = defaultdict(list)
    for fam in fams:
        A, L = cell(fam, 'rt_matched', 'native'), cell(fam, 'rt_librosa', 'librosa')
        for s in TEST_SONGS:
            eff[s].append((L[s] - fzL[s]) - (A[s] - fzA[s]))
    pooled = contrast_row('pooled fine-tuned: advantage(librosa) - advantage(native)', 'f1_100ms',
                          [float(np.mean(eff[s])) for s in TEST_SONGS])
    # frozen's own absolute drops: native->librosa (AIST, 12 s) and AIST librosa -> FineDance (unpaired songs)
    pooled['frozen_native_to_librosa'] = float(np.mean([fzL[s] - fzA[s] for s in TEST_SONGS]))
    write_csv('synthesis_pooled_extractor.csv', [pooled])
    summary['synthesis'] = dict(endpoints=rows, correlations=corr, pooled_extractor=pooled)


def main():
    run = Path(sys.argv[1]).resolve()
    print('fast scorer verified, worst abs err', verify_fast())
    jobs = load_run(run)
    print('jobs:', list(jobs))
    for name, fn in (('q1', q1), ('q2', q2), ('q3', q3), ('q4', q4), ('q5', q5), ('synthesis', synthesis)):
        print('running', name, flush=True)
        fn(jobs)
    summary['run'] = str(run.relative_to(ROOT))
    save_json(OUT / 'summary.json', summary)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
