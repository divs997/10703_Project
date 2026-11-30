"""ExIt Stage 4 analysis: high-draw CRN tables, causal music interventions, diversity, KL anatomy, human NLL.

Inputs: an eval run dir runs/expert_iteration/<eval_run>/ with job dirs `frozen` and `<family>-<seed>` produced by
scripts/exit_eval.py (row format identical to scripts/diag_eval.py). Families are seed-averaged per CRN slot, then
per song; CIs are song-level paired bootstraps (20,000 resamples) with exact sign-flip p-values (diag_common).

Run: python -m scripts.exit_analyze runs/expert_iteration/<eval_run> [--screen runs/expert_iteration/<screen_run>]
Writes reports/expert_iteration/{*.csv, fig_*.png, summary.json}.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.diag_common import contrast_row, hier_bootstrap
from scripts.exit_common import EXIT_REPORTS, FD_STOP, FIRST, ROOT, STOP, TEST_SONGS, save_json

OUT = EXIT_REPORTS
FAMILIES = ['frozen', 'exit_sft_head', 'exit_sft_repr', 'exit_dpo_head', 'exit_dpo_repr']
LABEL = {'frozen': 'Frozen N=1', 'exit_sft_head': 'ExIt-SFT+KL, head', 'exit_sft_repr': 'ExIt-SFT+KL, music+LoRA',
         'exit_dpo_head': 'ExIt-DPO+KL, head', 'exit_dpo_repr': 'ExIt-DPO+KL, music+LoRA'}
SHORT = {'frozen': 'Frozen', 'exit_sft_head': 'SFT\nhead', 'exit_sft_repr': 'SFT\nmusic+LoRA',
         'exit_dpo_head': 'DPO\nhead', 'exit_dpo_repr': 'DPO\nmusic+LoRA'}
COLORS = {'frozen': '#52514e', 'exit_sft_head': '#2a78d6', 'exit_sft_repr': '#1baf7a', 'exit_dpo_head': '#eb6834',
          'exit_dpo_repr': '#6250d6'}
MAIN = ('f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'phase_null_f1_100', 'phase_gain', 'rms_jerk',
        'stationary_fraction', 'root_travel', 'motion_events_per_s')
summary = {}


def write_csv(name, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def load_run(run):
    jobs = {}
    for d in sorted(p for p in Path(run).iterdir() if p.is_dir() and
                    ((p / 'complete.json').exists() or (p / 'partial.json').exists())):
        fam, seed = (d.name.rsplit('-', 1) + [None])[:2] if d.name != 'frozen' else ('frozen', None)
        conds = {}
        for f in d.glob('*.json'):
            obj = json.loads(f.read_text())
            if isinstance(obj, list):            # condition row files only (skip complete/summary/provenance)
                conds[f.stem] = obj
        for rows in conds.values():
            for r in rows:
                r['phase_gain'] = r['f1_100ms'] - r['phase_null_f1_100']
        jobs[d.name] = dict(family=fam, seed=seed, dir=d, conds=conds)
    return jobs


def fam_jobs(jobs, fam):
    return [j for j, v in jobs.items() if v['family'] == fam]


def per_slot(jobs, fam, cond, metric, max_draw=None):
    acc = defaultdict(list)
    for j in fam_jobs(jobs, fam):
        for r in jobs[j]['conds'].get(cond, []):
            if max_draw is not None and r['draw'] >= max_draw:
                continue
            acc[(r['song'], r['start'], r['draw'])].append(r[metric])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def per_song(slots):
    acc = defaultdict(list)
    for (s, _, _), v in slots.items():
        acc[s].append(v)
    return {s: float(np.mean(v)) for s, v in sorted(acc.items())}


def diffs(a, b):
    common = sorted(set(a) & set(b))
    pa, pb = per_song({k: a[k] for k in common}), per_song({k: b[k] for k in common})
    return [pa[s] - pb[s] for s in pa], common


def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 160,
                         'savefig.bbox': 'tight', 'axes.titleweight': 'bold'})
    return plt


# ================================================================= A + B: main table and contrasts
def main_tables(jobs, fams):
    table, contrasts, seed_rows = [], [], []
    for panel, cond in (('AIST++ reserved_test', 'rt_matched'), ('FineDance-12', 'fd_matched')):
        have = [f for f in fams if any(cond in jobs[j]['conds'] for j in fam_jobs(jobs, f))]
        for fam in have:
            row = dict(panel=panel, policy=fam, label=LABEL[fam],
                       seeds=sum(cond in jobs[j]['conds'] for j in fam_jobs(jobs, fam)))
            for m in MAIN:
                row[m] = float(np.mean(list(per_song(per_slot(jobs, fam, cond, m)).values())))
            dup = 0
            for j in fam_jobs(jobs, fam):
                groups = defaultdict(list)
                for r in jobs[j]['conds'].get(cond, []):
                    groups[(r['song'], r['start'])].append(r['code_sha256'])
                dup += sum(a == b for g in groups.values() for a, b in combinations(g, 2))
            row['duplicate_pairs'] = dup
            row['draws_per_song'] = len({(k[1], k[2]) for k in per_slot(jobs, fam, cond, 'f1_100ms')})
            table.append(row)
            for j in [j for j in fam_jobs(jobs, fam) if cond in jobs[j]['conds']]:
                R = jobs[j]['conds'][cond]
                ps = {m: per_song({(r['song'], r['start'], r['draw']): r[m] for r in R}) for m in ('f1_100ms', 'phase_gain')}
                seed_rows.append(dict(panel=panel, job=j, policy=fam, seed=jobs[j]['seed'],
                                      f1_100ms=float(np.mean(list(ps['f1_100ms'].values()))),
                                      phase_gain=float(np.mean(list(ps['phase_gain'].values())))))
            # is F1 above the phase null? (song-level)
            g = per_song(per_slot(jobs, fam, cond, 'phase_gain'))
            contrasts.append(dict(panel=panel, policy=fam, **contrast_row('F1 - phase_null', 'phase_gain', list(g.values()))))
        fz = {m: per_slot(jobs, 'frozen', cond, m) for m in MAIN}
        for fam in have:
            if fam == 'frozen':
                continue
            for m in ('f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'phase_gain', 'phase_null_f1_100', 'rms_jerk',
                      'stationary_fraction'):
                pv = per_slot(jobs, fam, cond, m)
                d, common = diffs(pv, fz[m])
                slot = {k: pv[k] - fz[m][k] for k in common}
                songs = sorted({k[0] for k in slot})
                slots = sorted({(k[1], k[2]) for k in slot})
                _, hlo, hhi = hier_bootstrap(np.array([[slot[(s, a, b)] for a, b in slots] for s in songs]))
                contrasts.append(dict(panel=panel, policy=fam, hier_ci_lo=hlo, hier_ci_hi=hhi,
                                      **contrast_row('policy - frozen', m, d)))
        # 2x2 factorial contrasts
        pairs = [('exit_sft_repr', 'exit_sft_head', 'SFT: music+LoRA - head'),
                 ('exit_dpo_repr', 'exit_dpo_head', 'DPO: music+LoRA - head'),
                 ('exit_dpo_head', 'exit_sft_head', 'head: DPO - SFT'),
                 ('exit_dpo_repr', 'exit_sft_repr', 'music+LoRA: DPO - SFT')]
        for a, b, name in pairs:
            if a not in have or b not in have:
                continue
            for m in ('f1_100ms', 'phase_gain', 'bas', 'alt_f1_100ms', 'f1_50ms'):
                d, _ = diffs(per_slot(jobs, a, cond, m), per_slot(jobs, b, cond, m))
                contrasts.append(dict(panel=panel, policy=f'{a} vs {b}', **contrast_row(name, m, d)))
        if all(f in have for f in ('exit_sft_repr', 'exit_sft_head', 'exit_dpo_repr', 'exit_dpo_head')):
            for m in ('f1_100ms', 'phase_gain'):
                v = {f: per_song(per_slot(jobs, f, cond, m)) for f in fams}
                d = [(v['exit_dpo_repr'][s] - v['exit_dpo_head'][s]) - (v['exit_sft_repr'][s] - v['exit_sft_head'][s])
                     for s in v['frozen']]
                contrasts.append(dict(panel=panel, policy='interaction',
                                      **contrast_row('(repr-head)_DPO - (repr-head)_SFT', m, d)))
    write_csv('main_table.csv', table)
    write_csv('main_contrasts.csv', contrasts)
    write_csv('main_by_seed.csv', seed_rows)
    summary['main'] = dict(table=table, contrasts=contrasts, by_seed=seed_rows)
    return table, contrasts


# ================================================================= C: causal music interventions
def causal(jobs, fams):
    rows, contr = [], []
    base = {}
    for fam in fams:
        m = per_slot(jobs, fam, 'rt_matched', 'f1_100ms', max_draw=4)
        sh = per_slot(jobs, fam, 'rt_shift250', 'f1_100ms')
        sw = per_slot(jobs, fam, 'rt_swap', 'f1_100ms')
        nl = per_slot(jobs, fam, 'rt_matched', 'phase_null_f1_100', max_draw=4)
        if not sh or not sw:
            continue
        d_swap, _ = diffs(m, sw)
        d_shift, _ = diffs(m, sh)
        base[fam] = (dict(zip(sorted(per_song(m)), d_swap)), dict(zip(sorted(per_song(m)), d_shift)))
        rows.append(dict(policy=fam, f1_matched=float(np.mean(list(per_song(m).values()))),
                         f1_shift250=float(np.mean(list(per_song(sh).values()))),
                         f1_swap=float(np.mean(list(per_song(sw).values()))),
                         phase_null=float(np.mean(list(per_song(nl).values()))),
                         delta_swap=float(np.mean(d_swap)), delta_shift250=float(np.mean(d_shift))))
        contr.append(dict(policy=fam, **contrast_row('matched - swapped', 'f1_100ms', d_swap)))
        contr.append(dict(policy=fam, **contrast_row('matched - shift250', 'f1_100ms', d_shift)))
    for fam in fams:
        if fam == 'frozen' or fam not in base or 'frozen' not in base:
            continue
        for i, name in ((0, 'swap'), (1, 'shift250')):
            a, b = base[fam][i], base['frozen'][i]
            contr.append(dict(policy=fam, **contrast_row(f'DiD vs Frozen ({name})', 'f1_100ms', [a[s] - b[s] for s in a])))
    write_csv('causal_music.csv', rows)
    write_csv('causal_contrasts.csv', contr)
    summary['causal'] = dict(rows=rows, contrasts=contr)
    return rows, contr


# ================================================================= D: diversity
def diversity(jobs, fams):
    feats = {}
    for j, v in jobs.items():
        p = v['dir'] / 'diversity.npz'
        if p.exists():
            with np.load(p) as d:
                feats[j] = {k: d[k] for k in d.files}
    if not feats:
        print('no diversity.npz (run scripts.diag_diversity-style decoding first)')
        return []
    allk = np.concatenate([f['kin'] for f in feats.values()])
    allg = np.concatenate([f['man'] for f in feats.values()])
    kmu, ksd, gmu, gsd = allk.mean(0), allk.std(0) + 1e-10, allg.mean(0), allg.std(0) + 1e-10

    def pdist(X):
        return float(np.mean([np.linalg.norm(X[a] - X[b]) for a, b in combinations(range(len(X)), 2)]))

    groups = []
    for j, f in feats.items():
        for gi, (s, st) in enumerate(zip(f['group_songs'], f['group_starts'])):
            m = (f['songs'] == s) & (f['starts'] == st)
            iu = np.triu_indices(int(m.sum()), 1)
            groups.append(dict(job=j, policy=jobs[j]['family'], song=str(s), start=int(st),
                               speed_distance=pdist(f['sig'][m]), pose_l2=float(f['pose_l2'][gi][iu].mean()),
                               pose_l2_shift=float(f['pose_l2_shift'][gi][iu].mean()),
                               dist_k=pdist((f['kin'][m] - kmu) / ksd), dist_g=pdist((f['man'][m] - gmu) / gsd),
                               mean_speed_spread=pdist(f['mean_speed'][m][:, None]),
                               stationary=float(f['stationary'][m].mean())))
    metrics = ('speed_distance', 'pose_l2', 'pose_l2_shift', 'dist_k', 'dist_g', 'mean_speed_spread')
    fs = {}
    for fam in fams:
        for mname in metrics:
            acc = defaultdict(list)
            for g in groups:
                if g['policy'] == fam:
                    acc[g['song']].append(g[mname])
            if acc:
                fs[(fam, mname)] = {s: float(np.mean(v)) for s, v in acc.items()}
    table, contr = [], []
    for fam in fams:
        if (fam, 'speed_distance') not in fs:
            continue
        row = dict(policy=fam)
        for mname in metrics:
            v = float(np.mean(list(fs[(fam, mname)].values())))
            row[mname] = v
            if fam != 'frozen':
                f0 = float(np.mean(list(fs[('frozen', mname)].values())))
                row[mname + '_pct_frozen'] = 100 * v / f0
                a, b = fs[(fam, mname)], fs[('frozen', mname)]
                contr.append(dict(policy=fam, **contrast_row('policy - frozen', mname, [a[s] - b[s] for s in a])))
        table.append(row)
    write_csv('diversity.csv', table)
    write_csv('diversity_contrasts.csv', contr)
    write_csv('diversity_by_group.csv', groups)
    summary['diversity'] = dict(table=table, contrasts=contr)
    return table


# ================================================================= E: KL anatomy + held-out human NLL
def kl_anatomy(jobs, fams):
    from scripts.diag_common import beat_frames, native_beats
    beats = {s: beat_frames(native_beats('reserved_test', s)) for s in TEST_SONGS}
    centers = 8 * (np.arange(150) + 1) + 3.5
    dist = {s: np.abs(centers[:, None] - b[None, :]).min(axis=1) for s, b in beats.items()}
    rows, curve, tests = [], [], []
    for j, v in sorted(jobs.items()):
        if v['family'] not in fams:
            continue
        p = v['dir'] / 'rt_matched_steps.npz'
        tfp = v['dir'] / 'teacher_forced.npz'
        if not p.exists():
            continue
        with np.load(p) as d:
            S = {k: d[k] for k in d.files}
        R = v['conds']['rt_matched']
        D = np.stack([dist[r['song']] for r in R])
        kl = S['kl_rev'].sum(-1)                                   # KL(pi_0 || pi_theta) per step [N,150]
        row = dict(job=j, policy=v['family'], seed=v['seed'],
                   kl_rev_seq_nats=float(kl.sum(-1).mean()), kl_fwd_seq_nats=float(S['kl_fwd'].sum(-1).sum(-1).mean()),
                   kl_rev_upper_share=float(S['kl_rev'][..., 0].sum() / max(S['kl_rev'].sum(), 1e-12)),
                   top5pct_share=float(np.sort(kl.ravel())[::-1][:int(0.05 * kl.size)].sum() / max(kl.sum(), 1e-12)),
                   delta_entropy=float((S['ent_theta'] - S['ent_ref']).sum(-1).mean()),
                   argmax_agree=float(S['argmax_agree'].mean()),
                   kl_near_beat=float(kl[D <= 4].mean()), kl_off_beat=float(kl[D > 8].mean()))
        row['near_over_off'] = row['kl_near_beat'] / row['kl_off_beat'] if row['kl_off_beat'] > 0 else np.nan
        lr = []
        for s in TEST_SONGS:
            m = np.array([r['song'] == s for r in R])
            k, Ds = kl[m], D[m]
            if (Ds > 8).any() and k[Ds > 8].mean() > 0:
                lr.append(float(np.log(k[Ds <= 4].mean() / k[Ds > 8].mean())))
        row['log_near_off_by_song'] = json.dumps([round(x, 4) for x in lr])
        if v['family'] != 'frozen' and lr:
            tests.append(dict(job=j, policy=v['family'], **contrast_row('log KL(near)/KL(off)', 'kl_rev', lr)))
        if tfp.exists():
            tf = np.load(tfp)
            test_idx = [i for i, s in enumerate(tf['songs']) if str(s) in TEST_SONGS]
            dn = (tf['nll_theta'] - tf['nll_ref']).sum(-1)
            row.update(human_nll_ref=float(tf['nll_ref'].sum(-1)[test_idx].mean()),
                       human_dnll_test=float(dn[test_idx].mean()), human_dnll_all=float(dn.mean()))
        pf = v['dir'] / 'fd_matched_steps.npz'
        if pf.exists():
            with np.load(pf) as d:
                row['fd_kl_rev_seq_nats'] = float(d['kl_rev'].sum(-1).sum(-1).mean())
        rows.append(row)
        for dd in range(0, 16, 2):
            m = (D >= dd) & (D < dd + 2)
            if m.any():
                curve.append(dict(job=j, policy=v['family'], beat_dist_frames=dd, kl_rev=float(kl[m].mean())))
    fam_rows = []
    for fam in fams:
        E = [r for r in rows if r['policy'] == fam]
        if not E:
            continue
        keys = [k for k in E[0] if isinstance(E[0][k], float)]
        fam_rows.append(dict(policy=fam, **{k: float(np.nanmean([r[k] for r in E if k in r])) for k in keys}))
    write_csv('kl_anatomy_by_endpoint.csv', rows)
    write_csv('kl_anatomy.csv', fam_rows)
    write_csv('kl_near_off_tests.csv', tests)
    write_csv('kl_beat_curve.csv', curve)
    summary['kl'] = dict(endpoints=rows, families=fam_rows, near_off_tests=tests)
    return fam_rows, curve


# ================================================================= F: in-distribution (training-song) diagnostic
def train_diag(jobs, fams):
    rows, contr = [], []
    vals = {}
    for fam in fams:
        m = per_slot(jobs, fam, 'tr_matched', 'f1_100ms')
        if not m:
            continue
        g = per_slot(jobs, fam, 'tr_matched', 'phase_gain')
        nl = per_slot(jobs, fam, 'tr_matched', 'phase_null_f1_100')
        sh = per_slot(jobs, fam, 'tr_shift250', 'f1_100ms')
        m2 = per_slot(jobs, fam, 'tr_matched', 'f1_100ms', max_draw=2)
        row = dict(policy=fam, seeds=json.dumps(sorted({jobs[j]['seed'] for j in fam_jobs(jobs, fam)
                                                       if 'tr_matched' in jobs[j]['conds']})),
                   f1_matched=float(np.mean(list(per_song(m).values()))),
                   phase_null=float(np.mean(list(per_song(nl).values()))),
                   phase_gain=float(np.mean(list(per_song(g).values()))))
        contr.append(dict(policy=fam, **contrast_row('train songs: F1 - phase_null', 'phase_gain', list(per_song(g).values()))))
        if sh:
            d, _ = diffs(m2, sh)
            row.update(f1_shift250=float(np.mean(list(per_song(sh).values()))), delta_shift250=float(np.mean(d)))
            contr.append(dict(policy=fam, **contrast_row('train songs: matched - shift250', 'f1_100ms', d)))
            vals[fam] = dict(zip(sorted(per_song(m2)), d))
        rows.append(row)
        if fam != 'frozen' and 'frozen' in fams:
            d, _ = diffs(g, per_slot(jobs, 'frozen', 'tr_matched', 'phase_gain'))
            contr.append(dict(policy=fam, **contrast_row('train songs: gain policy - frozen', 'phase_gain', d)))
    for fam in vals:
        if fam != 'frozen' and 'frozen' in vals:
            a, b = vals[fam], vals['frozen']
            contr.append(dict(policy=fam, **contrast_row('train songs: DiD shift250 vs Frozen', 'f1_100ms',
                                                         [a[s] - b[s] for s in a])))
    write_csv('train_songs_diag.csv', rows)
    write_csv('train_songs_contrasts.csv', contr)
    summary['train_songs'] = dict(rows=rows, contrasts=contr)
    return rows


# ================================================================= figures
def figures(table, causal_rows, curve, fams):
    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, panel in zip(axes, ('AIST++ reserved_test', 'FineDance-12')):
        T = [r for r in table if r['panel'] == panel]
        for i, r in enumerate(T):
            ax.plot([i, i], [r['phase_null_f1_100'], r['f1_100ms']], color='#c3c2b7', lw=2, zorder=1)
            ax.scatter(i, r['phase_null_f1_100'], s=34, facecolor='white', edgecolor=COLORS[r['policy']], lw=1.5, zorder=2)
            ax.scatter(i, r['f1_100ms'], s=40, color=COLORS[r['policy']], zorder=3)
        ax.set_xticks(range(len(T)))
        ax.set_xticklabels([SHORT[r['policy']] for r in T], fontsize=6.5)
        ax.set_title(panel, fontsize=9, loc='left')
    axes[0].set_ylabel('F1@100 (filled) vs phase null (open)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_f1_vs_phase_null.png')
    plt.close(fig)

    if causal_rows:
        fig, ax = plt.subplots(figsize=(5.4, 2.8))
        w = 0.2
        for i, r in enumerate(causal_rows):
            for k, (key, c) in enumerate((('f1_matched', '#0b0b0b'), ('f1_shift250', '#eb6834'), ('f1_swap', '#2a78d6'))):
                ax.bar(i + (k - 1) * w, r[key], w * 0.9, color=c, label=key.replace('f1_', '') if i == 0 else None)
            ax.plot([i - 1.6 * w, i + 1.6 * w], [r['phase_null']] * 2, color='#8a8984', lw=1, ls='--')
        ax.set_ylim(0.35, max(r['f1_matched'] for r in causal_rows) + 0.03)
        ax.set_xticks(range(len(causal_rows)))
        ax.set_xticklabels([SHORT[r['policy']] for r in causal_rows], fontsize=6.5)
        ax.set_ylabel('F1@100 (reserved test, 8 draws/song)')
        ax.set_title('Causal music interventions (dashed: phase null)', fontsize=9, loc='left')
        ax.legend(fontsize=6.5, ncol=3, loc='upper left')
        fig.tight_layout()
        fig.savefig(OUT / 'fig_causal_music.png')
        plt.close(fig)

    if curve:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        for fam in fams[1:]:
            C = [c for c in curve if c['policy'] == fam]
            if not C:
                continue
            xs = sorted({c['beat_dist_frames'] for c in C})
            ys = [np.mean([c['kl_rev'] for c in C if c['beat_dist_frames'] == x]) for x in xs]
            ax.plot(np.array(xs) * 1000 / 60, ys, color=COLORS[fam], label=LABEL[fam], lw=1.6)
        ax.set_yscale('log')
        ax.set_xlabel('token distance to nearest beat (ms)')
        ax.set_ylabel('KL(π0‖πθ) per step (nats)')
        ax.set_title('Where ExIt policies move away from π0', fontsize=9, loc='left')
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(OUT / 'fig_kl_beat_curve.png')
        plt.close(fig)


def generalization_fig(table, train_rows, fams):
    """Phase-lock gain (F1@100 - phase null) in-distribution vs unseen songs, with the SMC-8 teacher reference."""
    audit = EXIT_REPORTS / 'buffer_audit.json'
    teacher = json.loads(audit.read_text())['summary']['smc8']['phase_gain'] if audit.exists() else None
    tr = {r['policy']: r['phase_gain'] for r in train_rows}
    rt = {r['policy']: r['phase_gain'] for r in table if r['panel'].startswith('AIST')}
    fd = {r['policy']: r['phase_gain'] for r in table if r['panel'].startswith('Fine')}
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    w = 0.26
    show = [f for f in fams if f in tr]
    for i, fam in enumerate(show):
        for k, (vals, c, lab) in enumerate(((tr, '#0b0b0b', 'training songs (seen music)'),
                                            (rt, '#2a78d6', 'AIST++ reserved test (unseen)'),
                                            (fd, '#eb6834', 'FineDance-12 (unseen, OOD)'))):
            if fam in vals:
                ax.bar(i + (k - 1) * w, vals[fam], w * 0.9, color=c, label=lab if i == 0 else None)
    if teacher is not None:
        ax.axhline(teacher, color='#1baf7a', lw=1.2, ls='--')
        ax.text(len(show) - 0.5, teacher, f'SMC-8 teacher on training songs +{teacher:.3f}', ha='right', va='bottom',
                fontsize=6.5, color='#1baf7a')
    ax.axhline(0, color='#8a8984', lw=0.8)
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels([SHORT[f] for f in show], fontsize=6.5)
    ax.set_ylabel('F1@100 − phase null')
    ax.set_title('Distilled phase-locking stays on the training songs', fontsize=9, loc='left')
    ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout()
    fig.savefig(OUT / 'fig_generalization_gap.png')
    plt.close(fig)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--seeds', default='42', help='training seeds to include (comma list); Frozen always included')
    ap.add_argument('--out', default='', help='subdirectory of reports/expert_iteration for this analysis')
    args = ap.parse_args()
    if args.out:
        OUT = EXIT_REPORTS / args.out
    seeds = set(args.seeds.split(','))
    jobs = {j: v for j, v in load_run(args.run).items() if v['family'] == 'frozen' or v['seed'] in seeds}
    fams = [f for f in FAMILIES if fam_jobs(jobs, f)]
    print('families:', {f: fam_jobs(jobs, f) for f in fams})
    table, contr = main_tables(jobs, fams)
    crow, _ = causal(jobs, fams)
    diversity(jobs, fams)
    _, curve = kl_anatomy(jobs, fams)
    train_rows = train_diag(jobs, fams)
    figures(table, crow, curve, fams)
    generalization_fig(table, train_rows, fams)
    save_json(OUT / 'summary.json', summary)
    for r in table:
        print(f"{r['panel']:22s} {r['policy']:15s} F1={r['f1_100ms']:.4f} null={r['phase_null_f1_100']:.4f} "
              f"gain={r['phase_gain']:+.4f} alt={r['alt_f1_100ms']:.4f} bas={r['bas']:.4f} jerk={r['rms_jerk']:.0f} "
              f"stat={r['stationary_fraction']:.4f} dup={r['duplicate_pairs']}")


if __name__ == '__main__':
    main()
