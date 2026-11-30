"""Summaries, paired statistics and figures for the musicality-RL study.

  python -m scripts.music_rl_summarize phase1
  python -m scripts.music_rl_summarize run runs/musicality_rl/<run_id> --tag screen [--decode-div]

Statistics: song is the unit. Each policy is compared to Frozen on the *same* CRN noise slots
(song, start, draw); the per-song mean difference is bootstrapped (20k) and tested with an exact sign-flip test.
Delta_music = metric(matched conditioning) - metric(swapped conditioning), both scored against the true song.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.diag_common import ROOT, paired_bootstrap, signflip_p

REPORT = ROOT / 'reports/musicality_rl'
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
COLOR = {
    'human': '#008300', 'frozen': '#52514e', 'head_beat_dpo': '#2a78d6', 'head_musicality_dpo': '#eb6834',
    'mt_musicality_dpo': '#1baf7a', 'lora_musicality_dpo': '#eda100', 'mt_beat_dpo': '#e87ba4',
    'trackb_dpo_gated': '#6250d6', 'human_swapped': '#86b6ef', 'mt_mus_demo': '#c2362b',
    'head_mus_demo': '#0b8fa8', 'lora_mus_demo': '#9a6a00', 'head_mus_strong': '#8a5cc2', 'mt_demo_only': '#e07a1f',
}
LABEL = {
    'frozen': 'Frozen', 'head_beat_dpo': 'head · beat DPO', 'head_musicality_dpo': 'head · musicality DPO',
    'mt_musicality_dpo': 'music_trans · musicality DPO', 'lora_musicality_dpo': 'LoRA(base top-2) · musicality DPO',
    'mt_beat_dpo': 'music_trans · beat DPO', 'trackb_dpo_gated': 'Track B dpo_gated (38 songs)',
    'mt_mus_demo': 'music_trans · musicality DPO + demos', 'head_mus_demo': 'head · musicality DPO + demos',
    'lora_mus_demo': 'LoRA · musicality DPO + demos', 'head_mus_strong': 'head · musicality DPO (strong)',
    'mt_demo_only': 'music_trans · demos only (no DPO)',
}
METRICS = ('f1_100ms', 'f1_50ms', 'bas', 'accent', 'groove_plv', 'energy_corr', 'rms_jerk', 'stationary_fraction',
           'foot_skate', 'mean_joint_speed', 'root_travel', 'kl_ref')


def family(endpoint: str) -> str:
    if endpoint.endswith('-pooled'):
        return endpoint[:-len('-pooled')]
    return endpoint.rsplit('-', 1)[0] if endpoint[-3:-2] == '-' else endpoint


def seed_tag(endpoint: str) -> str:
    if endpoint.endswith('-pooled'):
        return ' (seeds 42+43)'
    return '' if family(endpoint) == endpoint else f' ({endpoint[-2:]})'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': GRID,
                         'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
    return plt


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ====================================================================== phase 1
def phase1():
    plt = _plt()
    out = REPORT
    out.mkdir(parents=True, exist_ok=True)
    a = json.loads((ROOT / 'runs/musicality_rl/phase1/audit.json').read_text())
    sel = json.loads((ROOT / 'runs/musicality_rl/phase1/selection.json').read_text())['table']
    lag = json.loads((ROOT / 'runs/musicality_rl/phase1/lag_profiles.json').read_text())
    acc, plv = 'onset_flux|speed|0.05', 'plv1|speed_abs'

    # --- (a) lag profile of matched-minus-swapped effect size
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for key, col, lab in (('onset_flux|speed|0.05', COLOR['head_musicality_dpo'], 'onset+flux × body speed (50 ms)'),
                          ('rms|speed|0.05', COLOR['head_beat_dpo'], 'loudness (MFCC-0) × body speed (50 ms)'),
                          ('onset_flux|speed|0.1', COLOR['mt_musicality_dpo'], 'onset+flux × body speed (100 ms)')):
        L = np.array(lag[key]['lags']) * 1000 / 60
        ax[0].plot(L, lag[key]['d'], color=col, lw=2, label=lab)
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].axvline(0, color=GRID, lw=0.8)
    ax[0].set_xlabel('motion lag relative to audio (ms)')
    ax[0].set_ylabel("song-level effect size d\n(matched − swapped corr)")
    ax[0].set_title('Humans: body speed dips at audio onsets (105 clips, 38 songs)', fontsize=9, loc='left')
    ax[0].legend(fontsize=7, loc='upper right')
    # --- (b) scale sweep: beat-band vs coarse
    scales = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
    for au, col, lab in (('onset_flux', COLOR['head_musicality_dpo'], 'onset+flux'),
                         ('rms', COLOR['head_beat_dpo'], 'loudness'), ('flux', COLOR['mt_musicality_dpo'], 'flux')):
        ds = [next(t['song_d'] for t in sel if t['variant'] == f'{au}|speed|{s}') for s in scales]
        ax[1].plot(scales, ds, marker='o', ms=5, color=col, lw=2, label=lab)
    ax[1].set_xscale('log')
    ax[1].set_xticks(scales)
    ax[1].set_xticklabels([f'{s:g}' for s in scales])
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_xlabel('smoothing scale σ (s), zero lag')
    ax[1].set_ylabel('effect size d')
    ax[1].set_title('Only the beat band (σ ≤ 100 ms) separates them', fontsize=9, loc='left')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'phase1_signal_selection.png', dpi=160)
    plt.close(fig)

    # --- (c) human vs policies on the two primary axes
    pol = a['policies']
    pts = []
    test = {'mHO2', 'mHO4', 'mJB0', 'mJB3', 'mLO0', 'mLO3', 'mPO0', 'mPO4'}
    for kind, lab in (('raw', 'Human (raw mocap)'), ('vq', 'Human (VQ recon)')):
        rr = [r for r in a['heldout_rows'] if r['kind'] == kind and r['song'] in test]
        pts.append((lab, 'human', -np.mean([r[acc][0] for r in rr]), np.mean([r[plv][0] for r in rr]),
                    -np.mean([r[acc][1] for r in rr]), np.mean([r[plv][1] for r in rr]),
                    np.mean([r['f1_100ms'] for r in rr])))
    for key, lab, fam in (('frozen|rt_matched', 'Frozen', 'frozen'),
                          ('dpo_gated-42|rt_matched', 'Track B dpo_gated s42', 'trackb_dpo_gated'),
                          ('dpo_gated-43|rt_matched', 'Track B dpo_gated s43', 'trackb_dpo_gated'),
                          ('bc_only-42|rt_matched', 'BC only s42', 'head_beat_dpo'),
                          ('bc_only-43|rt_matched', 'BC only s43', 'head_beat_dpo'),
                          ('awr_expanded-42|rt_matched', 'AWR expanded s42', 'mt_musicality_dpo'),
                          ('awr_expanded-43|rt_matched', 'AWR expanded s43', 'mt_musicality_dpo')):
        if key not in pol:
            continue
        rr = pol[key]
        pts.append((lab, fam, -np.mean([r[acc]['scored'] for r in rr]), np.mean([r[plv]['scored'] for r in rr]),
                    -np.mean([r[acc]['other'] for r in rr]), np.mean([r[plv]['other'] for r in rr]),
                    np.mean([r['f1_100ms'] for r in rr])))
    write_csv(out / 'phase1_human_vs_models.csv',
              [dict(source=p[0], accent_matched=p[2], groove_plv_matched=p[3], accent_swapped_null=p[4],
                    groove_plv_swapped_null=p[5], f1_100ms=p[6]) for p in pts])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    markers = {}
    for lab, fam, x, y, xs, ys, _ in pts:
        grp = lab.rsplit(' s4', 1)[0]
        mk = markers.setdefault(grp, 'osD^vP'[len(markers) % 6])
        ax.plot([xs, x], [ys, y], color=GRID, lw=1, zorder=1)
        ax.scatter([xs], [ys], s=40, marker=mk, facecolor='none', edgecolor=COLOR[fam], lw=1.2, zorder=2)
        ax.scatter([x], [y], s=60, marker=mk, color=COLOR[fam], edgecolor=SURF, lw=1.5, zorder=3,
                   label=grp if grp not in [h.get_label() for h in ax.collections] else None)
    ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.set_xlabel('accent coupling  −corr(onset envelope, body speed)   →  more musical')
    ax.set_ylabel('beat-phase groove locking (PLV)')
    ax.set_title('8 reserved-test songs: filled = matched music, hollow = swapped-song null', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(out / 'phase1_human_vs_models.png', dpi=160)
    plt.close(fig)

    # --- tables
    write_csv(out / 'phase1_heldout_confirmation.csv',
              [dict(kind=k, variant=v, **{kk: vv for kk, vv in s.items()})
               for k in ('raw', 'vq') for v, s in a['heldout_summary'][k].items() if isinstance(s, dict)])
    adv = []
    for name, v in a['adversarial'].items():
        adv.append(dict(control=name, accent=-v[acc], accent_swapped=(-v[acc + '|swap']) if acc + '|swap' in v else None,
                        groove_plv=v[plv], groove_plv_swapped=v.get(plv + '|swap'),
                        f1_100ms=v.get('f1_100ms'), rms_jerk=v.get('rms_jerk'),
                        stationary_fraction=v.get('stationary_fraction'),
                        mean_joint_speed=v.get('mean_joint_speed')))
    write_csv(out / 'phase1_adversarial_controls.csv', adv)
    print('phase1 figures + tables ->', out)


# ====================================================================== run summary
def load_run(run: Path):
    data = {}
    for d in sorted(run.glob('eval_*')):
        meta = d / 'complete.json'
        if not meta.exists():
            continue
        m = json.loads(meta.read_text())
        ep = m['endpoint']
        for f in d.glob('*_*.json'):
            if f.name in ('complete.json',) or f.name.endswith('_diversity.json'):
                continue
            stem = f.stem
            for cond in ('matched', 'swap'):
                if stem.endswith('_' + cond):
                    panel = stem[:-len(cond) - 1]
                    rows = json.loads(f.read_text())
                    div = d / f'{stem}_diversity.json'
                    data[(ep, panel, cond)] = dict(rows=rows, div=json.loads(div.read_text()) if div.exists() else None)
    return data


def decode_diversity(rows):
    """Local CPU fallback: per-(song,start) pose L2 + speed distance from stored codes."""
    import torch
    from tempfile import TemporaryDirectory
    from scripts.bc_update_probe import load_local_models
    from scripts.beat_metrics import quality
    starts = [[436, 289], [179, 387]]
    with TemporaryDirectory() as tmp:
        _, dec, _ = load_local_models(Path(tmp))
        dec.eval()
        groups = defaultdict(list)
        for r in rows:
            groups[(r['song'], r['start'])].append(r)
        out = {}
        for (s, st), rr in groups.items():
            codes = torch.tensor([[starts[st]] + r['codes'] for r in rr])
            with torch.no_grad():
                raw = dec.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).numpy()
            stop = raw.shape[1]
            P = raw[:, 8:stop:2].reshape(len(rr), -1, 24, 3).copy()
            P[:, :, 0] = 0
            sig = [np.asarray(quality(x[8:stop])['speed_signature']) for x in raw]
            n = len(rr)
            out[f'{s}|{st}'] = dict(
                pose_l2=float(np.mean([np.linalg.norm(P[i] - P[j], axis=-1).mean() for i in range(n)
                                       for j in range(i + 1, n)])),
                speed_distance=float(np.mean([np.linalg.norm(sig[i] - sig[j]) for i in range(n)
                                              for j in range(i + 1, n)])))
        return out


def per_song(rows, key):
    by = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r['song']].append(float(r[key]))
    return {s: float(np.mean(v)) for s, v in by.items()}


def summarize_run(run: Path, tag: str, decode_div: bool, panels_groups: dict, extra=(), pools=None):
    out = REPORT / tag
    out.mkdir(parents=True, exist_ok=True)
    data = load_run(run)
    for x in extra:   # merge evals from other runs (same CRN noise_base => identical Frozen reference slots)
        for k, v in load_run(x).items():
            data.setdefault(k, v)
    for name, members in (pools or {}).items():   # seed-pooled endpoint: concatenated rows -> per-song seed mean
        for (ep, p, c) in list(data):
            if ep != members[0]:
                continue
            keys = [(m, p, c) for m in members]
            if not all(k in data for k in keys):
                continue
            divs = [data[k]['div'] for k in keys]
            div = ({f'{i}|{kk}': vv for i, d in enumerate(divs) for kk, vv in d.items()}
                   if all(d is not None for d in divs) else None)
            data[(name, p, c)] = dict(rows=[r for k in keys for r in data[k]['rows']], div=div)
    endpoints = sorted({k[0] for k in data}, key=lambda e: (e != 'frozen', e))
    if decode_div:
        for k, v in data.items():
            if v['div'] is None and k[2] == 'matched':
                print('decoding diversity for', k, flush=True)
                v['div'] = decode_diversity(v['rows'])
    rows_out, paired, songs_out = [], [], []
    for gname, panels in panels_groups.items():
        for ep in endpoints:
            if not all((ep, p, 'matched') in data for p in panels):
                continue
            mrows = [r for p in panels for r in data[(ep, p, 'matched')]['rows']]
            srows = [r for p in panels if (ep, p, 'swap') in data for r in data[(ep, p, 'swap')]['rows']]
            rec = dict(group=gname, endpoint=ep, n_rollouts=len(mrows),
                       n_songs=len({r['song'] for r in mrows}))
            for m in METRICS:
                ps = per_song(mrows, m)
                if ps:
                    rec[m] = float(np.mean(list(ps.values())))
            divs = [v for p in panels for v in ((data[(ep, p, 'matched')]['div'] or {}).values())]
            if divs:
                rec['pose_l2'] = float(np.mean([d['pose_l2'] for d in divs]))
                rec['speed_distance'] = float(np.mean([d['speed_distance'] for d in divs]))
            for m in ('f1_100ms', 'accent', 'groove_plv', 'bas'):
                if srows:
                    a, b = per_song(mrows, m), per_song(srows, m)
                    common = sorted(set(a) & set(b))
                    d = [a[s] - b[s] for s in common]
                    rec[f'dmusic_{m}'] = float(np.mean(d))
                    rec[f'dmusic_{m}_p'] = signflip_p(d)
            if srows:   # does the motion follow the conditioning song? (swap rollouts scored vs cond song)
                ca = per_song(srows, 'cond_accent')
                sa = per_song(srows, 'accent')
                rec['swap_follow_accent'] = float(np.mean([ca[s] - sa[s] for s in ca]))
            rows_out.append(rec)
            for s, v in per_song(mrows, 'accent').items():
                songs_out.append(dict(group=gname, endpoint=ep, song=s, accent=v,
                                      groove_plv=per_song(mrows, 'groove_plv')[s],
                                      f1_100ms=per_song(mrows, 'f1_100ms')[s]))
        # paired vs frozen (CRN slots)
        if not all(('frozen', p, 'matched') in data for p in panels):
            continue
        fz = [r for p in panels for r in data[('frozen', p, 'matched')]['rows']]
        for ep in endpoints:
            if ep == 'frozen' or not all((ep, p, 'matched') in data for p in panels):
                continue
            er = [r for p in panels for r in data[(ep, p, 'matched')]['rows']]
            for m in ('f1_100ms', 'f1_50ms', 'bas', 'accent', 'groove_plv', 'energy_corr', 'rms_jerk',
                      'stationary_fraction', 'foot_skate', 'mean_joint_speed'):
                a, b = per_song(er, m), per_song(fz, m)
                common = sorted(set(a) & set(b))
                d = [a[s] - b[s] for s in common]
                mean, lo, hi = paired_bootstrap(d)
                paired.append(dict(group=gname, endpoint=ep, metric=m, delta=mean, ci_lo=lo, ci_hi=hi,
                                   p_signflip=signflip_p(d), n_songs=len(d), n_pos=int(np.sum(np.array(d) > 0))))
            # Delta_music difference-in-differences vs frozen
            for m in ('accent', 'f1_100ms', 'groove_plv'):
                fzs = [r for p in panels if ('frozen', p, 'swap') in data for r in data[('frozen', p, 'swap')]['rows']]
                ers = [r for p in panels if (ep, p, 'swap') in data for r in data[(ep, p, 'swap')]['rows']]
                if not fzs or not ers:
                    continue
                fa, fs, ea, es = per_song(fz, m), per_song(fzs, m), per_song(er, m), per_song(ers, m)
                common = sorted(set(fa) & set(fs) & set(ea) & set(es))
                d = [(ea[s] - es[s]) - (fa[s] - fs[s]) for s in common]
                mean, lo, hi = paired_bootstrap(d)
                paired.append(dict(group=gname, endpoint=ep, metric=f'dmusic_{m}_vs_frozen', delta=mean, ci_lo=lo,
                                   ci_hi=hi, p_signflip=signflip_p(d), n_songs=len(d),
                                   n_pos=int(np.sum(np.array(d) > 0))))
    write_csv(out / 'summary_by_endpoint.csv', rows_out)
    write_csv(out / 'paired_vs_frozen.csv', paired)
    write_csv(out / 'by_song.csv', songs_out)
    (out / 'summary.json').write_text(json.dumps(dict(run=str(run.relative_to(ROOT)), endpoints=rows_out,
                                                      paired=paired), indent=1, default=float) + '\n')
    for r in rows_out:
        print(f"{r['group']:10s} {r['endpoint']:26s} F1={r.get('f1_100ms', 0):.4f} acc={r.get('accent', 0):+.4f} "
              f"plv={r.get('groove_plv', 0):.4f} bas={r.get('bas', 0):.4f} jerk={r.get('rms_jerk', 0):.0f} "
              f"stat={r.get('stationary_fraction', 0):.4f} pose={r.get('pose_l2', float('nan')):.3f} "
              f"sd={r.get('speed_distance', float('nan')):.3f} dmus_acc={r.get('dmusic_accent', float('nan')):+.4f} "
              f"dmus_f1={r.get('dmusic_f1_100ms', float('nan')):+.4f} kl={r.get('kl_ref', 0):.3f}")
    print()
    for p in paired:
        if p['metric'] in ('f1_100ms', 'accent', 'groove_plv', 'dmusic_accent_vs_frozen', 'dmusic_f1_100ms_vs_frozen'):
            print(f"{p['group']:10s} {p['endpoint']:26s} {p['metric']:26s} {p['delta']:+.4f} "
                  f"[{p['ci_lo']:+.4f},{p['ci_hi']:+.4f}] p={p['p_signflip']:.3f} {p['n_pos']}/{p['n_songs']}")
    plot_paired(out, paired, tag)
    plot_training(run, out)
    return rows_out, paired


def plot_paired(out, paired, tag):
    plt = _plt()
    groups = list(dict.fromkeys(p['group'] for p in paired))
    metrics = [('f1_100ms', 'F1@100 ms'), ('accent', 'accent coupling'), ('groove_plv', 'groove PLV'),
               ('dmusic_accent_vs_frozen', 'Δmusic(accent) − Frozen')]
    for g in groups:
        eps = list(dict.fromkeys(p['endpoint'] for p in paired if p['group'] == g))
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 0.45 * len(eps) + 1.4), sharey=True)
        for ax, (m, lab) in zip(axes, metrics):
            for i, ep in enumerate(eps):
                q = next((p for p in paired if p['group'] == g and p['endpoint'] == ep and p['metric'] == m), None)
                if q is None:
                    continue
                c = COLOR.get(family(ep), INK2)
                pooled = ep.endswith('-pooled')
                ax.plot([q['ci_lo'], q['ci_hi']], [i, i], color=c, lw=3.5 if pooled else 1.6,
                        alpha=1.0 if pooled else 0.75, solid_capstyle='round')
                ax.scatter([q['delta']], [i], s=60 if pooled else 36, marker='D' if pooled else 'o', color=c,
                           edgecolor=SURF, lw=1.5, zorder=3)
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_title(lab, fontsize=9, loc='left')
            ax.grid(axis='y', visible=False)
        axes[0].set_yticks(range(len(eps)))
        axes[0].set_yticklabels([LABEL.get(family(e), e) + seed_tag(e) for e in eps],
                                fontsize=8)
        axes[0].invert_yaxis()
        fig.suptitle(f'{tag} · {g}: paired Δ vs Frozen (song-level 95% bootstrap CI)', fontsize=9, x=0.01, ha='left')
        fig.tight_layout()
        fig.savefig(out / f'paired_{g}.png', dpi=160)
        plt.close(fig)


def plot_training(run, out):
    plt = _plt()
    logs = {}
    for d in sorted(run.glob('train_*')):
        f = d / 'training.json'
        if f.exists():
            logs[d.name[len('train_'):]] = json.loads(f.read_text())
    if not logs:
        return
    keys = [('train_f1_100ms', 'train F1@100'), ('train_accent', 'train accent'), ('train_plv', 'train PLV'),
            ('forward_kl', 'KL(π0‖πθ) per step')]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    for name, log in logs.items():
        arm = name.rsplit('_', 1)[0]
        c = COLOR.get(arm, INK2)
        for ax, (k, lab) in zip(axes, keys):
            y = np.array([r.get(k, np.nan) for r in log], dtype=float)
            if k != 'forward_kl':
                y = np.convolve(y, np.ones(5) / 5, mode='valid')
            ax.plot(np.arange(len(y)) + 1, y, color=c, lw=2, label=LABEL.get(arm, arm) + f' ({name[-2:]})')
            ax.set_title(lab + ('' if k == 'forward_kl' else ' (5-round mean)'), fontsize=9, loc='left')
    axes[0].legend(fontsize=6.5)
    for ax in axes:
        ax.set_xlabel('round')
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['phase1', 'run'])
    ap.add_argument('run', nargs='?')
    ap.add_argument('--tag', default='screen')
    ap.add_argument('--decode-div', action='store_true')
    ap.add_argument('--groups', default='validation:validation;val_ext:val_ext;val12:validation,val_ext')
    ap.add_argument('--extra', default='', help='comma-separated extra run dirs to merge (e.g. for Frozen)')
    ap.add_argument('--pool', default='', help='name=ep1,ep2;name2=... seed-pooled endpoints')
    args = ap.parse_args()
    if args.mode == 'phase1':
        phase1()
    else:
        groups = {g.split(':')[0]: g.split(':')[1].split(',') for g in args.groups.split(';')}
        extra = [ROOT / x for x in args.extra.split(',') if x]
        pools = {q.split('=')[0]: q.split('=')[1].split(',') for q in args.pool.split(';') if q}
        summarize_run(ROOT / args.run, args.tag, args.decode_div, groups, extra, pools)


if __name__ == '__main__':
    main()
