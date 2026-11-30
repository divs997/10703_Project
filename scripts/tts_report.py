"""Build locked test-time-search report artifacts: seed-averaged tables, paired CIs, CSVs, and figures.

python -m scripts.tts_report --runs runs/test_time_search/tts_locked-frozen runs/test_time_search/tts_locked-dpo \
    runs/test_time_search/tts_locked-awr --latency runs/test_time_search/tts_smoke-20261130T083110Z \
    --output reports/test_time_search
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.tts_summarize import METRICS, load_entries

ROOT = Path(__file__).resolve().parents[1]
TRACK_B = ROOT / 'reports/track_b/summary.json'
HUMAN_F1 = 0.4480  # mean f1_100ms of 105 human AIST++ demos (reports/SYNTHESIS_AND_NEXT_STEPS.md)

# Reference categorical palette (light), fixed order; grays for references.
C = dict(bon='#2a78d6', smc='#eb6834', div='#1baf7a', causal='#eda100', ref='#8a8984', ink='#0b0b0b', ink2='#52514e')
PANELS = {'reserved_test': 'AIST++ reserved_test (8 songs)', 'finedance_test': 'FineDance-12 (zero-shot)'}
BASE_POLICY = {'frozen': 'Frozen', 'dpo_gated': 'dpo_gated', 'awr_expanded': 'awr_expanded'}


def seed_average(rows):
    """Average '<arm>-42' / '<arm>-43' rows (same panel/method/key) into one '<arm>' row; per-song too."""
    groups = {}
    for r in rows:
        pol = r['policy'].rsplit('-', 1)[0] if r['policy'][-3:] in ('-42', '-43') else r['policy']
        groups.setdefault((pol, r['panel'], r['method'], r['key']), []).append(r)
    out = []
    for (pol, panel, method, key), rs in groups.items():
        a = dict(rs[0])
        a['policy'] = pol
        a['seeds'] = len(rs)
        for k in METRICS + ('gpu_s_per_run', 'pop_f1_100ms'):
            vals = [r[k] for r in rs if r.get(k) is not None]
            a[k] = float(np.mean(vals)) if vals else None
        songs = sorted(rs[0]['per_song'])
        a['per_song'] = {s: {k: float(np.mean([r['per_song'][s][k] for r in rs if k in r['per_song'][s]]))
                             for k in rs[0]['per_song'][s] if isinstance(rs[0]['per_song'][s][k], (int, float))}
                         for s in songs}
        for k in ('ess_frac', 'resample_rate', 'final_unique_lineages'):
            vals = [r[k] for r in rs if r.get(k) is not None]
            a[k] = float(np.mean(vals)) if vals else None
        a['duplicate_pairs'] = int(sum(r['duplicate_pairs'] for r in rs))
        a['pairs'] = int(sum(r['pairs'] for r in rs))
        out.append(a)
    return out


def find(rows, policy, panel, method, key):
    for r in rows:
        if (r['policy'], r['panel'], r['method'], r['key']) == (policy, panel, method, key):
            return r
    return None


def paired(a, b, metric='f1_100ms', n_boot=10000, seed=0):
    songs = sorted(set(a['per_song']) & set(b['per_song']))
    d = np.array([a['per_song'][s][metric] - b['per_song'][s][metric] for s in songs])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                wins=int((d > 0).sum()), n=int(len(d)))


def arm_list(rows):
    """(display label, policy, method, key) in report order; only those present."""
    spec = [
        ('Frozen N=1', 'frozen', 'bon16', '1'), ('Frozen BoN-2', 'frozen', 'bon16', '2'),
        ('Frozen BoN-4', 'frozen', 'bon16', '4'), ('Frozen BoN-8', 'frozen', 'bon16', '8'),
        ('Frozen BoN-16', 'frozen', 'bon16', '16'),
        ('Frozen SMC-4', 'frozen', 'smc4', 'argmax'), ('Frozen SMC-8', 'frozen', 'smc8', 'argmax'),
        ('Frozen SMC-16', 'frozen', 'smc16', 'argmax'),
        ('Frozen SMC-8 posterior draw', 'frozen', 'smc8', 'posterior'),
        ('Frozen SMC-8 diversity-aware', 'frozen', 'smc8_div', 'argmax'),
        ('Frozen SMC-8 strict-causal (H=25)', 'frozen', 'smc8_causal_sys_H25', 'argmax'),
        ('dpo_gated N=1', 'dpo_gated', 'bon8', '1'), ('dpo_gated BoN-4', 'dpo_gated', 'bon8', '4'),
        ('dpo_gated BoN-8', 'dpo_gated', 'bon8', '8'), ('dpo_gated SMC-4', 'dpo_gated', 'smc4', 'argmax'),
        ('dpo_gated SMC-8', 'dpo_gated', 'smc8', 'argmax'),
        ('awr_expanded N=1', 'awr_expanded', 'bon4', '1'), ('awr_expanded BoN-4', 'awr_expanded', 'bon4', '4'),
        ('awr_expanded SMC-4', 'awr_expanded', 'smc4', 'argmax'),
    ]
    return [(lbl, p, m, k) for lbl, p, m, k in spec if any(
        (r['policy'], r['method'], r['key']) == (p, m, k) for r in rows)]


def table(rows, panel, refs):
    cols = [('f1_100ms', 4), ('f1_50ms', 4), ('bas', 4), ('alt_f1_100ms', 4), ('normalized_bin', 4),
            ('speed_distance', 3), ('pose_distance', 3), ('rms_jerk', 1), ('stationary_fraction', 4), ('root_travel', 3)]
    head = ['Method', 'Particles', 'GPU s/output', 'F1@100 ↑', 'F1@50* ↑', 'BAS ↑', 'Alt-F1@100* ↑', 'NormBin* ↑',
            'Speed div ↑', 'Pose div ↑', 'Jerk ↓', 'Stationary ↓', 'Root travel', 'ΔF1@100 vs Frozen N=1 [95% CI], wins']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|']
    base = find(rows, 'frozen', panel, 'bon16', '1')
    for lbl, p, m, k in arm_list(rows):
        r = find(rows, p, panel, m, k)
        if r is None:
            continue
        vals = [('—' if r.get(c) is None else f'{r[c]:.{d}f}') for c, d in cols]
        pd_ = paired(r, base) if base is not None and r is not base else None
        delta = f'{pd_["mean"]:+.4f} [{pd_["lo"]:+.4f}, {pd_["hi"]:+.4f}], {pd_["wins"]}/{pd_["n"]}' if pd_ else '—'
        bold = lbl in ('Frozen SMC-8', 'Frozen BoN-8')
        name = f'**{lbl}**' if bold else lbl
        lines.append('| ' + ' | '.join([name, str(r['budget']), f'{r["gpu_s_per_run"]:.2f}', *vals, delta]) + ' |')
    lines.append('| *Training-time references (Track B locked eval, eval seed 10703, 2 training seeds)* |' + ' |' * (len(head) - 1))
    for name, arm in [('Frozen (locked eval)', 'frozen'), ('BC only', 'bc_pilot'), ('dpo_gated', 'dpo_gated'),
                      ('awr_expanded', 'awr_expanded'), ('dpo_curated_demos', 'dpo_curated_demos')]:
        a = refs.get(panel, {}).get(arm)
        if a is None:
            continue
        vals = [('—' if a.get(c) is None else f'{a[c]:.{d}f}') for c, d in cols]
        lines.append('| ' + ' | '.join([name, '1', '—', *vals, '—']) + ' |')
    return '\n'.join(lines)


def ref_lines(ax, items, x=16.5, color=None, min_gap_frac=0.035):
    """Dashed reference lines with direct labels nudged apart so they never overlap."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    placed = []
    for y, name, col, ls in sorted(items, key=lambda t: t[0]):
        ax.axhline(y, color=col, lw=1, ls=ls, zorder=1)
        ty = max(y, placed[-1] + gap) if placed else y
        placed.append(ty)
        ax.text(x, ty, name, fontsize=7, color=C['ink2'] if col == C['ref'] else col, va='center')


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c9c8c3')
    ax.tick_params(colors=C['ink2'], labelsize=8)
    ax.grid(axis='y', color='#e6e5e0', lw=0.8)
    ax.set_axisbelow(True)


def curve(rows, policy, panel, family):
    """Budget-indexed points for one family."""
    if family == 'bon':
        pts = [(int(r['key']), r) for r in rows if r['policy'] == policy and r['panel'] == panel and r['family'] == 'bon']
    else:
        names = {'smc': ('smc4', 'smc8', 'smc16'), 'div': ('smc8_div',), 'causal': ('smc8_causal_sys_H25',)}[family]
        pts = [(r['budget'], r) for r in rows if r['policy'] == policy and r['panel'] == panel and r['method'] in names
               and r['key'] == 'argmax']
    return sorted(pts, key=lambda x: x[0])


def plot_scaling(rows, refs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for j, panel in enumerate(PANELS):
        for i, (metric, title) in enumerate([('f1_100ms', 'F1@100 ms (verifier-optimized)'),
                                             ('f1_50ms', 'F1@50 ms (held out)')]):
            ax = axes[i, j]
            style(ax)
            for fam, lbl, col, mk in [('bon', 'Best-of-N (quality-gated)', C['bon'], 'o'),
                                      ('smc', 'SMC lookahead (locked)', C['smc'], 's'),
                                      ('div', 'SMC diversity-aware', C['div'], 'D'),
                                      ('causal', 'SMC strict-causal H=25', C['causal'], '^')]:
                pts = curve(rows, 'frozen', panel, fam)
                if not pts:
                    continue
                ax.plot([p for p, _ in pts], [r[metric] for _, r in pts], color=col, lw=2, marker=mk, ms=7,
                        markeredgecolor='white', markeredgewidth=1.5, label=lbl, zorder=3)
            dp = curve(rows, 'dpo_gated', panel, 'smc')
            if dp:
                ax.plot([p for p, _ in dp], [r[metric] for _, r in dp], color=C['smc'], lw=2, ls=':', marker='s', ms=6,
                        markerfacecolor='white', label='dpo_gated + SMC (composition)', zorder=3)
            ref = refs.get(panel, {})
            items = [(ref[arm][metric], name, C['ref'], '--') for arm, name in
                     [('dpo_gated', 'dpo_gated (train-time RL)'), ('awr_expanded', 'awr_expanded (train-time RL)'),
                      ('bc_pilot', 'BC only')] if arm in ref]
            if metric == 'f1_100ms' and panel == 'reserved_test':
                items.append((HUMAN_F1, 'human demos (mean)', C['ink'], '-.'))
            ax.set_ylim(min([0.97 * y for y, *_ in items] + [ax.get_ylim()[0]]), ax.get_ylim()[1])
            ref_lines(ax, items)
            ax.set_xscale('log', base=2)
            ax.set_xticks([1, 2, 4, 8, 16])
            ax.set_xticklabels(['1', '2', '4', '8', '16'])
            ax.set_xlim(0.85, 48)
            ax.set_title(f'{PANELS[panel]} — {title}', fontsize=9, color=C['ink'], loc='left')
            if i == 1:
                ax.set_xlabel('Candidates / particles per output (= token budget ÷ 150 steps)', fontsize=8, color=C['ink2'])
    axes[0, 0].legend(fontsize=7, frameon=False, loc='upper left')
    fig.suptitle('Inference-time compute vs. beat alignment (Frozen Bailando++, zero weight updates)', fontsize=11,
                 color=C['ink'], x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_wallclock(rows, refs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, panel in zip(axes, PANELS):
        style(ax)
        for fam, lbl, col, mk in [('bon', 'Best-of-N', C['bon'], 'o'), ('smc', 'SMC lookahead (locked)', C['smc'], 's'),
                                  ('div', 'SMC diversity-aware', C['div'], 'D'), ('causal', 'SMC strict-causal', C['causal'], '^')]:
            pts = curve(rows, 'frozen', panel, fam)
            if pts:
                ax.plot([r['gpu_s_per_run'] for _, r in pts], [r['f1_100ms'] for _, r in pts], color=col, lw=2, marker=mk,
                        ms=7, markeredgecolor='white', markeredgewidth=1.5, label=lbl)
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Amortized T4 GPU-seconds per generated dance (incl. decode + scoring)', fontsize=8, color=C['ink2'])
        ax.set_title(f'{PANELS[panel]} — F1@100 ms vs wall-clock', fontsize=9, loc='left', color=C['ink'])
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_diversity(rows, refs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for j, panel in enumerate(PANELS):
        for i, (metric, title) in enumerate([('speed_distance', 'Across-run speed-signature distance'),
                                             ('pose_distance', 'Across-run pose distance (mean joint L2)')]):
            ax = axes[i, j]
            style(ax)
            for fam, lbl, col, mk in [('bon', 'Best-of-N', C['bon'], 'o'), ('smc', 'SMC lookahead (locked)', C['smc'], 's'),
                                      ('div', 'SMC diversity-aware', C['div'], 'D'),
                                      ('causal', 'SMC strict-causal', C['causal'], '^')]:
                pts = curve(rows, 'frozen', panel, fam)
                if pts:
                    ax.plot([p for p, _ in pts], [r[metric] for _, r in pts], color=col, lw=2, marker=mk, ms=7,
                            markeredgecolor='white', markeredgewidth=1.5, label=lbl)
            ref = refs.get(panel, {})
            ax.set_ylim(0, 2.7 if metric == 'speed_distance' else 0.34)
            if metric == 'speed_distance':
                ref_lines(ax, [(ref[arm][metric], name + ' (Track B eval seed)', C['ref'], '--') for arm, name in
                               [('frozen', 'Frozen'), ('dpo_gated', 'dpo_gated'), ('bc_pilot', 'BC only')] if arm in ref])
            ax.set_xscale('log', base=2)
            ax.set_xticks([1, 2, 4, 8, 16])
            ax.set_xticklabels(['1', '2', '4', '8', '16'])
            ax.set_xlim(0.85, 48)
            ax.set_title(f'{PANELS[panel]} — {title}', fontsize=9, loc='left', color=C['ink'])
            if i == 1:
                ax.set_xlabel('Candidates / particles per output', fontsize=8, color=C['ink2'])
    axes[0, 0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('Does search collapse diversity across 3 independent runs per (song, start)?', fontsize=11,
                 color=C['ink'], x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_pareto(rows, refs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, panel in zip(axes, PANELS):
        style(ax)
        ax.grid(axis='x', color='#e6e5e0', lw=0.8)
        for fam, col, mk, lbl in [('bon', C['bon'], 'o', 'Best-of-N (Frozen)'), ('smc', C['smc'], 's', 'SMC (Frozen)'),
                                  ('div', C['div'], 'D', 'SMC diversity-aware'), ('causal', C['causal'], '^', 'SMC strict-causal')]:
            pts = curve(rows, 'frozen', panel, fam)
            if pts:
                ax.plot([r['speed_distance'] for _, r in pts], [r['f1_100ms'] for _, r in pts], color=col, lw=1.2,
                        marker=mk, ms=7, markeredgecolor='white', markeredgewidth=1.5, label=lbl)
                for b, r in pts:
                    ax.annotate(str(b), (r['speed_distance'], r['f1_100ms']), fontsize=6, color=C['ink2'],
                                xytext=(4, 3), textcoords='offset points')
        ref = refs.get(panel, {})
        for arm, name in [('frozen', 'Frozen'), ('bc_pilot', 'BC only'), ('dpo_gated', 'dpo_gated'),
                          ('awr_expanded', 'awr_expanded'), ('dpo_curated_demos', 'dpo_curated')]:
            if arm in ref:
                ax.scatter(ref[arm]['speed_distance'], ref[arm]['f1_100ms'], color=C['ref'], marker='x', s=36, zorder=4)
                ax.annotate(name, (ref[arm]['speed_distance'], ref[arm]['f1_100ms']), fontsize=7, color=C['ink2'],
                            xytext=(4, -9), textcoords='offset points')
        ax.set_xlabel('Across-run diversity (speed_distance) →', fontsize=8, color=C['ink2'])
        ax.set_ylabel('F1@100 ms →', fontsize=8, color=C['ink2'])
        ax.set_title(PANELS[panel], fontsize=9, loc='left', color=C['ink'])
    axes[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('Alignment–diversity Pareto: inference-time search vs training-time RL (× = training-time arms)',
                 fontsize=10, color=C['ink'], x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_hacking(rows, out):
    """Gain on the optimized metric vs gain on held-out timing metrics (relative to Frozen N=1)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    metrics = [('f1_100ms', 'F1@100 (optimized)'), ('bas', 'BAS (optimized)'), ('f1_50ms', 'F1@50 (held out)'),
               ('alt_f1_100ms', 'Alt-detector F1@100 (held out)'), ('normalized_bin', 'Normalized bin (held out)')]
    arms = [('BoN-8', 'frozen', 'bon16', '8', C['bon']), ('SMC-8', 'frozen', 'smc8', 'argmax', C['smc']),
            ('SMC-8 div', 'frozen', 'smc8_div', 'argmax', C['div'])]
    for ax, panel in zip(axes, PANELS):
        style(ax)
        base = find(rows, 'frozen', panel, 'bon16', '1')
        x = np.arange(len(metrics))
        w = 0.26
        for i, (lbl, p, m, k, col) in enumerate(arms):
            r = find(rows, p, panel, m, k)
            if r is None or base is None:
                continue
            vals = [r[mm] - base[mm] for mm, _ in metrics]
            ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=col, label=lbl)
        ax.axhline(0, color=C['ink2'], lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in metrics], fontsize=7, rotation=12)
        ax.set_ylabel('Δ vs Frozen N=1', fontsize=8, color=C['ink2'])
        ax.set_title(PANELS[panel], fontsize=9, loc='left', color=C['ink'])
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Verifier-hacking check: do gains transfer to timing metrics the verifier never saw?', fontsize=10,
                 color=C['ink'], x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--latency', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw_rows = [r for r in load_entries(args.runs) if r['panel'] in PANELS]
    rows = seed_average(raw_rows)
    refs = json.loads(TRACK_B.read_text())['arms'] if TRACK_B.exists() else {}

    # CSVs
    cols = ['policy', 'seeds', 'panel', 'method', 'key', 'budget', 'gpu_s_per_run', *METRICS, 'pop_f1_100ms',
            'ess_frac', 'resample_rate', 'final_unique_lineages', 'duplicate_pairs', 'pairs']
    with (args.output / 'results.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['panel'], r['policy'], r['method'], r['budget'], r['key'])):
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    with (args.output / 'results_by_seed.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=[c for c in cols if c != 'seeds'], extrasaction='ignore')
        w.writeheader()
        for r in sorted(raw_rows, key=lambda r: (r['panel'], r['policy'], r['method'], r['budget'], r['key'])):
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    with (args.output / 'by_song.csv').open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['policy', 'panel', 'method', 'key', 'song', *METRICS])
        for r in rows:
            for s, m in sorted(r['per_song'].items()):
                w.writerow([r['policy'], r['panel'], r['method'], r['key'], s,
                            *[f'{m[k]:.5f}' if m.get(k) is not None else '' for k in METRICS]])

    # Paired differences (song level, bootstrap over songs)
    comps = []
    for panel in PANELS:
        fn1 = find(rows, 'frozen', panel, 'bon16', '1')
        pairs = [('Frozen SMC-8', ('frozen', 'smc8', 'argmax'), 'Frozen BoN-8', ('frozen', 'bon16', '8')),
                 ('Frozen SMC-4', ('frozen', 'smc4', 'argmax'), 'Frozen BoN-4', ('frozen', 'bon16', '4')),
                 ('Frozen SMC-16', ('frozen', 'smc16', 'argmax'), 'Frozen BoN-16', ('frozen', 'bon16', '16')),
                 ('Frozen SMC-8', ('frozen', 'smc8', 'argmax'), 'Frozen SMC-8 strict-causal', ('frozen', 'smc8_causal_sys_H25', 'argmax')),
                 ('Frozen SMC-8 diversity-aware', ('frozen', 'smc8_div', 'argmax'), 'Frozen SMC-8', ('frozen', 'smc8', 'argmax')),
                 ('dpo_gated SMC-4', ('dpo_gated', 'smc4', 'argmax'), 'Frozen SMC-4', ('frozen', 'smc4', 'argmax')),
                 ('dpo_gated SMC-8', ('dpo_gated', 'smc8', 'argmax'), 'Frozen SMC-8', ('frozen', 'smc8', 'argmax')),
                 ('dpo_gated BoN-4', ('dpo_gated', 'bon8', '4'), 'Frozen BoN-4', ('frozen', 'bon16', '4')),
                 ('dpo_gated N=1', ('dpo_gated', 'bon8', '1'), 'Frozen N=1', ('frozen', 'bon16', '1')),
                 ('awr_expanded N=1', ('awr_expanded', 'bon4', '1'), 'Frozen N=1', ('frozen', 'bon16', '1')),
                 ('awr_expanded SMC-4', ('awr_expanded', 'smc4', 'argmax'), 'Frozen SMC-4', ('frozen', 'smc4', 'argmax'))]
        for la, ka, lb, kb in pairs:
            a, b = find(rows, ka[0], panel, *ka[1:]), find(rows, kb[0], panel, *kb[1:])
            if a is None or b is None:
                continue
            for metric in ('f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'speed_distance', 'pose_distance', 'rms_jerk'):
                if metric not in next(iter(a['per_song'].values())):
                    continue
                comps.append(dict(panel=panel, a=la, b=lb, metric=metric, **paired(a, b, metric)))
        if fn1:
            for lbl, p, m, k in arm_list(rows):
                r = find(rows, p, panel, m, k)
                if r is not None and r is not fn1:
                    for metric in ('f1_100ms', 'f1_50ms', 'alt_f1_100ms', 'speed_distance'):
                        comps.append(dict(panel=panel, a=lbl, b='Frozen N=1', metric=metric, **paired(r, fn1, metric)))
    with (args.output / 'paired_differences.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['panel', 'a', 'b', 'metric', 'mean', 'lo', 'hi', 'wins', 'n'])
        w.writeheader()
        for c in comps:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in c.items()})

    plot_scaling(rows, refs, args.output / 'scaling_compute_vs_f1.png')
    plot_wallclock(rows, refs, args.output / 'scaling_wallclock_vs_f1.png')
    plot_diversity(rows, refs, args.output / 'diversity_vs_compute.png')
    plot_pareto(rows, refs, args.output / 'pareto_alignment_diversity.png')
    plot_hacking(rows, args.output / 'verifier_hacking_check.png')

    md = []
    for panel in PANELS:
        md.append(f'### {PANELS[panel]}\n\n' + table(rows, panel, refs) + '\n')
    (args.output / 'tables.md').write_text('\n'.join(md))
    latency = None
    if args.latency:
        s = json.loads((args.latency / 'latency/frozen/summary.json').read_text())
        latency = {m: v['latency_total_s'] for m, v in s['panels']['validation'].items()}
    smc_diag = [dict(policy=r['policy'], panel=r['panel'], method=r['method'], ess_frac=r['ess_frac'],
                     resample_rate=r['resample_rate'], final_unique_lineages=r['final_unique_lineages'],
                     population_f1_100ms=r['pop_f1_100ms'])
                for r in rows if r['key'] == 'argmax']
    pop = [dict(policy=r['policy'], panel=r['panel'], method=r['method'], population_f1_100ms=r['pop_f1_100ms'])
           for r in rows if r['family'] == 'bon' and r['key'] == '1']
    (args.output / 'summary.json').write_text(json.dumps(dict(
        latency_single_run_s=latency, smc_diagnostics=smc_diag, prior_population=pop,
        comparisons=comps, rows=[{k: v for k, v in r.items() if k != 'per_song'} for r in rows]),
        indent=1, default=float) + '\n')
    print('\n'.join(md))
    for c in comps:
        if c['metric'] == 'f1_100ms' and c['b'] != 'Frozen N=1':
            print(f'{c["panel"]:15s} {c["a"]:30s} - {c["b"]:28s} {c["mean"]:+.4f} [{c["lo"]:+.4f},{c["hi"]:+.4f}] wins {c["wins"]}/{c["n"]}')


if __name__ == '__main__':
    main()
