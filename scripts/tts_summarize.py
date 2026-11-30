"""Summarize test-time search runs: tables, CSVs, paired song-level statistics, scaling and diversity plots.

python -m scripts.tts_summarize --runs runs/test_time_search/<run_id> [...] --output reports/test_time_search/<name>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACK_B = ROOT / 'reports/track_b/summary.json'
METRICS = ('f1_100ms', 'f1_50ms', 'f1_150ms', 'bas', 'normalized_bin', 'alt_f1_100ms', 'alt_bas', 'speed_distance',
           'pose_distance', 'rms_jerk', 'stationary_fraction', 'root_travel', 'motion_events_per_s', 'causal_total')


def load_entries(run_dirs):
    """Flatten every (stage, policy, panel, method, key) aggregate into one row."""
    rows = []
    for run in run_dirs:
        for summ in sorted(Path(run).glob('*/*/summary.json')):
            s = json.loads(summ.read_text())
            stage, policy = summ.parent.parent.name, summ.parent.name
            for panel, methods in s['panels'].items():
                for mname, m in methods.items():
                    if 'keys' not in m:
                        continue
                    spec = m['spec']
                    t = m['timing']
                    per_run_gpu = t['total_s'] / max(1, t['runs'])
                    for key, agg in m['keys'].items():
                        if spec['kind'] == 'bon':
                            budget = int(key)
                            label = f'BoN-{budget}' if budget > 1 else 'N=1 (plain sampling)'
                            cost = per_run_gpu * budget / spec['K']
                            family = 'bon'
                        else:
                            budget = int(spec['K'])
                            label = f'{mname} [{key}]'
                            cost = per_run_gpu
                            family = 'smc_' + key
                        row = dict(run=Path(run).name, stage=stage, policy=policy, panel=panel, method=mname, key=key,
                                   family=family, label=label, budget=budget, gpu_s_per_run=cost,
                                   ess_frac=(m.get('diag') or {}).get('mean_ess_fraction'),
                                   resample_rate=(m.get('diag') or {}).get('resample_rate'),
                                   final_unique_lineages=(m.get('diag') or {}).get('final_unique_lineages'),
                                   pop_f1_100ms=m['population']['f1_100ms'],
                                   duplicate_pairs=agg['duplicate_pairs'], pairs=agg['pairs'])
                        row.update({k: agg.get(k) for k in METRICS})
                        row['per_song'] = m['per_song'][key]
                        rows.append(row)
    return rows


def paired(rows, a, b, metric='f1_100ms', n_boot=10000, seed=0):
    """Song-level paired difference a - b with bootstrap 95% CI over songs."""
    sa, sb = a['per_song'], b['per_song']
    songs = sorted(set(sa) & set(sb))
    d = np.array([sa[s][metric] - sb[s][metric] for s in songs])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                wins=int((d > 0).sum()), n=len(d))


def write_csv(rows, path):
    cols = ['run', 'stage', 'policy', 'panel', 'method', 'key', 'label', 'family', 'budget', 'gpu_s_per_run',
            *METRICS, 'pop_f1_100ms', 'ess_frac', 'resample_rate', 'final_unique_lineages', 'duplicate_pairs', 'pairs']
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items() if k in cols})


def write_song_csv(rows, path):
    with path.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['policy', 'panel', 'method', 'key', 'song', *METRICS])
        for r in rows:
            for song, m in sorted(r['per_song'].items()):
                w.writerow([r['policy'], r['panel'], r['method'], r['key'], song,
                            *[f'{m[k]:.5f}' if m.get(k) is not None else '' for k in METRICS]])


def track_b_refs():
    if not TRACK_B.exists():
        return {}
    return json.loads(TRACK_B.read_text())['arms']


def fmt_row(r, cols=('f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'normalized_bin', 'speed_distance', 'pose_distance',
                     'rms_jerk', 'stationary_fraction', 'root_travel')):
    out = []
    for c in cols:
        v = r.get(c)
        if v is None:
            out.append('—')
        elif c in ('rms_jerk',):
            out.append(f'{v:.1f}')
        elif c in ('speed_distance', 'pose_distance', 'root_travel'):
            out.append(f'{v:.3f}')
        else:
            out.append(f'{v:.4f}')
    return out


def markdown_table(rows, title_col='label'):
    head = ['Method', 'Budget', 'GPU s/run', 'F1@100', 'F1@50*', 'BAS', 'Alt-F1@100*', 'NormBin*', 'SpeedDiv',
            'PoseDiv', 'Jerk', 'Stat', 'Root']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        lines.append('| ' + ' | '.join([str(r[title_col]), str(r['budget']), f'{r["gpu_s_per_run"]:.2f}', *fmt_row(r)]) + ' |')
    return '\n'.join(lines)


def plot_scaling(rows, panel, policy, path, x='budget'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sel = [r for r in rows if r['panel'] == panel and r['policy'] == policy]
    if not sel:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fams = {}
    for r in sel:
        fam = 'Best-of-N' if r['family'] == 'bon' else r['method'].split('_K')[0] + (' (posterior)' if r['key'] == 'posterior' else '')
        if r['family'] != 'bon' and r['key'] == 'posterior':
            continue
        fams.setdefault(fam, []).append(r)
    for fam, rs in sorted(fams.items()):
        rs = sorted(rs, key=lambda r: r[x])
        for ax, metric in zip(axes, ('f1_100ms', 'f1_50ms', 'speed_distance')):
            ax.plot([r[x] for r in rs], [r[metric] for r in rs], marker='o', label=fam)
    for ax, metric in zip(axes, ('F1@100 ms (verifier-optimized)', 'F1@50 ms (held out)', 'Across-run speed diversity')):
        ax.set_xscale('log', base=2)
        ax.set_xlabel('particles / candidates per output (token budget ×150 steps)' if x == 'budget' else 'GPU s per output')
        ax.set_title(metric)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(f'{panel} — {policy}: compute vs. alignment / diversity')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_entries(args.runs)
    write_csv(rows, args.output / 'results.csv')
    write_song_csv(rows, args.output / 'by_song.csv')
    for panel in sorted({r['panel'] for r in rows}):
        for policy in sorted({r['policy'] for r in rows if r['panel'] == panel}):
            plot_scaling(rows, panel, policy, args.output / f'scaling_{panel}_{policy}.png')
    # Console digest
    for panel in sorted({r['panel'] for r in rows}):
        for policy in sorted({r['policy'] for r in rows if r['panel'] == panel}):
            sel = [r for r in rows if r['panel'] == panel and r['policy'] == policy]
            base = next((r for r in sel if r['family'] == 'bon' and r['budget'] == 1), None)
            print(f'\n## {panel} / {policy}')
            print(markdown_table(sorted(sel, key=lambda r: (r['family'] != 'bon', r['method'], r['budget'], r['key']))))
            if base:
                for r in sel:
                    if r is base:
                        continue
                    p = paired(rows, r, base)
                    print(f'  Δf1 vs N=1  {r["label"]:40s} {p["mean"]:+.4f} [{p["lo"]:+.4f}, {p["hi"]:+.4f}] wins {p["wins"]}/{p["n"]}')
    (args.output / 'entries.json').write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
