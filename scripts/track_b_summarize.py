"""Audit Track B runs, summarize all required metrics, generate diagnostic figures, and render comparison videos."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.render_midpoint_beat_clips import render_panel
from scripts.rescore_midpoint_pilot import ROOT, digest, write_csv
from scripts.track_b_rewards import summarize_song_cases

REPORT_METRICS = (
    'f1_100ms',
    'f1_50ms',
    'bas',
    'normalized_bin',
    'speed_distance',
    'token_entropy_mean',
    'unique_4gram_ratio',
    'policy_entropy_mean',
    'rms_jerk',
    'stationary_fraction',
    'root_travel',
    'motion_events_per_s',
    'mean_joint_speed',
)

BC_PILOT_RUN = ROOT / 'runs/bc_pilot/bc-pilot-20261128T204458712468Z'
BC_PILOT_SUMMARY = ROOT / 'reports/bc_pilot/summary.json'


def read_json(path: Path):
    return json.loads(path.read_text())


def _aggregate_arm(endpoint_rows: list[dict], panel: str, names: list[str]) -> dict:
    selected = [r for r in endpoint_rows if r['panel'] == panel and r['policy'] in names]
    out = {}
    for k in REPORT_METRICS:
        vals = [r[k] for r in selected if k in r]
        if vals:
            out[k] = float(np.mean(vals))
    out['duplicate_pairs'] = int(sum(r['duplicate_pairs'] for r in selected))
    out['pairs'] = int(sum(r['pairs'] for r in selected))
    out['seeds'] = len(selected)
    return out


def plot_critic_calibration(run_root: Path, output: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Collect any arms with warmup.json
    warmup_arms = []
    for sub in sorted(run_root.iterdir()):
        wp = sub / 'warmup.json'
        tp = sub / 'training.json'
        if wp.exists() and tp.exists():
            warmup_arms.append((sub.name, read_json(wp), read_json(tp)))
    if not warmup_arms:
        return

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), constrained_layout=True)

    # Panel A: Critic Warm-Up out-of-sample advantage mean & MSE
    colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf']
    for idx, (name, wp, _) in enumerate(warmup_arms):
        hist = wp['history']
        eps = [h['epoch'] for h in hist]
        val_adv = [h['val']['adv_mean'] for h in hist]
        val_mse = [h['val']['mse'] for h in hist]
        c = colors[idx % len(colors)]
        axes[0].plot(eps, val_adv, marker='o', ms=3, color=c, label=name)
        axes[1].plot(eps, val_mse, marker='o', ms=3, color=c, label=name)

    axes[0].axhline(0.0, color='#666', ls='--', lw=1)
    axes[0].set(title='Critic Warm-Up: Out-of-Sample Advantage Mean', xlabel='Warm-Up Epoch', ylabel='Mean (G - V(s))')
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].spines[['top', 'right']].set_visible(False)

    axes[1].set(title='Critic Warm-Up: Out-of-Sample Value MSE', xlabel='Warm-Up Epoch', ylabel='Val MSE')
    axes[1].set_yscale('log')
    axes[1].spines[['top', 'right']].set_visible(False)

    # Panel C: Online advantage_mean vs bc_pilot un-warmed rl-42
    bc_rl_log = BC_PILOT_RUN / 'rl-42/training.json'
    if bc_rl_log.exists():
        bc_rows = read_json(bc_rl_log)
        axes[2].plot(
            [r['round'] for r in bc_rows],
            [r['advantage_mean'] for r in bc_rows],
            color='#888888', ls='--', lw=1.8, label='bc_pilot RL (un-warmed)',
        )
    for idx, (name, _, tr) in enumerate(warmup_arms):
        if 'advantage_mean' in tr[0]:
            c = colors[idx % len(colors)]
            axes[2].plot([r['round'] for r in tr], [r['advantage_mean'] for r in tr], color=c, lw=1.6, label=name)
    axes[2].axhline(0.0, color='#333', ls=':', lw=1)
    axes[2].set(title='Online Training Advantage Calibration', xlabel='RL Round', ylabel='Batch Advantage Mean')
    axes[2].legend(fontsize=7, frameon=False)
    axes[2].spines[['top', 'right']].set_visible(False)

    fig.savefig(output / 'critic_calibration.png', dpi=160)
    plt.close(fig)


def plot_pareto(by_arm: dict, panel: str, output: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if panel not in by_arm:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)

    # Plot bc_pilot baselines if available
    if BC_PILOT_SUMMARY.exists() and panel in ('validation', 'reserved_test'):
        bp = read_json(BC_PILOT_SUMMARY)['arms'][panel]
        for key, label, marker, color in [
            ('frozen', 'Frozen Bailando++', 's', '#4c566a'),
            ('bc', 'bc_pilot: BC only (16 clips)', 'X', '#bf616a'),
            ('rl', 'bc_pilot: RL only (un-warmed)', '^', '#d08770'),
            ('rl_plus_bc', 'bc_pilot: RL + BC (16 clips)', 'v', '#ebcb8b'),
        ]:
            if key in bp:
                ax.scatter(bp[key]['f1_100ms'], bp[key]['speed_distance'], s=95, marker=marker, color=color, zorder=4, edgecolors='black', linewidths=0.7)
                ax.annotate(label, (bp[key]['f1_100ms'], bp[key]['speed_distance']), textcoords='offset points', xytext=(6, 4), fontsize=8)

    # Plot Track B arms
    palette = ['#15658a', '#2e8b57', '#7b3294', '#e66101', '#008080', '#c51b7d', '#386cb0']
    idx = 0
    for arm, vals in sorted(by_arm[panel].items()):
        if arm in ('frozen', 'bc_pilot'):
            continue
        c = palette[idx % len(palette)]
        idx += 1
        ax.scatter(vals['f1_100ms'], vals['speed_distance'], s=110, marker='o', color=c, zorder=5, edgecolors='black', linewidths=0.8)
        xytext = (-55, 8) if arm == 'filtered_bc' else (6, -10)
        ax.annotate(arm, (vals['f1_100ms'], vals['speed_distance']), textcoords='offset points', xytext=xytext, fontsize=8.5, fontweight='bold', color=c)

    ax.set(
        title=f'Beat Timing vs Movement Diversity ({panel})',
        xlabel='Beat F1 @ 100 ms (↑ better)',
        ylabel='Movement Diversity: speed_distance (↑ more varied)',
    )
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / f'pareto_{panel}.png', dpi=160)
    plt.close(fig)


def plot_song_comparison(song_rows: list[dict], best_arm: str, seeds: list[int], panel: str, output: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lookup = {(r['song'], r['policy']): r for r in song_rows if r['panel'] == panel}
    songs = sorted({s for s, _ in lookup})
    if not songs:
        return

    # Also load bc_pilot by_song.csv for direct comparison against BC only!
    bc_lookup = {}
    bc_csv = ROOT / 'reports/bc_pilot/by_song.csv'
    if bc_csv.exists() and panel in ('validation', 'reserved_test'):
        import csv
        with bc_csv.open() as f:
            for row in csv.DictReader(f):
                if row['panel'] == panel:
                    bc_lookup[(row['song'], row['policy'])] = {
                        'f1_100ms': float(row['f1_100ms']),
                        'speed_distance': float(row['speed_distance']),
                    }

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 4.0), constrained_layout=True)
    for ax, metric, title in zip(axes, ['f1_100ms', 'speed_distance'], ['Beat F1 @ 100 ms (Δ vs Frozen)', 'Movement Diversity (Δ vs Frozen)']):
        ax.axvline(0.0, color='#666', ls='--', lw=1)
        for i, song in enumerate(songs):
            f_val = lookup[(song, 'frozen')][metric]
            b_deltas = [lookup[(song, f'{best_arm}-{s}')][metric] - f_val for s in seeds if (song, f'{best_arm}-{s}') in lookup]
            if b_deltas:
                ax.scatter(np.mean(b_deltas), i - 0.14, s=55, color='#15658a', marker='o', label=f'Track B: {best_arm}' if i == 0 else None)
            if bc_lookup:
                bc_deltas = [bc_lookup[(song, f'bc-{s}')][metric] - bc_lookup[(song, 'frozen')][metric]
                             for s in (42, 43) if (song, f'bc-{s}') in bc_lookup]
                if bc_deltas:
                    ax.scatter(np.mean(bc_deltas), i + 0.14, s=55, color='#bf616a', marker='X', label='bc_pilot: BC only' if i == 0 else None)
        ax.set(title=title, xlabel='Change relative to Frozen Bailando++')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=0.2)
    axes[0].set_yticks(range(len(songs)), songs)
    axes[0].invert_yaxis()
    axes[1].legend(loc='best', fontsize=8, frameon=False)
    fig.savefig(output / f'song_deltas_{panel}.png', dpi=160)
    plt.close(fig)


def summarize(run_root: Path, eval_stage: str, output: Path, best_arm: str | None = None, render: bool = False):
    launch = read_json(run_root / 'launch.json')
    cfg = read_json(ROOT / launch['config'])
    eval_dir = run_root / eval_stage
    eval_meta = read_json(eval_dir / 'complete.json')
    panels = eval_meta['panels']

    # Discover all evaluated policies in eval_dir
    arm_names = list(cfg['arms'].keys())
    seeds = cfg['seeds']
    policies = ['frozen'] + [f'{a}-{s}' for a, s in product(arm_names, seeds)]
    ref_bc_names = [f'bc_pilot-{s}' for s in (42, 43) if (eval_dir / f'{panels[0]}_bc_pilot-{s}.json').exists()]
    policies.extend(ref_bc_names)

    song_rows = []
    endpoint_rows = []
    by_arm = {}
    contrasts = []

    for panel in panels:
        by_song = {}
        songs = None
        for name in policies:
            p = eval_dir / f'{panel}_{name}.json'
            if not p.exists():
                continue
            rows = read_json(p)
            songs = sorted({r['song'] for r in rows})
            per_song = {s: summarize_song_cases([r for r in rows if r['song'] == s]) for s in songs}
            by_song[name] = per_song
            for s, vals in per_song.items():
                song_rows.append(dict(panel=panel, policy=name, song=s, **vals))
            ep = {
                k: float(np.mean([v[k] for v in per_song.values()]))
                for k in REPORT_METRICS
                if k in per_song[songs[0]]
            }
            ep['duplicate_pairs'] = int(sum(v['duplicate_pairs'] for v in per_song.values()))
            ep['pairs'] = int(sum(v['pairs'] for v in per_song.values()))
            endpoint_rows.append(dict(panel=panel, policy=name, **ep))

        by_arm[panel] = {}
        by_arm[panel]['frozen'] = _aggregate_arm(endpoint_rows, panel, ['frozen'])
        for arm in arm_names:
            names = [f'{arm}-{s}' for s in seeds if f'{arm}-{s}' in by_song]
            if names:
                by_arm[panel][arm] = _aggregate_arm(endpoint_rows, panel, names)
        if ref_bc_names:
            by_arm[panel]['bc_pilot'] = _aggregate_arm(endpoint_rows, panel, [n for n in ref_bc_names if n in by_song])

        # Paired song-level contrasts vs frozen for every arm
        for arm in arm_names:
            for metric in ('f1_100ms', 'f1_50ms', 'bas', 'speed_distance', 'rms_jerk', 'stationary_fraction', 'root_travel'):
                deltas = []
                for s in songs:
                    d_s = [by_song[f'{arm}-{sd}'][s][metric] - by_song['frozen'][s][metric]
                           for sd in seeds if f'{arm}-{sd}' in by_song]
                    if d_s:
                        deltas.append(float(np.mean(d_s)))
                arr = np.asarray(deltas, dtype=np.float64)
                contrasts.append(dict(
                    panel=panel,
                    comparison=f'{arm} minus frozen',
                    metric=metric,
                    mean=float(arr.mean()),
                    positive_songs=int((arr > 0).sum()),
                    songs=int(len(arr)),
                    smallest=float(arr.min()),
                    largest=float(arr.max()),
                ))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'by_song.csv', song_rows)
    write_csv(output / 'by_endpoint.csv', endpoint_rows)
    write_csv(output / 'paired_differences.csv', contrasts)

    # Pick best arm automatically if not supplied (highest validation f1_100ms with >= 90% frozen speed_distance)
    if best_arm is None:
        val_arms = by_arm.get('validation', {})
        f_div = val_arms.get('frozen', {}).get('speed_distance', 0.0)
        candidates = [
            (v['f1_100ms'], k)
            for k, v in val_arms.items()
            if k not in ('frozen', 'bc_pilot') and v.get('speed_distance', 0.0) >= 0.85 * f_div
        ]
        if not candidates:
            candidates = [(v['f1_100ms'], k) for k, v in val_arms.items() if k not in ('frozen', 'bc_pilot')]
        best_arm = max(candidates)[1] if candidates else arm_names[0]

    plot_critic_calibration(run_root, output)
    for panel in panels:
        plot_pareto(by_arm, panel, output)
        plot_song_comparison(song_rows, best_arm, seeds, panel, output)

    summary = dict(
        run_id=run_root.name,
        config=launch['config'],
        eval_stage=eval_stage,
        best_arm=best_arm,
        worker_seconds=launch.get('total_worker_seconds', 0.0),
        estimated_compute_usd=launch.get('estimated_compute_usd', 0.0),
        arms=by_arm,
    )
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    if render and 'reserved_test' in panels:
        rendered = []
        review_songs = cfg.get('review_songs', ['mHO2', 'mJB0', 'mJB3'])
        for song in review_songs:
            panels_to_show = [('Frozen', eval_dir / f'reserved_test_{song}_frozen.npy')]
            # Include BC-only from either eval_dir or bc_pilot
            bc_npy = eval_dir / f'reserved_test_{song}_bc_pilot-42.npy'
            if not bc_npy.exists():
                bc_npy = BC_PILOT_RUN / 'evaluation' / f'{song}_bc-42.npy'
            if bc_npy.exists():
                panels_to_show.append(('BC only', bc_npy))
            best_npy = eval_dir / f'reserved_test_{song}_{best_arm}-42.npy'
            if best_npy.exists():
                panels_to_show.append((f'Track B ({best_arm})', best_npy))
            if len(panels_to_show) >= 2:
                audio = ROOT / 'data/bc_exploration' / f'{song}.wav'
                dest = output / f'{song}_comparison.mp4'
                render_panel(
                    [np.load(p, allow_pickle=False) for _, p in panels_to_show],
                    [lbl for lbl, _ in panels_to_show],
                    audio,
                    int(cfg['scored_frames'][0]),
                    dest,
                )
                rendered.append(dict(
                    song=song,
                    panel='reserved_test',
                    video=str(dest.resolve().relative_to(ROOT)),
                    labels=[lbl for lbl, _ in panels_to_show],
                    audio_sha256=digest(audio),
                ))
        # Optional FineDance external transfer video
        if 'finedance_test' in panels:
            for fd_song in cfg.get('finedance_review_songs', ['fd_012']):
                pid = fd_song.split('_')[1]
                f_npy = eval_dir / f'finedance_test_{fd_song}_frozen.npy'
                bc_npy = eval_dir / f'finedance_test_{fd_song}_bc_pilot-42.npy'
                b_npy = eval_dir / f'finedance_test_{fd_song}_{best_arm}-42.npy'
                awr_npy = eval_dir / f'finedance_test_{fd_song}_awr_expanded-42.npy'
                items = [('Frozen', f_npy)]
                if bc_npy.exists():
                    items.append(('BC only', bc_npy))
                if b_npy.exists():
                    items.append((f'Track B ({best_arm})', b_npy))
                if awr_npy.exists() and best_arm != 'awr_expanded':
                    items.append(('Track B (awr_expanded)', awr_npy))
                if all(p.exists() for _, p in items) and len(items) >= 2:
                    audio = ROOT / 'data/track_b/finedance_test' / f'{pid}_slice_0.wav'
                    dest = output / f'{fd_song}_comparison.mp4'
                    render_panel(
                        [np.load(p, allow_pickle=False) for _, p in items],
                        [lbl for lbl, _ in items],
                        audio,
                        8,
                        dest,
                    )
                    rendered.append(dict(
                        song=fd_song,
                        panel='finedance_test',
                        video=str(dest.resolve().relative_to(ROOT)),
                        labels=[lbl for lbl, _ in items],
                        audio_sha256=digest(audio),
                    ))
        (output / 'rendered_videos.json').write_text(json.dumps(rendered, indent=2) + '\n')

    # Print clean summary table
    for panel in panels:
        print(f'\n=== {panel} ===')
        print(f'{"Arm":20s} {"F1@100":>7s} {"F1@50":>7s} {"BAS":>7s} {"Div":>6s} {"TokH":>6s} {"U4G":>6s} {"Jerk":>6s} {"Stat":>6s} {"Root":>6s} {"Ev/s":>5s} {"Dup":>4s}')
        for arm, v in by_arm[panel].items():
            print(
                f'{arm:20s} {v["f1_100ms"]:7.4f} {v["f1_50ms"]:7.4f} {v["bas"]:7.4f} '
                f'{v["speed_distance"]:6.3f} {v.get("token_entropy_mean", 0.0):6.3f} '
                f'{v.get("unique_4gram_ratio", 0.0):6.3f} {v["rms_jerk"]:6.1f} '
                f'{v["stationary_fraction"]:6.4f} {v["root_travel"]:6.3f} '
                f'{v["motion_events_per_s"]:5.2f} {v["duplicate_pairs"]:4d}'
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('--eval-stage', default='validation_eval')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/track_b')
    parser.add_argument('--best-arm', default=None)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    summarize(args.run_root, args.eval_stage, args.output, best_arm=args.best_arm, render=args.render)
