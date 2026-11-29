"""Audit fixed BC pilot endpoints, calculate matched song-level contrasts, and render review clips."""
import argparse
from collections import Counter
from decimal import Decimal
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from scripts.beat_metrics import score_events
from scripts.render_midpoint_beat_clips import render_panel
from scripts.rescore_midpoint_pilot import ROOT, digest, write_csv

METRICS = ('f1_100ms', 'bas', 'normalized_bin', 'speed_distance', 'root_travel', 'mean_joint_speed')
SCALARS = tuple(k for k in METRICS if k != 'speed_distance')


def read(path):
    return json.loads(path.read_text())


def audit_training(root, cfg):
    inventory = read(ROOT / 'reports/bc_exploration/adaptation_tokens.json')['records']
    targets = {r['record']: r['targets'] for r in inventory}
    songs = {r['song'] for r in inventory}
    endpoints = []
    counts = Counter()
    grad_ratios = {}
    for seed in cfg['seeds']:
        logs = {}
        for arm in cfg['arms']:
            where = root / f'{arm}-{seed}'
            meta = read(where / 'complete.json')
            assert meta['sha256'] == digest(where / 'actor.pt')
            assert meta['protocol_sha256'] == digest(ROOT / 'configs/bc_pilot.json')
            assert (meta['arm'], meta['seed'], meta['rounds']) == (arm, seed, cfg['rounds'])
            endpoints.append(meta)
            rows = read(where / 'training.json')
            assert [r['round'] for r in rows] == list(range(1, cfg['rounds']+1))
            logs[arm] = rows
            counts['actor_updates'] += len(rows)
            for row in rows:
                if arm != 'rl':
                    pairs = row['targets']
                    assert all(1 <= i <= targets[name] for name, ids in pairs.items() for i in ids)
                    assert all(len(set(ids)) == len(ids) for ids in pairs.values())
                    assert sum(map(len, pairs.values())) == row['bc_target_pairs'] == cfg['demo_pairs']
                    counts['demo_pairs'] += row['bc_target_pairs']
                if arm != 'bc':
                    cases = row['cases']
                    assert {(r['song'], r['start']) for r in cases} == set(product(songs, range(2)))
                    assert all(r['generated_actions'] == 150 for r in cases)
                    counts['train_rollouts'] += len(cases)
                    counts['critic_updates'] += 1
        ratios = []
        for bc, rl, joint in zip(logs['bc'], logs['rl'], logs['rl_plus_bc']):
            assert bc['targets'] == joint['targets']
            assert bc['sampling_seed'] == rl['sampling_seed'] == joint['sampling_seed']
            assert [(r['song'], r['start'], r['draw']) for r in rl['cases']] == [
                (r['song'], r['start'], r['draw']) for r in joint['cases']]
            ratios.append(joint['bc_weight'] * joint['bc_grad_norm'] / joint['rl_grad_norm'])
        assert [r['code_sha256'] for r in logs['rl'][0]['cases']] == [
            r['code_sha256'] for r in logs['rl_plus_bc'][0]['cases']]
        grad_ratios[str(seed)] = dict(mean=float(np.mean(ratios)), min=min(ratios), max=max(ratios))
    assert len({e['actor'] for e in endpoints}) == len(endpoints)
    assert len({e['initial_actor'] for e in endpoints}) == len({e['initial_critic'] for e in endpoints}) == 1
    return dict(counts=dict(counts), weighted_bc_to_rl_gradient_ratio=grad_ratios)


def song_metrics(rows):
    groups = {}
    pairs = duplicates = 0
    distances = []
    for start in sorted({r['start'] for r in rows}):
        within = [r for r in rows if r['start'] == start]
        for a, b in combinations(within, 2):
            distances.append(np.linalg.norm(np.asarray(a['speed_signature']) - b['speed_signature']))
            pairs += 1
            duplicates += a['code_sha256'] == b['code_sha256']
    for key in SCALARS:
        groups[key] = float(np.mean([r[key] for r in rows]))
    return dict(**groups, speed_distance=float(np.mean(distances)), duplicate_pairs=duplicates, pairs=pairs)


def mean_metrics(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}


def plot_song_effects(rows, seeds, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    test = {(r['song'], r['policy']): r for r in rows if r['panel'] == 'reserved_test'}
    songs = sorted({song for song, _ in test})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 3.8), constrained_layout=True)
    for ax, metric, title in zip(axes, ['f1_100ms', 'speed_distance'],
                                 ['Beat F1 at 100 ms', 'Movement diversity']):
        ax.axvline(0, color='#74808c', ls='--', lw=1)
        for i, song in enumerate(songs):
            deltas = [test[song, f'rl_plus_bc-{seed}'][metric] - test[song, f'rl-{seed}'][metric]
                      for seed in seeds]
            ax.plot(deltas, [i, i], color='#a7b0b9', lw=1.2, zorder=1)
            for d, seed, color, marker in zip(deltas, seeds, ['#15658a', '#a14920'], ['o', '^']):
                ax.scatter(d, i, s=35, color=color, marker=marker, label=f'Seed {seed}' if i == 0 else None)
        ax.set(title=title, xlabel='RL + BC minus RL')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(range(len(songs)), songs)
    axes[0].invert_yaxis()
    axes[1].legend(loc='best', fontsize=8)
    fig.savefig(output / 'paired_song_effects.png', dpi=160)
    plt.close(fig)


def summarize(root, output, render):
    cfg = read(ROOT / 'configs/bc_pilot.json')
    split = read(ROOT / 'configs/bc_exploration_split.json')['records_by_song']
    audit = audit_training(root, cfg)
    policies = ['frozen'] + [f'{arm}-{seed}' for arm, seed in product(cfg['arms'], cfg['seeds'])]
    assert (root / 'evaluation/complete.json').exists()
    song_rows, endpoint_rows, contrasts = [], [], []
    by_arm, shared_paths = {}, {}
    for panel in ['validation', 'reserved_test']:
        songs = sorted(split[panel])
        by_song, sequences = {}, {}
        for name in policies:
            rows = read(root / 'evaluation' / f'{panel}_{name}.json')
            expected = list(product(songs, range(len(cfg['starts'])), range(cfg['draws'])))
            assert [(r['song'], r['start'], r['draw']) for r in rows] == expected
            sequences[name] = [r['code_sha256'] for r in rows]
            for r in rows:
                rescored = score_events(r['music_events'], r['motion_events'], *cfg['scored_frames'])
                for key in ('f1_100ms', 'normalized_bin', 'bas'):
                    assert np.isclose(rescored[key], r[key])
            result = {song:song_metrics([r for r in rows if r['song'] == song]) for song in songs}
            by_song[name] = result
            song_rows.extend(dict(panel=panel, policy=name, song=k, **v) for k,v in result.items())
            endpoint_rows.append(dict(panel=panel, policy=name, **mean_metrics(result.values()),
                     duplicate_pairs=sum(r['duplicate_pairs'] for r in result.values()),
                     pairs=sum(r['pairs'] for r in result.values())))
        shared_paths[panel] = {}
        for seed in cfg['seeds']:
            left, right = sequences[f'rl-{seed}'], sequences[f'rl_plus_bc-{seed}']
            shared_paths[panel][str(seed)] = dict(identical=sum(a == b for a, b in zip(left, right)), draws=len(left))
        by_arm[panel] = {}
        for arm in ['frozen'] + cfg['arms']:
            names = [arm] if arm == 'frozen' else [f'{arm}-{s}' for s in cfg['seeds']]
            selected = [r for r in endpoint_rows if r['panel'] == panel and r['policy'] in names]
            by_arm[panel][arm] = dict(**mean_metrics(selected), duplicate_pairs=sum(r['duplicate_pairs'] for r in selected),
                                      pairs=sum(r['pairs'] for r in selected))
        for left, right in [('rl_plus_bc', 'rl'), ('bc', 'frozen'), ('rl', 'frozen'), ('rl_plus_bc', 'frozen')]:
            for metric in METRICS:
                effects = {}
                for song in songs:
                    paired = [by_song[f'{left}-{s}'][song][metric] -
                              by_song['frozen' if right == 'frozen' else f'{right}-{s}'][song][metric]
                              for s in cfg['seeds']]
                    effects[song] = float(np.mean(paired))
                deltas = np.array(list(effects.values()))
                contrasts.append(dict(panel=panel, comparison=f'{left} minus {right}', metric=metric,
                                      mean=float(deltas.mean()), positive_songs=int((deltas > 0).sum()),
                                      songs=len(deltas), smallest=float(deltas.min()), largest=float(deltas.max())))
        audit['counts'][panel+'_rollouts'] = len(policies) * len(songs) * len(cfg['starts']) * cfg['draws']
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'by_song.csv', song_rows)
    write_csv(output / 'by_endpoint.csv', endpoint_rows)
    write_csv(output / 'paired_differences.csv', contrasts)
    plot_song_effects(song_rows, cfg['seeds'], output)
    launch = read(root / 'launch.json')
    seconds = sum(row['seconds'] for row in launch['stages'].values())
    summary = dict(run_id=root.name, arms=by_arm, audit=audit, worker_seconds=seconds,
                   estimated_active_compute_usd=seconds * launch['hourly_usd']/3600,
                   maximum_reserved_compute_usd=launch['max_worker_compute_usd'])
    summary['identical_matched_rl_and_joint_paths'] = shared_paths
    billing = root / 'billing.json'
    if billing.exists() and read(billing):
        charges = read(billing)
        assert len({r['object_id'] for r in charges}) == 1
        summary['metered_app_compute_usd'] = str(sum(Decimal(r['cost']) for r in charges
                                                     if r['resource'] in {'T4', 'CPU', 'Memory'}))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    if render:
        key = []
        rng = np.random.default_rng(cfg['evaluation_seed'])
        for song in cfg['review_songs']:
            order = rng.permutation(['frozen', 'bc-42', 'rl-42', 'rl_plus_bc-42']).tolist()
            paths = [np.load(root / 'evaluation' / f'{song}_{p}.npy', allow_pickle=False) for p in order]
            audio = ROOT / 'data/bc_exploration' / f'{song}.wav'
            render_panel(paths, list('ABCD'), audio, cfg['scored_frames'][0], output / f'{song}_review.mp4')
            key.append(dict(song=song, start=0, draw=0, audio_sha256=digest(audio), panels=dict(zip('ABCD',order))))
        (output / 'review_key.json').write_text(json.dumps(key, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/bc_pilot')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    summarize(args.root, args.output, args.render)
