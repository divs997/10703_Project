"""Validate completed continuation artifacts and produce the research readout."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.longer_beats_protocol import ROOT, configs, evaluation_panel, read, stage_round, stages, training_panel
from scripts.rescore_midpoint_pilot import write_csv
from scripts.summarize_midpoint_beats import aggregate, delta, mean, panel_cases, song_means
from infra.modal_longer_beats import hourly_compute, write

ALIGNMENT = ('bas', 'precision_100ms', 'recall_100ms', 'f1_100ms',
             'coverage_50ms', 'coverage_100ms', 'coverage_150ms')
MOTION = ('motion_events_per_s', 'mean_joint_speed', 'rms_jerk', 'stationary_fraction')
CODE = ('upper_action_entropy', 'lower_action_entropy', 'upper_empirical_entropy',
        'lower_empirical_entropy', 'upper_unique_codes', 'lower_unique_codes',
        'adjacent_repeat_fraction')
TRAINING_DIAGNOSTICS = ('reward_mean', 'reward_std', 'advantage_mean', 'advantage_std',
                        'critic_loss', 'implied_mean_value', 'actor_grad_norm', 'critic_grad_norm',
                        'reference_kl', 'likelihood_max_error', 'normalized_bin', 'bas')


def eval_summary(path, split, group, draws, experiment):
    panel = read(path)
    rows = panel['cases']
    conditions = panel['conditions']
    songs = [pair['song_id'] for pair in split['pairs'] if pair['split'] == group]
    expected = evaluation_panel(songs, len(split['starts']), draws)
    if (panel['mode'] != 'stochastic' or panel['group'] != group
            or [(r['song'], r['start'], r['draw']) for r in rows] != expected):
        raise ValueError(f'Unexpected evaluation panel in {path}')
    keys = {(r['song'], r['start']) for r in conditions}
    if len(keys) != len(conditions) or keys != {case[:2] for case in expected}:
        raise ValueError(f'Missing condition diagnostics in {path}')
    scores = song_means(rows, True)
    fields = ALIGNMENT + MOTION + CODE + tuple(
        f'repeated_{n}gram_fraction' for n in experiment['repetition_window_steps'])
    for song in songs:
        samples = [r for r in rows if r['song'] == song]
        scores[song].update({key: mean([r[key] for r in samples]) for key in fields})
        by_start = [r for r in conditions if r['song'] == song]
        for row in by_start:
            if row['draws'] != draws or row['total_pairs'] != draws * (draws - 1) // 2:
                raise ValueError(f'Invalid draw count in {path}')
        scores[song]['duplicate_pair_fraction'] = mean([r['duplicate_pairs'] / r['total_pairs'] for r in by_start])
        for branch in ('upper', 'lower'):
            scores[song][f'{branch}_condition_unique_codes'] = mean(
                [r[f'{branch}_condition_unique_codes'] for r in by_start])
    overall = {key: mean([row[key] for row in scores.values()]) for key in scores[songs[0]]}
    return rows, conditions, scores, overall


def completed(run, experiment, config_hash):
    ledger = read(run / 'launch.json')
    result = {}
    for attempt in ledger['attempts']:
        stage = attempt['stage']
        directory = run / stage / f"attempt-{attempt['attempt']}"
        if attempt['status'] == 'completed':
            summary = read(directory / 'summary.json')
            if (stage in result or summary['stage'] != stage or not summary['frozen_verified']
                    or summary['continuation_sha256'] != config_hash
                    or summary['manifest']['protocol_sha256'] != experiment['protocol_sha256']
                    or summary['manifest']['split_sha256'] != experiment['split_sha256']):
                raise ValueError(f'Invalid stage evidence at {directory}')
            result[stage] = directory, summary
    if result.keys() != stages(experiment).keys() or ledger['continuation_sha256'] != config_hash:
        raise ValueError('Run is incomplete or has different provenance')
    return ledger, result


def training_rows(run, parent, completed_stages, experiment, protocol, split):
    songs = [p['song_id'] for p in split['pairs'] if p['split'] == 'adaptation']
    starts = len(split['starts'])
    tracks = {}
    for arm, expected_hash in experiment['parents'].items():
        summary = read(parent / arm / 'summary.json')
        if summary['checkpoint_sha256'] != expected_hash or summary['rounds'] != experiment['parent_round']:
            raise ValueError(f'Wrong historical evidence for {arm}')
        rows = read(parent / arm / 'training.json')
        for end in experiment['validation_rounds']:
            stage = f'{arm}-r{end:03d}'
            directory, info = completed_stages[stage]
            _, first, _ = stage_round(stage, experiment)
            if (info['input_checkpoint_sha256'] != expected_hash or info['round'] != end
                    or info['train_cases'] != (end - first) * protocol['batch']
                    or info['first_round'] != first):
                raise ValueError(f'Checkpoint lineage or count mismatch for {stage}')
            for number in range(first + 1, end + 1):
                owner = directory if number > info['restored_round'] else run / stage / 'attempt-1'
                rows.append(read(owner / f'train_{number:03d}.json'))
            expected_hash = info['checkpoint_sha256']
        if [row['round'] for row in rows] != list(range(1, experiment['primary_round'] + 1)):
            raise ValueError(f'Gaps or duplicates in training rounds for {arm}')
        seed = int(arm.split('-')[1])
        for row in rows:
            number = row['round']
            panel, sampler_seed = training_panel(songs, starts, protocol['batch'], seed, number)
            if ([(r['song'], r['start'], r['draw']) for r in row['cases']] != panel
                    or row.get('sampling_seed', sampler_seed) != sampler_seed):
                raise ValueError(f'Data schedule changed in {arm} round {number}')
            row['training_trajectories'] = number * protocol['batch']
            row['implied_mean_value'] = row['reward_mean'] - row['advantage_mean']
            for key in ('bas', 'normalized_bin', 'motion_events_per_s'):
                row[key] = mean([r[key] for r in row['cases']])
        tracks[arm] = rows
    return tracks


def compute_ledger(run, launches, done, experiment, protocol, usage, stopped_reference=None):
    counts = defaultdict(int)
    times = defaultdict(float)
    attempts = []
    evidence = [(run, entry) for entry in launches['attempts']]
    if stopped_reference is not None:
        prior = read(stopped_reference / 'launch.json')['attempts']
        note = read(stopped_reference / 'operator_note.json')
        if (len(prior) != 1 or prior[0]['stage'] != 'reference'
                or prior[0]['app_id'] != note['app_id'] or note['recorded_training_trajectories'] != 0):
            raise ValueError('Unexpected evidence for the stopped reference attempt')
        entry = dict(prior[0], status='stopped', exit_reason=note['reason'])
        evidence.insert(0, (stopped_reference, entry))
    for run_directory, item in evidence:
        attempt = dict(item)
        attempt['run_id'] = run_directory.name
        path = run_directory / attempt['stage'] / f"attempt-{attempt['attempt']}"
        summary = path / 'summary.json'
        train = [read(p) for p in path.glob('train_*.json')]
        eval_count = sum(len(read(p)) for p in path.glob('batch_*.json'))
        train_count = sum(len(r['cases']) for r in train)
        if run_directory == stopped_reference and (train_count or eval_count != note['recorded_reference_trajectories']):
            raise ValueError('Stopped reference counts disagree with its durable files')
        counts['training_trajectories_executed'] += train_count
        counts['evaluation_trajectories_executed'] += eval_count
        counts['actor_updates_executed'] += len(train)
        counts['critic_updates_executed'] += len(train)
        times['recorded_training_seconds'] += sum(r['train_seconds'] for r in train)
        attempt.update(recorded_training_trajectories=train_count, recorded_evaluation_trajectories=eval_count)
        check = path / 'resume_check.json'
        if check.exists():
            probe = read(check)
            counts['disposable_trajectories_executed'] += probe['trajectories']
            counts['disposable_action_pairs'] += probe['trajectories'] * probe['steps']
            counts['actor_updates_executed'] += probe['actor_updates']
            counts['critic_updates_executed'] += probe['critic_updates']
        if summary.exists():
            result = read(summary)
            if eval_count != result['evaluation_cases'] or train_count != result.get('new_train_cases', 0):
                raise ValueError(f'Execution counts disagree with durable batch logs in {path}')
            attempt['worker_seconds_measured'] = result['worker_seconds']
            times['completed_worker_seconds'] += result['worker_seconds']
            times['completed_evaluation_seconds'] += result['evaluation_seconds']
        attempts.append(attempt)
    counts['training_trajectories_used'] = sum(record.get('train_cases', 0) for _, record in done.values())
    counts['validation_trajectories_used'] = sum(record['evaluation_cases'] for stage, (_, record)
                                                in done.items() if stage != 'follow-up')
    counts['follow_up_trajectories_used'] = done['follow-up'][1]['evaluation_cases'] if experiment['test_follow_up'] else 0
    counts['scored_frames_recorded'] = protocol['scored_frames'] * (
        counts['training_trajectories_executed'] + counts['evaluation_trajectories_executed'])
    counts['sampled_action_pairs_recorded'] = counts['scored_frames_recorded'] // protocol['prefix_frames'] + counts['disposable_action_pairs']
    values = {key: Decimal(value) for key, value in launches['latest_rates'].items()}
    costs = dict(completed_worker_compute_estimate_usd=float(hourly_compute(values)) *
                 times['completed_worker_seconds'] / 3600)
    if usage:
        by_app = defaultdict(Counter)
        for row in read(usage):
            by_app[row['object_id']][row['resource']] += Decimal(row['cost'])
        app_ids = {attempt['app_id'] for attempt in attempts}
        if any(not {'T4', 'Memory', 'CPU'} <= by_app[app].keys() for app in app_ids):
            raise ValueError('The billing export is missing one or more continuation apps')
        resource_totals = Counter()
        for app in app_ids:
            resource_totals.update(by_app[app])
        costs['metered_by_app_usd'] = {app: str(sum(by_app[app].values())) for app in sorted(app_ids)}
        costs['metered_app_resources_usd'] = {name: str(cost) for name, cost in resource_totals.items()}
        costs['metered_app_total_usd'] = str(sum(resource_totals.values()))
        times['t4_seconds_implied_by_metering'] = float(3600 * resource_totals['T4'] / values['gpu_hour_cost_t4'])
    return dict(counts=dict(counts), times=dict(times), costs=costs, attempts=attempts,
                interrupted_attempts_can_include_unrecorded_partial_work=any(
                    entry['status'] != 'completed' for entry in attempts))


def plot(output, tracks, validation, batch):
    metrics = [('BAS', 'bas'), ('Matched F1 at 100 ms', 'f1_100ms'),
               ('Speed-signature distance', 'within_song_diversity'),
               ('Repeated 4-code windows', 'repeated_4gram_fraction')]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, (title, key) in zip(axes.flat, metrics):
        for arm, rows in tracks.items():
            points = [(0, validation['baseline', 0][key])] + [
                (num, data[key]) for (policy, num), data in validation.items()
                if policy == arm
            ]
            rounds, values = zip(*sorted(points))
            line, = ax.plot(rounds, values, marker='o', label=arm)
            if key == 'bas':
                x = [r['round'] for r in rows]
                smoothed = np.convolve([r['bas'] for r in rows], np.ones(5) / 5, mode='valid')
                ax.plot(x[4:], smoothed, linestyle=':', linewidth=1, color=line.get_color())
        ax.set(title=title, xlabel='Cumulative training rounds per arm', xlim=(-2, 102))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.axvline(25, color='0.65', linewidth=0.8)
        secondary = ax.secondary_xaxis('top', functions=(lambda x: x * batch, lambda x: x / batch))
        secondary.set_xticks([0, 25 * batch, 50 * batch, 75 * batch, 100 * batch])
        secondary.set_xlabel('Cumulative training trajectories per arm')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, fontsize=9,
               title='Solid lines show fixed validation. Dotted lines show adaptation BAS (5-round mean).')
    fig.savefig(output / 'learning_curves.png', dpi=170)
    plt.close(fig)


def summarize(run, parent, output, usage, stopped_reference=None):
    experiment, protocol, split, hash_value = configs(ROOT / 'configs')
    ledger, done = completed(run, experiment, hash_value)
    tracks = training_rows(run, parent, done, experiment, protocol, split)
    output.mkdir(parents=True, exist_ok=True)

    reference = done['reference'][0]
    if not read(reference / 'resume_check.json')['verified']:
        raise ValueError('Missing on-GPU continuation comparison')
    primary = experiment['primary_round']
    first = experiment['parent_round']
    metric_rows, condition_rows, paired = [], [], []
    validation, song_validation = {}, {}

    def evaluation(path, arm, round_id, group, draws):
        _, conditions, songs, overall = eval_summary(path, split, group, draws, experiment)
        panel_name = 'test follow-up' if group == 'test' else group
        metric_rows.append(dict(group=panel_name, arm=arm, round=round_id, **overall))
        condition_rows.extend(dict(group=panel_name, arm=arm, round=round_id, **r) for r in conditions)
        return songs, overall

    _, validation['baseline', 0] = evaluation(reference / 'validation_baseline.json', 'baseline', 0,
                                               'validation', experiment['validation_draws'])
    for arm in tracks:
        directory = reference
        for number in (first, *experiment['validation_rounds']):
            if number == first:
                path = directory / f'validation_{arm}_{first:03d}.json'
            else:
                path = done[f'{arm}-r{number:03d}'][0] / f'validation_{number:03d}.json'
            song_validation[arm, number], validation[arm, number] = evaluation(
                path, arm, number, 'validation', experiment['validation_draws'])
        paired.append(dict(group='validation', arm=arm,
                           **delta(validation[arm, primary], validation[arm, first])))

    test_scores = {}
    song_deltas = [dict(group='validation', arm=arm, song=song, **delta(
        song_validation[arm, primary][song], song_validation[arm, first][song]))
        for arm in tracks for song in song_validation[arm, first]]
    if experiment['test_follow_up']:
        for arm in tracks:
            historical = panel_cases(parent / 'test' / f'test_{arm}.json', split, 'test', protocol['test_draws'])
            before = song_means(historical, True)
            after, overall = evaluation(done['follow-up'][0] / f'follow_up_{arm}.json', arm, primary,
                                        'test', protocol['test_draws'])
            start = aggregate(before)
            metric_rows.append(dict(group='test follow-up', arm=arm, round=first, **start))
            paired.append(dict(group='test follow-up', arm=arm, **delta({key: overall[key] for key in start}, start)))
            song_deltas.extend(dict(group='test follow-up', arm=arm, song=song, **delta(
                {key: after[song][key] for key in before[song]}, before[song])) for song in before)
            test_scores[arm, first], test_scores[arm, primary] = start, overall

    accounting = compute_ledger(run, ledger, done, experiment, protocol, usage, stopped_reference)
    expected_train = len(tracks) * (primary - first) * protocol['batch']
    expected_val = (1 + len(tracks) * (1 + len(experiment['validation_rounds']))) * sum(
        p['split'] == 'validation' for p in split['pairs']) * len(split['starts']) * experiment['validation_draws']
    expected_test = len(tracks) * sum(p['split'] == 'test' for p in split['pairs']) * len(
        split['starts']) * protocol['test_draws'] if experiment['test_follow_up'] else 0
    counts = accounting['counts']
    if tuple(counts[k] for k in ('training_trajectories_used', 'validation_trajectories_used',
                                 'follow_up_trajectories_used')) != (expected_train, expected_val, expected_test):
        raise ValueError('Observed counts differ from the frozen protocol')
    write(output / 'accounting.json', accounting)
    write(output / 'conditions.json', condition_rows)
    write_csv(output / 'panel_metrics.csv', metric_rows)
    write_csv(output / 'paired_deltas.csv', paired)
    write_csv(output / 'paired_song_deltas.csv', song_deltas)
    write_csv(output / 'training_rounds.csv', [dict(arm=arm, **row)
                                               for arm, rows in tracks.items() for row in rows])
    write_csv(output / 'training_windows.csv', [
        dict(arm=arm, first_round=end - 4, last_round=end,
             **{key: mean([row[key] for row in rows[end-5:end]]) for key in TRAINING_DIAGNOSTICS})
        for arm, rows in tracks.items() for end in (first, *experiment['validation_rounds'])
    ])
    plot(output, tracks, validation, protocol['batch'])

    lines = ['# Bailando++ longer-training follow-up', '',
             f'The fixed endpoint was round {primary}. The continuation used {expected_train:,} training '
             f'trajectories, {expected_val:,} development trajectories, and {expected_test:,} follow-up '
             'trajectories on songs already examined at midpoint. The disposable reload probe is accounted for separately.', '',
             '## Matched round-25 to round-100 changes', '',
             '| Panel | Arm | Δ BAS | Δ F1 at 100 ms | Δ speed-signature distance |',
             '|---|---|---:|---:|---:|']
    lines.extend(f"| {r['group']} | {r['arm']} | {r['bas']:+.4f} | {r['f1_100ms']:+.4f} | "
                 f"{r['within_song_diversity']:+.4f} |" for r in paired)
    lines.extend(['', '## Objective comparison', '',
                  'Each value is BAS-reward arm minus bin-reward arm within a matched seed.', '',
                  '| Panel | Seed | BAS gap at 25 | BAS gap at 100 | F1 gap at 25 | F1 gap at 100 |',
                  '|---|---|---:|---:|---:|---:|'])
    for name, scores in [('validation', validation), ('test follow-up', test_scores)]:
        if not scores:
            continue
        for seed in protocol['training_seeds']:
            gaps = [scores[f'bas-{seed}', r][key] - scores[f'bin-{seed}', r][key]
                    for key in ('bas', 'f1_100ms') for r in (first, primary)]
            lines.append(f"| {name} | {seed} | " + ' | '.join(f'{g:+.4f}' for g in gaps) + ' |')
    lines.extend(['', 'Values average draws and starts within song, then weight songs equally. The transfer '
                  'comparison uses three development songs and four previously inspected test songs. Supervised '
                  'training membership is unknown. With two seeds, seed agreement is descriptive.', '',
                  'The speed-signature metric compares draws under the same conditioning. Code duplicates '
                  'compare complete draws. Repeated windows measure recurrence within a draw. Event density, '
                  'speed, jerk, and stationary fraction describe motion quality. These diagnostics require '
                  'joint interpretation and synchronized clip review.', '',
                  'See [panel metrics](panel_metrics.csv), [song-level deltas](paired_song_deltas.csv), '
                  '[condition diagnostics](conditions.json), [learning curves](learning_curves.png), and '
                  '[compute accounting](accounting.json).'])
    (output / 'FOLLOW_UP_REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--parent', type=Path, default=ROOT / 'runs/midpoint_beats' / configs(ROOT / 'configs')[0]['parent_run'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--usage', type=Path, help='Modal billing usage JSON covering all continuation app IDs')
    parser.add_argument('--stopped-reference', type=Path, help='Include a stopped reference run in usage and counts')
    args = parser.parse_args()
    summarize(args.run, args.parent, args.output, args.usage, args.stopped_reference)
