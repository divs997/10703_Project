"""Why Best-of-N works while policy-gradient RL barely moves: four zero-training checks on existing logs.

    conda run -n 10703 python scripts/rl_vs_search_analysis.py

No model is run and nothing under runs/, configs/ or an existing reports/ folder is modified. The script
re-reads logs that earlier phases already wrote and answers one question (raised at office hours):
"picking the best of N rollouts works, so why does RL, which rewards the best rollouts, not?"

  1. Best-of-N is selection on sampling noise. The spread of F1 between draws of the *same* (song, start)
     under Frozen predicts the Best-of-N gain with no free parameter.
  2. That luck is local and song-specific. It does not persist within a rollout, and a Best-of-8 winner is
     an ordinary dance against any other song's beats.
  3. PPO on its own training songs. A fixed-effects learning curve over revisits of the same (song, start),
     compared with the best-of-8 headroom available inside each training batch, and with what the KL budget
     would have allowed.
  4. Track B on its own training rollouts: training F1 by round, and the pre-update DPO pair accuracy.

Inputs (local only; runs/ is not in git, so the committed reports/rl_vs_search/ is the reference):
  runs/diagnostics/diag_v1-20261130T083338Z/frozen/{rt_matched,fd_matched}.json   Frozen, 8 CRN draws per slot
  runs/track_a/study2/<arm>-<seed>/training.json                                  PPO, 24 rounds x 8 x 8
  runs/track_b/track_b_final_locked-20261128T235729Z/<arm>-<seed>/training.json   Track B, 30 rounds
Inputs (tracked): reports/test_time_search, reports/expert_iteration, reports/diagnostics via scripts.final_data.

Outputs: reports/rl_vs_search/{summary.json, *.csv, fig_where_the_gain_goes.{png,pdf}}.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_data as fd  # noqa: E402
from scripts.beat_metrics import score_events  # noqa: E402

ROOT = fd.ROOT
OUT = fd.REPORTS / 'rl_vs_search'
DIAG = ROOT / 'runs/diagnostics/diag_v1-20261130T083338Z/frozen'
TRACK_A = ROOT / 'runs/track_a/study2'
TRACK_B = ROOT / 'runs/track_b/track_b_final_locked-20261128T235729Z'
PANELS = {'aist': ('rt_matched.json', 'reserved_test'), 'fd': ('fd_matched.json', 'finedance_test')}
VERIFIER = {'f1_100ms': 0.7, 'bas': 0.3}          # configs/tts_locked.json: "argmax 0.7*F1@100 + 0.3*BAS"
PPO_BEAT_ARMS = ('ppo_terminal', 'ppo_causal', 'ppo_causal_kl3')      # return = beat reward only
PPO_BONUS_ARMS = ('ppo_causal_kl3_div',)                              # return also holds a diversity bonus
BOOT = 10000
RNG = np.random.default_rng(10703)


def f1_100(music, motion, start, stop):
    return score_events(np.asarray(music, dtype=np.int64), np.asarray(motion, dtype=np.int64), start, stop)['f1_100ms']


def expected_max_normal(n):
    """E[max of n iid standard normals], by numerical integration (no typed constants)."""
    return integrate.quad(lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1), -10, 10)[0]


def boot_ci(per_unit, statistic=np.mean):
    """Percentile bootstrap over units (songs or slots)."""
    per_unit = np.asarray(per_unit)
    draws = [statistic(per_unit[RNG.integers(0, len(per_unit), len(per_unit))]) for _ in range(BOOT)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------------------------------------------
def load_slots(tag):
    rollouts = json.loads((DIAG / PANELS[tag][0]).read_text())
    slots = defaultdict(list)
    for r in rollouts:
        slots[(r['song'], r['start'])].append(r)
    sizes = {len(v) for v in slots.values()}
    if sizes != {8}:
        raise ValueError(f'{tag}: expected 8 draws per slot, found {sizes}')
    worst = max(abs(f1_100(r['music_events'], r['motion_events'], r['start_frame'], r['stop_frame']) - r['f1_100ms'])
                for r in rollouts)
    if worst > 1e-12:
        raise ValueError(f'{tag}: stored F1 not reproduced (max error {worst})')
    return slots


def best_of_n(slots, tag):
    """Check 1. Predicted Best-of-N gain from between-draw noise alone vs the gain the search study measured."""
    f1 = np.array([[r['f1_100ms'] for r in v] for v in slots.values()])                    # [slot, 8]
    score = np.array([[sum(w * r[k] for k, w in VERIFIER.items()) for r in v] for v in slots.values()])
    songs = [k[0] for k in slots]
    sd_within = float(np.sqrt(f1.var(axis=1, ddof=1).mean()))
    sd_between = float(f1.mean(axis=1).std(ddof=1))
    rows = []
    for n in (2, 4, 8, 16):
        row = dict(panel=tag, n=n, predicted_gaussian=sd_within * expected_max_normal(n))
        if n <= f1.shape[1]:
            # exact expectation over every n-subset of the 8 stored draws, selecting with the search verifier
            subsets = list(itertools.combinations(range(f1.shape[1]), n))
            gain = np.zeros(len(f1))
            for subset in subsets:
                idx = list(subset)
                pick = score[:, idx].argmax(axis=1)
                gain += f1[np.arange(len(f1)), np.array(idx)[pick]] - f1.mean(axis=1)
            gain /= len(subsets)
            by_song = np.array([gain[[i for i, s in enumerate(songs) if s == song]].mean() for song in dict.fromkeys(songs)])
            row['predicted_resampled'] = float(by_song.mean())
            row['predicted_resampled_lo'], row['predicted_resampled_hi'] = boot_ci(by_song)
        else:
            row['predicted_resampled'] = row['predicted_resampled_lo'] = row['predicted_resampled_hi'] = None
        pair = fd.tts_pair(PANELS[tag][1], f'Frozen BoN-{n}', 'Frozen N=1', 'f1_100ms')
        row['observed'], row['observed_lo'], row['observed_hi'] = pair['mean'], pair['lo'], pair['hi']
        rows.append(row)
    return dict(sd_within=sd_within, sd_between=sd_between, slots=len(f1), draws=int(f1.shape[1]), rows=rows)


def luck(slots, tag):
    """Check 2. Is a rollout's beat alignment a property of the rollout (persistent, transferable) or local luck?"""
    keys = list(slots)
    start, stop = slots[keys[0]][0]['start_frame'], slots[keys[0]][0]['stop_frame']
    mid = (start + stop) // 2
    quarters = [(start + i * (stop - start) // 4, start + (i + 1) * (stop - start) // 4) for i in range(4)]
    beats = {}
    for (song, _), v in slots.items():
        beats.setdefault(song, v[0]['music_events'])
    halves, seg = [], []
    own_best, own_mean, other_best, other_mean = [], [], [], []
    for (song, _), v in slots.items():
        halves.append(np.array([[f1_100(r['music_events'], r['motion_events'], a, b) for a, b in ((start, mid), (mid, stop))]
                                for r in v]))
        seg.append(np.array([[f1_100(r['music_events'], r['motion_events'], a, b) for a, b in quarters] for r in v]))
        full = np.array([r['f1_100ms'] for r in v])
        winner = v[int(full.argmax())]
        others = [b for s, b in beats.items() if s != song]
        own_best.append(full.max())
        own_mean.append(full.mean())
        other_best.append(np.mean([f1_100(b, winner['motion_events'], start, stop) for b in others]))
        other_mean.append(np.mean([f1_100(b, r['motion_events'], start, stop) for r in v for b in others]))
    halves, seg = np.array(halves), np.array(seg)                       # [slot, draw, 2], [slot, draw, 4]
    dev = halves - halves.mean(axis=1, keepdims=True)                   # remove the slot (song, start) level

    def half_r(index):
        d = dev[index].reshape(-1, 2)
        return float(np.corrcoef(d[:, 0], d[:, 1])[0, 1])

    r_all = half_r(np.arange(len(dev)))
    r_boot = [half_r(RNG.integers(0, len(dev), len(dev))) for _ in range(BOOT)]
    seg_dev = (seg - seg.mean(axis=1, keepdims=True)).reshape(-1, 4)
    quarter_r = np.corrcoef(seg_dev.T)[np.triu_indices(4, 1)]
    return dict(
        slots=len(keys), draws=int(halves.shape[1]), frames=[start, stop],
        split_half_r=r_all, split_half_r_lo=float(np.percentile(r_boot, 2.5)), split_half_r_hi=float(np.percentile(r_boot, 97.5)),
        quarter_r_mean=float(quarter_r.mean()), quarter_r_max_abs=float(np.abs(quarter_r).max()),
        slot_mean_f1=float(np.mean(own_mean)), winner_own_f1=float(np.mean(own_best)),
        winner_other_songs_f1=float(np.mean(other_best)), any_draw_other_songs_f1=float(np.mean(other_mean)),
        winner_other_minus_any=float(np.mean(other_best) - np.mean(other_mean)),
        # illustration only: selecting the best of 8 separately in each quarter (segments cannot be spliced)
        quarter_mean_f1=float(seg.mean()), quarter_best_of_8_f1=float(seg.max(axis=1).mean()),
        smc8_f1=fd.tts_row(PANELS[tag][1], 'frozen', 'smc8', 'argmax')['f1_100ms'],
    )


def ppo_in_sample():
    """Check 3. Fixed-effects learning curve over revisits of the same (song, start) in PPO study2."""
    runs = []
    for path in sorted(TRACK_A.glob('*-4[23]/training.json')):
        arm, seed = path.parent.name.rsplit('-', 1)
        if arm not in PPO_BEAT_ARMS + PPO_BONUS_ARMS:
            continue
        log = json.loads(path.read_text())
        visits, group_var, headroom = defaultdict(list), [], []
        for record in log:
            returns = np.array(record['returns']).reshape(len(record['conditions']), -1)
            for (song, start), group in zip(record['conditions'], returns):
                visits[(song, start)].append((record['round'], group.mean()))
                group_var.append(group.var(ddof=1))
                headroom.append(group.max() - group.mean())
        x, y, last_first = [], [], []
        for v in visits.values():
            if len(v) > 1:
                a = np.array(sorted(v))
                x.extend(a[:, 0] - a[:, 0].mean())
                y.extend(a[:, 1] - a[:, 1].mean())
                last_first.append(a[-1, 1] - a[0, 1])
        x, y = np.array(x), np.array(y)
        slope = float(x @ y / (x @ x))
        rounds = len(log)
        final_kl = np.mean([u['forward_kl'] for u in log[-1]['updates']])
        runs.append(dict(arm=arm, seed=int(seed), rounds=rounds, trajectories=int(sum(len(r['returns']) for r in log)),
                         conditions=len(visits), revisited=len(last_first),
                         trajectories_per_condition=float(sum(len(r['returns']) for r in log) / len(visits)),
                         gain_over_training=slope * (rounds - 1), last_minus_first_visit=float(np.mean(last_first)),
                         within_group_sd=float(np.sqrt(np.mean(group_var))), best_of_8_minus_mean=float(np.mean(headroom)),
                         forward_kl_per_action_final=float(final_kl), returns_include_diversity_bonus=arm in PPO_BONUS_ARMS))
    beat = [r for r in runs if not r['returns_include_diversity_bonus']]
    gains = np.array([r['gain_over_training'] for r in beat])
    headroom = float(np.mean([r['best_of_8_minus_mean'] for r in beat]))
    summary = dict(
        runs=len(beat), gain=float(gains.mean()), gain_se=float(gains.std(ddof=1) / math.sqrt(len(gains))),
        gain_runs_positive=int((gains > 0).sum()), gain_p_ttest=float(stats.ttest_1samp(gains, 0).pvalue),
        last_minus_first_visit=float(np.mean([r['last_minus_first_visit'] for r in beat])),
        best_of_8_headroom=headroom, share_of_headroom=float(gains.mean() / headroom),
        within_group_sd=float(np.mean([r['within_group_sd'] for r in beat])),
        trajectories_per_run=beat[0]['trajectories'], conditions_per_run=beat[0]['conditions'],
        trajectories_per_condition=beat[0]['trajectories_per_condition'],
        gain_all_8_runs=float(np.mean([r['gain_over_training'] for r in runs])),
    )
    # What the KL budget would allow. For a reward with standard deviation sigma, the largest mean shift any policy
    # within KL <= d of pi_0 can produce is sigma*sqrt(2d) (attained by the exponential tilt; Gaussian approximation).
    locked = [r for r in beat if r['arm'] == 'ppo_causal_kl3']
    kl_seq = float(np.mean([r['kl_rev_seq_nats'] for r in fd.table('syn_endpoints') if r['policy'] == 'ppo_causal_kl3']))
    sigma = float(np.mean([r['within_group_sd'] for r in locked]))
    gain = float(np.mean([r['gain_over_training'] for r in locked]))
    useful = (gain / sigma) ** 2 / 2
    summary['kl3'] = dict(kl_seq_nats=kl_seq, within_group_sd=sigma, gain=gain, kl_allowed_gain=sigma * math.sqrt(2 * kl_seq),
                          useful_kl_nats=useful, useful_kl_share=useful / kl_seq,
                          share_of_allowed=gain / (sigma * math.sqrt(2 * kl_seq)))
    return runs, summary


def track_b_training():
    """Check 4. Track B training-rollout F1 by round, and DPO pair accuracy measured before each update."""
    runs = []
    for path in sorted(TRACK_B.glob('*-4[23]/training.json')):
        arm, seed = path.parent.name.rsplit('-', 1)
        log = json.loads(path.read_text())
        f1 = np.array([r['train_f1_100ms'] for r in log], dtype=float)
        rounds = np.arange(len(f1))
        third = len(f1) // 3
        row = dict(arm=arm, seed=int(seed), rounds=len(f1), f1_first_third=float(f1[:third].mean()),
                   f1_middle_third=float(f1[third:2 * third].mean()), f1_last_third=float(f1[2 * third:].mean()),
                   last_minus_first_third=float(f1[2 * third:].mean() - f1[:third].mean()),
                   fitted_change_over_training=float(np.polyfit(rounds, f1, 1)[0] * (len(f1) - 1)),
                   forward_kl_per_action_final=log[-1].get('forward_kl'))
        # round 1 has pi_theta = pi_0, so every margin is exactly 0 and the logged accuracy is 0 by construction
        acc = [r['dpo_accuracy'] for r in log[1:] if r.get('dpo_accuracy') is not None]
        row['dpo_pair_accuracy_pre_update'] = float(np.mean(acc)) if acc else None
        row['dpo_pair_accuracy_last_10'] = float(np.mean(acc[-10:])) if acc else None
        runs.append(row)
    change = np.array([r['last_minus_first_third'] for r in runs])
    fitted = np.array([r['fitted_change_over_training'] for r in runs])
    acc = np.array([r['dpo_pair_accuracy_pre_update'] for r in runs if r['dpo_pair_accuracy_pre_update'] is not None])
    summary = dict(
        runs=len(runs), arms=sorted({r['arm'] for r in runs}),
        f1_first_third=float(np.mean([r['f1_first_third'] for r in runs])),
        f1_middle_third=float(np.mean([r['f1_middle_third'] for r in runs])),
        f1_last_third=float(np.mean([r['f1_last_third'] for r in runs])),
        last_minus_first_third=float(change.mean()), last_minus_first_third_se=float(change.std(ddof=1) / math.sqrt(len(change))),
        last_minus_first_runs_positive=int((change > 0).sum()),
        fitted_change=float(fitted.mean()), fitted_change_se=float(fitted.std(ddof=1) / math.sqrt(len(fitted))),
        dpo_runs=len(acc), dpo_pair_accuracy_pre_update=float(acc.mean()),
        dpo_pair_accuracy_se=float(acc.std(ddof=1) / math.sqrt(len(acc))),
    )
    return runs, summary


def recovered_share():
    """How much of search's gain each training route recovers (tracked sources only)."""
    teacher = fd.find('exit_buffer', kind='smc8')['phase_gain']
    out = {}
    for policy in ('exit_sft_head', 'exit_sft_repr'):
        seen = fd.find('exit_train', policy=policy)['phase_gain']
        unseen = fd.find('exit_main', panel='AIST++ reserved_test', policy=policy)['phase_gain']
        out[policy] = dict(seen_gain=seen, unseen_gain=unseen, teacher_gain=teacher, seen_share=seen / teacher,
                           unseen_share=unseen / teacher)
    return out


# ---------------------------------------------------------------------------------------------------------------
INK, MUTED, RULE = '#1A1A1A', '#5F6368', '#D0D4D9'
BLUE, VERMILLION, GREY = '#0072B2', '#D55E00', '#8A8F96'      # project theme: trained = blue, search = vermillion


def figure(summary):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 12,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'axes.linewidth': 0.9,
                         'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw=dict(width_ratios=[1.0, 1.1], wspace=0.16))

    rows = summary['best_of_n']['aist']['rows']
    n = [r['n'] for r in rows]
    x = np.arange(len(n))
    left.plot(x, [r['predicted_gaussian'] for r in rows], color=GREY, lw=2, ls=(0, (4, 2)), marker='o', ms=8, mfc='white',
              mew=2, zorder=2, label='Predicted from sampling noise alone')
    left.errorbar(x, [r['observed'] for r in rows],
                  yerr=[[r['observed'] - r['observed_lo'] for r in rows], [r['observed_hi'] - r['observed'] for r in rows]],
                  color=VERMILLION, lw=2, marker='o', ms=8, capsize=3, zorder=3, label='Measured Best-of-N gain')
    left.annotate(f"+{rows[-1]['observed']:.3f}", (x[-1], rows[-1]['observed']), xytext=(9, -5), textcoords='offset points',
                  color=INK, fontsize=11.5)
    left.annotate(f"+{rows[-1]['predicted_gaussian']:.3f}", (x[-1], rows[-1]['predicted_gaussian']), xytext=(9, -1),
                  textcoords='offset points', color=MUTED, fontsize=11.5)
    left.set_xticks(x)
    left.set_xticklabels([str(v) for v in n])
    left.set_xlim(-0.3, len(n) - 0.3)
    left.set_ylim(0, 0.17)
    left.set_xlabel('N rollouts per song (Frozen Bailando++)')
    left.set_ylabel('Gain in beat F1@100 over one rollout')
    left.grid(axis='y', color=RULE, lw=0.7)
    left.set_axisbelow(True)
    left.legend(frameon=False, loc='upper left', fontsize=11)
    left.set_title('Best-of-N is selection on sampling noise', loc='left', fontweight='bold', fontsize=13.5, pad=10)

    ppo, exits = summary['ppo_in_sample'], summary['recovered']['exit_sft_head']
    bars = [('PPO on its own training songs', 'share of the best-of-8 headroom in its batches', ppo['share_of_headroom']),
            ('Distilled student, songs it trained on', 'share of the SMC-8 teacher gain', exits['seen_share']),
            ('Distilled student, unseen songs', 'share of the SMC-8 teacher gain', exits['unseen_share'])]
    y = np.arange(len(bars))[::-1].astype(float)
    right.barh(y, [100 * v for _, _, v in bars], height=0.34, color=BLUE, zorder=3)
    right.axvline(0, color=INK, lw=0.9, zorder=4)
    right.axvline(100, color=VERMILLION, lw=2.5, zorder=2)
    right.text(98.5, len(bars) - 0.62, 'Search on the\nsame songs: 100%', color=INK, ha='right', va='top', fontsize=11,
               linespacing=1.25)
    for yi, (label, basis, v) in zip(y, bars):
        right.text(0.8, yi + 0.25, label, va='bottom', ha='left', fontsize=12, fontweight='bold')
        right.text(0.8, yi - 0.25, basis, va='top', ha='left', fontsize=10.5, color=MUTED)
        right.text(max(100 * v, 0) + 1.5, yi, f'{100 * v:.0f}%'.replace('-', '\u2212'), va='center', ha='left', fontsize=12.5)
    right.set_yticks([])
    right.spines['left'].set_visible(False)
    right.set_xlim(-6, 104)
    right.set_ylim(-0.6, len(bars) - 0.35)
    right.set_xticks([0, 25, 50, 75, 100])
    right.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    right.set_xlabel('Share of the search gain that training recovers')
    right.grid(axis='x', color=RULE, lw=0.7)
    right.set_axisbelow(True)
    right.set_title('Training recovers little of it, then fails to transfer', loc='left', fontweight='bold', fontsize=13.5, pad=10)
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_where_the_gain_goes.{suffix}', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(best_of_n={}, luck={})
    bon_rows, luck_rows = [], []
    for tag in PANELS:
        slots = load_slots(tag)
        summary['best_of_n'][tag] = best_of_n(slots, tag)
        summary['luck'][tag] = luck(slots, tag)
        bon_rows.extend(summary['best_of_n'][tag]['rows'])
        luck_rows.append(dict(panel=tag, **{k: v for k, v in summary['luck'][tag].items() if k != 'frames'}))
    ppo_runs, summary['ppo_in_sample'] = ppo_in_sample()
    tb_runs, summary['track_b_training'] = track_b_training()
    summary['recovered'] = recovered_share()
    summary['protocol'] = dict(
        frozen_rollouts='runs/diagnostics/diag_v1-20261130T083338Z/frozen: 8 Gumbel-max CRN draws per (song, start); '
                        '8 AIST++ reserved-test songs x 2 starts, 12 FineDance tracks x 2 starts',
        observed_best_of_n='reports/test_time_search/paired_differences.csv (3 independent runs, nested subsets of 16)',
        ppo='runs/track_a/study2: 24 rounds x 8 conditions x 8 draws; return = 0.45 F1@100 + 0.30 F1@50 + 0.25 BAS - guards',
        track_b='runs/track_b/track_b_final_locked-20261128T235729Z: 6 arms x 2 seeds, 30 to 40 rounds each',
        bootstrap=BOOT, seed=10703)
    write_csv('bon_order_statistics.csv', bon_rows)
    write_csv('luck_locality.csv', luck_rows)
    write_csv('ppo_in_sample_by_run.csv', ppo_runs)
    write_csv('track_b_training_by_run.csv', tb_runs)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    figure(summary)

    for tag in PANELS:
        b, k = summary['best_of_n'][tag], summary['luck'][tag]
        print(f'[{tag}] within-slot SD {b["sd_within"]:.4f} (between-slot {b["sd_between"]:.4f}), {b["slots"]} slots x {b["draws"]}')
        for r in b['rows']:
            resampled = '   n/a ' if r['predicted_resampled'] is None else f'{r["predicted_resampled"]:+.4f}'
            print(f'   BoN-{r["n"]:<2d} gaussian {r["predicted_gaussian"]:+.4f}  resampled {resampled}  observed {r["observed"]:+.4f} '
                  f'[{r["observed_lo"]:+.4f}, {r["observed_hi"]:+.4f}]')
        print(f'   split-half r {k["split_half_r"]:+.3f} [{k["split_half_r_lo"]:+.3f}, {k["split_half_r_hi"]:+.3f}]; quarter r mean '
              f'{k["quarter_r_mean"]:+.3f}; slot mean {k["slot_mean_f1"]:.4f}; winner own {k["winner_own_f1"]:.4f}; winner vs other '
              f'songs {k["winner_other_songs_f1"]:.4f}; any draw vs other songs {k["any_draw_other_songs_f1"]:.4f}; quarter best-of-8 '
              f'{k["quarter_best_of_8_f1"]:.4f} (quarter mean {k["quarter_mean_f1"]:.4f}; SMC-8 {k["smc8_f1"]:.4f})')
    p = summary['ppo_in_sample']
    for r in ppo_runs:
        print(f'   {r["arm"]:20s} {r["seed"]}  gain {r["gain_over_training"]:+.4f}  last-first {r["last_minus_first_visit"]:+.4f}  '
              f'sd {r["within_group_sd"]:.4f}  best-of-8 {r["best_of_8_minus_mean"]:.4f}')
    print(f'[ppo] {p["runs"]} beat-reward runs: gain {p["gain"]:+.4f} +- {p["gain_se"]:.4f} (SE), {p["gain_runs_positive"]}/{p["runs"]} positive, '
          f't-test p {p["gain_p_ttest"]:.4f}; headroom {p["best_of_8_headroom"]:.4f}; share {100 * p["share_of_headroom"]:.1f}%; '
          f'{p["trajectories_per_condition"]:.1f} trajectories per (song, start)')
    print(f'[ppo kl3] KL {p["kl3"]["kl_seq_nats"]:.3f} nats/seq, sd {p["kl3"]["within_group_sd"]:.4f}: allowed {p["kl3"]["kl_allowed_gain"]:+.4f}, '
          f'got {p["kl3"]["gain"]:+.4f} ({100 * p["kl3"]["share_of_allowed"]:.1f}%); useful KL {p["kl3"]["useful_kl_nats"]:.4f} nats '
          f'({100 * p["kl3"]["useful_kl_share"]:.2f}%)')
    t = summary['track_b_training']
    print(f'[track b] {t["runs"]} runs: train F1 thirds {t["f1_first_third"]:.4f} / {t["f1_middle_third"]:.4f} / {t["f1_last_third"]:.4f}; '
          f'last-first {t["last_minus_first_third"]:+.4f} +- {t["last_minus_first_third_se"]:.4f}, {t["last_minus_first_runs_positive"]}/{t["runs"]} up; '
          f'fitted {t["fitted_change"]:+.4f} +- {t["fitted_change_se"]:.4f}; DPO pre-update pair accuracy {t["dpo_pair_accuracy_pre_update"]:.3f} '
          f'+- {t["dpo_pair_accuracy_se"]:.3f} ({t["dpo_runs"]} runs)')
    for policy, r in summary['recovered'].items():
        print(f'[{policy}] seen {r["seen_gain"]:+.4f} ({100 * r["seen_share"]:.0f}% of teacher {r["teacher_gain"]:+.4f}); unseen {r["unseen_gain"]:+.4f} '
              f'({100 * r["unseen_share"]:.0f}%)')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
