"""Analyse the single-condition PPO overfit control and its secondary arms (CPU only).

Reads runs/overfit_control/<run>/{training.json, eval_final.json} for the two primary arms and every named job of
configs/overfit_control.json, and writes reports/overfit_control/: summary.json, learning_curve.csv,
runs.csv, eval_contrasts.csv, tables.md, headline.json and fig_overfit_control.{png,pdf}.

python scripts/overfit_control_analysis.py [--runs runs/overfit_control]
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = ROOT/'configs/overfit_control.json'
OUT = ROOT/'reports/overfit_control'
BLUE, VERMILLION, GREY, INK = '#0072B2', '#D55E00', '#8A8F96', '#1b1b1b'
STYLE = {'study2': (BLUE, 'study2 settings'), 'loose': (VERMILLION, 'no anchor, 5x step')}
LATE = 6          # rounds in the "late" window (the last quarter of a 24-round run)


def read(path):
    return json.loads(Path(path).read_text())


def boot_mean(x, n=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), n=len(x))


def boot_diff(a, b, n=20000, seed=0):
    """Mean(a) - mean(b) for independent samples, percentile bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = a[rng.integers(0, len(a), (n, len(a)))].mean(1)-b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return dict(mean=float(a.mean()-b.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def lock(rows):
    return np.array([r['f1_100ms']-r['null_f1_100ms'] for r in rows])


def col(rows, key):
    return np.array([r[key] for r in rows], float)


def draw_agreement(rows, frames=3):
    """Mean share of one draw's motion events that fall within 50 ms of an event of another draw of the same
    (song, start): about 0.22 for independent frozen samples, 1.0 when every draw is the same dance."""
    groups, out, distinct = {}, [], []
    for r in rows:
        groups.setdefault((r['song'], r['start']), []).append(np.array(r['motion_events'], float))
    for ev in groups.values():
        distinct.append(len({tuple(e) for e in ev})/len(ev))
        for i, a in enumerate(ev):
            for j, b in enumerate(ev):
                if i != j and len(a) and len(b):
                    out.append(float((np.abs(a[:, None]-b[None, :]).min(1) <= frames).mean()))
    return (float(np.mean(out)) if out else None), float(np.mean(distinct))


def eval_blocks(folder):
    path = folder/'eval_final.json'
    if not path.exists():
        return {}, {}
    rows = read(path)
    blocks, raw = {}, {}
    for name in sorted({r['condition'] for r in rows}):
        by = {}
        for r in rows:
            if r['condition'] == name:
                by.setdefault(r['actor'], {})[(r['song'], r['start'], r['draw'])] = r
        raw[name] = by
        block = {}
        for actor, table in by.items():
            rs = list(table.values())
            b = dict(n=len(rs), f1_100ms=float(col(rs, 'f1_100ms').mean()), null_f1_100ms=float(col(rs, 'null_f1_100ms').mean()),
                     beat_lock=boot_mean(lock(rs)), kl_seq=float(col(rs, 'kl_seq').mean()),
                     rms_jerk=float(col(rs, 'rms_jerk').mean()), stationary_fraction=float(col(rs, 'stationary_fraction').mean()),
                     events_per_s=float(col(rs, 'events_per_s').mean()))
            b['draw_agreement'], b['distinct_event_lists'] = draw_agreement(rs)
            if rs[0].get('shift'):
                b['f1_100ms_vs_delayed_beats'] = float(col(rs, 'f1_100ms_vs_delayed_beats').mean())
            if actor != 'frozen' and 'frozen' in by and set(table) == set(by['frozen']):
                keys = sorted(table)
                d = [(table[k]['f1_100ms']-table[k]['null_f1_100ms'])-(by['frozen'][k]['f1_100ms']-by['frozen'][k]['null_f1_100ms'])
                     for k in keys]
                b['paired_lock_gain'] = dict(boot_mean(d), positive=int(np.sum(np.array(d) > 0)))
                b['paired_f1_gain'] = boot_mean([table[k]['f1_100ms']-by['frozen'][k]['f1_100ms'] for k in keys])
                if rs[0].get('shift'):
                    # Does the dance follow the shifted music? Raw F1 against the delayed beat track, final minus Frozen.
                    b['paired_f1_vs_delayed_gain'] = boot_mean([table[k]['f1_100ms_vs_delayed_beats'] -
                                                                by['frozen'][k]['f1_100ms_vs_delayed_beats'] for k in keys])
            block[actor] = b
        blocks[name] = block
    return blocks, raw


def run_summary(folder, meta, spec):
    log = read(folder/'training.json')
    size = spec['group_size']
    rounds = len(log)
    conditions = [tuple(c) for c in meta['conditions']]
    curve = []
    for rec in log:
        rows = rec['rollouts']
        f1 = col(rows, 'f1_100ms')
        lk = lock(rows)
        last = rec['updates'][-1]
        curve.append(dict(round=rec['round'], rollouts=len(rows), f1_100ms=float(f1.mean()),
                          null_f1_100ms=float(col(rows, 'null_f1_100ms').mean()), beat_lock=float(lk.mean()),
                          beat_lock_se=float(lk.std(ddof=1)/np.sqrt(len(lk))), f1_sd=float(f1.std(ddof=1)),
                          best_of_8_minus_mean_f1=float((f1.reshape(-1, size).max(1)-f1.reshape(-1, size).mean(1)).mean()),
                          mean_return=float(np.mean(rec['returns'])), best_minus_mean_return=rec['best_minus_mean'],
                          rms_jerk=rec['rms_jerk'], stationary_fraction=float(col(rows, 'stationary_fraction').mean()),
                          events_per_s=float(np.mean([len(r['motion_events']) for r in rows])/20.0),
                          adam_steps=rec['adam_steps'], early_stop=rec['early_stop'],
                          forward_kl_per_token=last['forward_kl'], seconds=rec['seconds']['total']))
    blocks, raw = eval_blocks(folder)
    first = log[0]['rollouts']                               # sampled before any update: the frozen policy
    frozen_eval = list(raw.get('train', {}).get('frozen', {}).values())
    frozen = list(first)+frozen_eval
    late = [r for rec in log[-LATE:] for r in rec['rollouts']]
    at24 = [r for rec in log[18:24] for r in rec['rollouts']] if rounds >= 24 else late
    ret = np.array([c['mean_return'] for c in curve])
    slope = float(np.polyfit(np.arange(rounds, dtype=float), ret, 1)[0]) if rounds > 1 else 0.0
    headroom = curve[0]['best_minus_mean_return']
    out = dict(arm=meta['arm'], seed=meta['seed'], conditions=[list(c) for c in conditions], contexts=len(conditions),
               rounds=rounds, rollouts=sum(c['rollouts'] for c in curve),
               rollouts_per_context=sum(c['rollouts'] for c in curve)/len(conditions),
               complete=(folder/'complete.json').exists(), evaluated=bool(blocks), role=meta.get('role', 'primary'),
               frozen=dict(beat_lock=boot_mean(lock(frozen)), f1_100ms=float(col(frozen, 'f1_100ms').mean()),
                           null_f1_100ms=float(col(frozen, 'null_f1_100ms').mean()), f1_sd=float(col(frozen, 'f1_100ms').std(ddof=1)),
                           best_of_8_minus_mean_f1=curve[0]['best_of_8_minus_mean_f1'], rms_jerk=curve[0]['rms_jerk'],
                           events_per_s=curve[0]['events_per_s']),
               late=dict(rounds=[log[-LATE]['round'], log[-1]['round']], beat_lock=boot_mean(lock(late)),
                         f1_100ms=float(col(late, 'f1_100ms').mean()), null_f1_100ms=float(col(late, 'null_f1_100ms').mean()),
                         rms_jerk=float(np.mean([c['rms_jerk'] for c in curve[-LATE:]])),
                         stationary_fraction=float(np.mean([c['stationary_fraction'] for c in curve[-LATE:]])),
                         events_per_s=float(np.mean([c['events_per_s'] for c in curve[-LATE:]]))),
               gain=dict(beat_lock=boot_diff(lock(late), lock(frozen)), f1_100ms=boot_diff(col(late, 'f1_100ms'), col(frozen, 'f1_100ms')),
                         null_f1_100ms=boot_diff(col(late, 'null_f1_100ms'), col(frozen, 'null_f1_100ms'))),
               gain_at_24=dict(beat_lock=boot_diff(lock(at24), lock(frozen)), f1_100ms=boot_diff(col(at24, 'f1_100ms'), col(frozen, 'f1_100ms'))),
               training_return=dict(first=float(ret[0]), late=float(ret[-LATE:].mean()), late_gain=float(ret[-LATE:].mean()-ret[0]),
                                    slope_gain=slope*(rounds-1), best_of_8_headroom_round1=headroom,
                                    share_of_best_of_8=float(ret[-LATE:].mean()-ret[0])/headroom,
                                    share_of_best_of_8_slope=slope*(rounds-1)/headroom),
               seconds_total=float(sum(c['seconds'] for c in curve)), curve=curve, eval=blocks)
    out['share_of_best_of_8_f1'] = out['gain']['f1_100ms']['mean']/curve[0]['best_of_8_minus_mean_f1']
    if len(conditions) > 1 and 'song' in first[0]:
        per = {}
        for song, start in conditions:
            a = [r for r in late if (r['song'], r['start']) == (song, start)]
            b = [r for r in frozen if (r['song'], r['start']) == (song, start)]
            per['%s:%d' % (song, start)] = boot_diff(lock(a), lock(b))
        out['gain_by_condition'] = per
    return out


def verdict(run, threshold=0.05):
    """Decision rule of configs/overfit_control.json: last quarter of rounds vs the frozen CRN evaluation."""
    frozen = run['eval'].get('train', {}).get('frozen')
    if not frozen:
        return dict(call='pending', reason='no frozen CRN evaluation yet')
    a, b = run['late']['beat_lock'], frozen['beat_lock']
    d = a['mean']-b['mean']
    se = np.hypot((a['hi']-a['lo'])/3.92, (b['hi']-b['lo'])/3.92)
    gain = dict(mean=d, lo=d-1.96*se, hi=d+1.96*se)
    final = run['eval']['train'].get('final', {}).get('paired_lock_gain')
    agrees = final is not None and np.sign(final['mean']) == np.sign(d)
    call = 'locks' if (d >= threshold and gain['lo'] > 0 and agrees) else 'does not lock' if gain['hi'] < threshold else 'inconclusive'
    return dict(call=call, gain=gain, threshold=threshold, crn_final_agrees=bool(agrees), crn_final=final)


def figure(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False,
                         'savefig.dpi': 200})
    runs = summary['runs']
    seed = summary['protocol']['seed']
    single = {n: r for n, r in runs.items() if r['contexts'] == 1 and r['rounds'] == 24 and r['seed'] == seed}
    dose = summary.get('dose', {})
    panels = 3 if dose else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.9*panels+0.4, 3.9),
                             gridspec_kw=dict(width_ratios=[1.2, 1, 1][:panels], wspace=0.48))
    ax, bx = axes[0], axes[1]
    # (a) the primary condition: F1 per round before the update, with the phase null of the same rollouts.
    primary = [n for n in ('study2', 'loose') if n in runs]
    ref = runs[primary[0]] if primary else None
    for name in primary:
        color, label = STYLE[name]
        shown = runs.get(name+'_long36', runs[name])
        if len(shown['curve']) < len(runs[name]['curve']):
            shown = runs[name]
        r = np.array([c['round'] for c in shown['curve']])
        f1 = np.array([c['f1_100ms'] for c in shown['curve']])
        se = np.array([c['f1_sd']/np.sqrt(c['rollouts']) for c in shown['curve']])
        ax.fill_between(r, f1-1.96*se, f1+1.96*se, color=color, alpha=0.15, lw=0)
        ax.plot(r, f1, color=color, lw=2, marker='o', ms=3, label='PPO, '+label)
        ax.plot(r, [c['null_f1_100ms'] for c in shown['curve']], color=color, lw=1.2, ls=':')
    if ref:
        base, head = ref['frozen']['f1_100ms'], ref['frozen']['best_of_8_minus_mean_f1']
        ax.axhline(base+head, color=GREY, lw=1.2, ls='--')
        ax.axhline(base, color=GREY, lw=1.0)
        ax.annotate('best of 8\nfrozen rollouts', (1.0, base+head), xycoords=ax.get_yaxis_transform(), xytext=(4, 0),
                    textcoords='offset points', color='#5f646b', fontsize=7.5, va='center')
        ax.annotate('frozen', (1.0, base), xycoords=ax.get_yaxis_transform(), xytext=(4, 0), textcoords='offset points',
                    color='#5f646b', fontsize=7.5, va='center')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK, lw=1.2, ls=':'))
    labels.append('phase null of the same rollouts')
    ax.legend(handles, labels, loc='center right', bbox_to_anchor=(1.0, 0.60), fontsize=8)
    ax.set_xlabel('PPO round (64 fresh rollouts, all on one song and start)')
    ax.set_ylabel('beat F1@100 before the update')
    ax.set_title('(a) All rollouts on one context: PPO locks', loc='left', fontsize=10, fontweight='bold')
    # (b) transfer of the final actor: paired beat-lock gain over Frozen under common random numbers.
    conds = [('train', 'training\ncontext'), ('delay', 'same music\n+250 ms'), ('other_start', 'other start,\nsame song'),
             ('heldout', '8 held-out\nsongs')]
    for k, (arm, (color, label)) in enumerate(STYLE.items()):
        group = [r for r in single.values() if r['arm'] == arm]
        for i, (cond, _) in enumerate(conds):
            vals = [r['eval'][cond]['final']['paired_lock_gain'] for r in group
                    if 'paired_lock_gain' in r['eval'].get(cond, {}).get('final', {})]
            if not vals:
                continue
            x0 = i+(k-0.5)*0.36
            xs = x0+np.linspace(-0.11, 0.11, len(vals)) if len(vals) > 1 else np.array([x0])
            for x, v in zip(xs, vals):
                bx.plot([x, x], [v['lo'], v['hi']], color=color, lw=1, alpha=0.55)
                bx.plot(x, v['mean'], 'o', color=color, ms=4.5, mfc='white', mew=1.3)
            m = float(np.mean([v['mean'] for v in vals]))
            bx.plot([x0-0.15, x0+0.15], [m, m], color=color, lw=2.2, label=label if i == 0 else None)
    bx.axhline(0, color=INK, lw=0.8)
    bx.set_xticks(range(len(conds)))
    bx.set_xticklabels([c[1] for c in conds], fontsize=8)
    bx.set_xlim(-0.55, len(conds)-0.45)
    bx.set_ylabel('final actor minus Frozen, F1 minus phase null')
    bx.set_title('(b) ...and only to that context', loc='left', fontsize=10, fontweight='bold')
    bx.legend(loc='upper right', fontsize=8, title='one dot per song (4 songs); bar = mean', title_fontsize=7.5)
    # (c) dose-response in study2's own unit (training-return gain over the round-1 best-of-8 headroom), so that
    #     study2 itself, 76 contexts at about 20 rollouts each, can sit on the same axis.
    if dose:
        cx = axes[2]
        ticks = set()
        spread = summary['study2_spread']
        for arm, (color, label) in STYLE.items():
            v = dose.get(arm, {})
            pts = sorted(v.get('run_mean', [])+([v['single_mean']] if 'single_mean' in v else []), key=lambda p: p['rollouts_per_context'])
            if not pts:
                continue
            xs = [p['rollouts_per_context'] for p in pts]
            ticks.update(xs)
            for y in v.get('single_mean', {}).get('return_shares', []):
                cx.plot(1536, y, 'o', color=color, ms=3, alpha=0.35, mew=0)
            cx.plot(xs, [p['return_share'] for p in pts], color=color, lw=2, marker='o', ms=5, label=label)
            if arm == 'study2':
                cx.plot([spread['rollouts_per_context'], xs[0]], [spread['share_of_best_of_8'], pts[0]['return_share']], color=color,
                        lw=1.6, ls='--')
                cx.plot(spread['rollouts_per_context'], spread['share_of_best_of_8'], 's', color=color, ms=6.5)
                cx.annotate('study2 itself:\n76 songs, %.2f' % spread['share_of_best_of_8'],
                            (spread['rollouts_per_context'], spread['share_of_best_of_8']), xytext=(9, -2), textcoords='offset points',
                            color=color, fontsize=7.5, va='center')
        cx.axhline(1, color=GREY, lw=1.0, ls='--')
        cx.annotate('= best of 8', (0.0, 1), xycoords=cx.get_yaxis_transform(), xytext=(4, 3), textcoords='offset points',
                    color='#5f646b', fontsize=7.5, ha='left')
        cx.set_xscale('log', base=2)
        cx.set_yscale('log')
        ticks = sorted(ticks | {round(spread['rollouts_per_context'])})
        cx.set_xticks(ticks)
        cx.set_xticklabels(['%d' % t for t in ticks])
        cx.set_yticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4])
        cx.set_yticklabels(['0.05', '0.1', '0.25', '0.5', '1', '2', '4'])
        cx.minorticks_off()
        cx.set_xlim(spread['rollouts_per_context']*0.72, max(ticks)*1.4)
        cx.set_ylim(0.04, 30)
        cx.set_xlabel('rollouts per song (1,536 shared by 76, 8, 4, 2 or 1 songs)')
        cx.set_ylabel('training-return gain / best-of-8 headroom')
        cx.set_title('(c) Sharing rollouts across songs', loc='left', fontsize=10, fontweight='bold')
        cx.legend(loc='upper left', fontsize=8, title='mean over the run\'s songs; dots: single-song runs', title_fontsize=7.5)
    fig.savefig(path.with_suffix('.png'), bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def dose_response(runs, spec):
    """Within-song dose-response: the gain of one context when it receives all, 1/2, 1/4 or 1/8 of the rollouts."""
    out = {}
    for arm in spec['arms']:
        by = {}
        for name, r in runs.items():
            if r['arm'] != arm or r['rounds'] != 24 or r['seed'] != spec['seed']:
                continue
            if r['contexts'] == 1:
                by.setdefault('%s:%d' % tuple(r['conditions'][0]), {})[r['rollouts_per_context']] = r['gain']['beat_lock']['mean']
            else:
                for key, g in r.get('gain_by_condition', {}).items():
                    by.setdefault(key, {})[r['rollouts_per_context']] = g['mean']
        doses = sorted({d for v in by.values() for d in v})
        if len(doses) < 2:
            continue
        full = [k for k, v in by.items() if all(d in v for d in doses)]        # contexts present at every dose
        out[arm] = dict(by_context={k: [dict(rollouts_per_context=d, gain=v[d]) for d in sorted(v)] for k, v in by.items()},
                        contexts_at_every_dose=full,
                        mean=[dict(rollouts_per_context=d, gain=float(np.mean([by[k][d] for k in full])), contexts=len(full))
                              for d in doses] if full else [],
                        run_mean=[dict(rollouts_per_context=r['rollouts_per_context'], contexts=r['contexts'], run=n,
                                       gain=r['gain']['beat_lock']['mean'], lo=r['gain']['beat_lock']['lo'], hi=r['gain']['beat_lock']['hi'],
                                       contexts_positive=int(sum(g['lo'] > 0 for g in r['gain_by_condition'].values())),
                                       return_gain=r['training_return']['late_gain'],
                                       return_share=r['training_return']['share_of_best_of_8'],
                                       total_gain=r['contexts']*r['gain']['beat_lock']['mean'])
                                  for n, r in runs.items() if r['arm'] == arm and r['contexts'] > 1 and r['rounds'] == 24])
        ones = [r for r in runs.values() if r['arm'] == arm and r['contexts'] == 1 and r['rounds'] == 24 and r['seed'] == spec['seed']]
        singles = [r['gain']['beat_lock']['mean'] for r in ones]
        if singles:
            shares = [r['training_return']['share_of_best_of_8'] for r in ones]
            out[arm]['single_mean'] = dict(rollouts_per_context=1536.0, contexts=1, runs=len(singles), gain=float(np.mean(singles)),
                                           lo=float(np.min(singles)), hi=float(np.max(singles)), total_gain=float(np.mean(singles)),
                                           return_gain=float(np.mean([r['training_return']['late_gain'] for r in ones])),
                                           return_share=float(np.mean(shares)), return_shares=shares)

    return out


def tables(summary):
    """Markdown tables for REPORT.md, generated so the report cannot drift from summary.json."""
    runs = summary['runs']

    def s(v, d=3):
        return '-' if v is None else '%+.*f' % (d, v)

    def pg(r, cond):
        v = r['eval'].get(cond, {}).get('final', {}).get('paired_lock_gain')
        return '-' if not v else '%+.3f [%+.3f, %+.3f]' % (v['mean'], v['lo'], v['hi'])

    def ev(r, cond, field, fmt='%.3f'):
        v = r['eval'].get(cond, {}).get('final', {}).get(field)
        return '-' if v is None else fmt % v
    out = ['## Table 1. Training runs (on-policy rollouts sampled before each update)', '',
           '| run | settings | contexts | rollouts per context | rounds | frozen F1 | F1, last 6 rounds | phase null, last 6 | '
           'beat-lock gain [95% CI] | gain / best-of-8 gap | RMS jerk, frozen to late | events/s, frozen to late |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, r in runs.items():
        g = r['gain']['beat_lock']
        out.append('| `%s` | %s | %d | %d | %d | %.3f | %.3f | %.3f | %+.3f [%+.3f, %+.3f] | %.1fx | %.0f to %.0f | %.2f to %.2f |' % (
            n, r['arm'], r['contexts'], r['rollouts_per_context'], r['rounds'], r['frozen']['f1_100ms'], r['late']['f1_100ms'],
            r['late']['null_f1_100ms'], g['mean'], g['lo'], g['hi'], r['share_of_best_of_8_f1'], r['frozen']['rms_jerk'],
            r['late']['rms_jerk'], r['frozen']['events_per_s'], r['late']['events_per_s']))
    out += ['', '## Table 2. Final actor against Frozen under common random numbers (64 draws per condition)', '',
            'Paired difference in F1@100 minus phase null, final actor minus Frozen on the same noise, with 95% bootstrap interval.', '',
            '| run | training context(s) | same music +250 ms | other start, same song(s) | 8 held-out songs | F1 on training context | '
            'F1 under delay: original / delayed beats | raw F1 against delayed beats, final minus Frozen | draw agreement on training context (Frozen about 0.22) | KL from Frozen, nats per sequence |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for n, r in runs.items():
        if not r['eval'].get('train', {}).get('final'):
            continue
        vd = r['eval'].get('delay', {}).get('final', {}).get('paired_f1_vs_delayed_gain')
        out.append('| `%s` | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s |' % (
            n, pg(r, 'train'), pg(r, 'delay'), pg(r, 'other_start'), pg(r, 'heldout'), ev(r, 'train', 'f1_100ms'),
            ev(r, 'delay', 'f1_100ms'), ev(r, 'delay', 'f1_100ms_vs_delayed_beats'),
            '-' if not vd else '%+.3f [%+.3f, %+.3f]' % (vd['mean'], vd['lo'], vd['hi']), ev(r, 'train', 'draw_agreement', '%.2f'),
            ev(r, 'train', 'kl_seq', '%.1f')))
    if summary['dose']:
        doses = sorted({p['rollouts_per_context'] for v in summary['dose'].values() for c in v['by_context'].values() for p in c})
        out += ['', '## Table 3. Dose-response within song: beat-lock gain at rounds 19-24 by rollouts given to that context', '',
                '| settings | song:start | '+' | '.join('%d' % d for d in doses)+' |', '|---|---|'+'---|'*len(doses)]
        for arm, v in summary['dose'].items():
            for key, series in v['by_context'].items():
                at = {p['rollouts_per_context']: p['gain'] for p in series}
                out.append('| %s | %s | ' % (arm, key)+' | '.join(s(at.get(d)) for d in doses)+' |')
            at = {p['rollouts_per_context']: p['gain'] for p in v['run_mean']+([v['single_mean']] if 'single_mean' in v else [])}
            out.append('| %s | **mean over the songs of the run(s)** | ' % arm+' | '.join('**%s**' % s(at.get(d)) for d in doses)+' |')
            at = {p['rollouts_per_context']: p['total_gain'] for p in v['run_mean']+([v['single_mean']] if 'single_mean' in v else [])}
            out.append('| %s | songs x mean gain | ' % arm+' | '.join('%s' % s(at.get(d), 2) for d in doses)+' |')
            at = {p['rollouts_per_context']: p['return_gain'] for p in v['run_mean']+([v['single_mean']] if 'single_mean' in v else [])}
            out.append('| %s | training-return gain, mean over songs | ' % arm+' | '.join('%s' % s(at.get(d)) for d in doses)+' |')
            at = {p['rollouts_per_context']: p['return_share'] for p in v['run_mean']+([v['single_mean']] if 'single_mean' in v else [])}
            out.append('| %s | return gain / best-of-8 headroom | ' % arm+' | '.join('-' if at.get(d) is None else '%.2f' % at[d] for d in doses)+' |')
    return '\n'.join(out)+'\n'


def headline(summary, out):
    """The flat set of statistics the poster, paper and Q&A sheet may cite (scripts/final_data.py reads this block)."""
    runs, h = summary['runs'], {}
    h['rollouts_per_round'] = summary['protocol']['group_size']*summary['protocol']['groups_per_round']
    h['spread.rollouts_per_context'] = summary['study2_spread']['rollouts_per_context']

    def paired(run, cond, field='mean'):
        return run['eval'].get(cond, {}).get('final', {}).get('paired_lock_gain', {}).get(field)
    for arm in summary['settings']:
        r = runs.get(arm)
        if not r:
            continue
        h['rounds'], h['rollouts_per_context'] = r['rounds'], r['rollouts_per_context']
        h['primary.frozen_f1'], h['primary.frozen_null'] = r['frozen']['f1_100ms'], r['frozen']['null_f1_100ms']
        h['primary.best_of_8_f1'] = r['frozen']['f1_100ms']+r['frozen']['best_of_8_minus_mean_f1']
        g = r['gain']['beat_lock']
        h.update({f'{arm}.late_f1': r['late']['f1_100ms'], f'{arm}.late_null': r['late']['null_f1_100ms'],
                  f'{arm}.gain': g['mean'], f'{arm}.gain_lo': g['lo'], f'{arm}.gain_hi': g['hi'],
                  f'{arm}.f1_gain': r['gain']['f1_100ms']['mean'], f'{arm}.verdict': r['verdict']['call'],
                  f'{arm}.frozen_jerk': r['frozen']['rms_jerk'], f'{arm}.late_jerk': r['late']['rms_jerk']})
        for cond, short in (('train', 'crn'), ('delay', 'delay'), ('other_start', 'other'), ('heldout', 'heldout')):
            final = r['eval'].get(cond, {}).get('final')
            if final and 'paired_lock_gain' in final:
                h[f'{arm}.{short}_f1'] = final['f1_100ms']
                h[f'{arm}.{short}_gain'] = final['paired_lock_gain']['mean']
                h[f'{arm}.{short}_gain_lo'], h[f'{arm}.{short}_gain_hi'] = final['paired_lock_gain']['lo'], final['paired_lock_gain']['hi']
                h[f'{arm}.{short}_kl_seq'] = final['kl_seq']
                h[f'{arm}.{short}_agreement'] = final['draw_agreement']
                h[f'{arm}.{short}_distinct'] = final['distinct_event_lists']
                h[f'frozen.{short}_agreement'] = r['eval'][cond]['frozen']['draw_agreement']
                if cond == 'delay':
                    h[f'{arm}.delay_f1_vs_delayed'] = final['f1_100ms_vs_delayed_beats']
        pool = summary['single_context_pooled'].get(arm)
        if pool:
            h.update({f'{arm}.songs': pool['runs'], f'{arm}.songs_positive': pool['runs_positive'],
                      f'{arm}.songs_over_threshold': pool['runs_over_threshold'], f'{arm}.songs_gain_mean': pool['gain_mean'],
                      f'{arm}.songs_gain_min': pool['gain_min'], f'{arm}.songs_gain_max': pool['gain_max'],
                      f'{arm}.songs_evaluated': pool['evaluated_runs']})
            for field, short in (('train_crn_gain_mean', 'songs_crn_gain'), ('delay_gain_mean', 'songs_delay_gain'),
                                 ('other_start_gain_mean', 'songs_other_gain'), ('heldout_gain_mean', 'songs_heldout_gain'),
                                 ('heldout_gain_max', 'songs_heldout_gain_max'), ('other_start_gain_max', 'songs_other_gain_max')):
                if pool[field] is not None:
                    h[f'{arm}.{short}'] = pool[field]
        seed2 = next((x for x in runs.values() if x['arm'] == arm and x['contexts'] == 1 and x['seed'] != r['seed'] and x['rounds'] == 24), None)
        if seed2:
            h[f'{arm}.seed2_gain'], h[f'{arm}.seed2_late_f1'] = seed2['gain']['beat_lock']['mean'], seed2['late']['f1_100ms']
        longer = runs.get(arm+'_long36')
        if longer and longer['rounds'] > r['rounds']:
            h[f'{arm}.long_rounds'], h[f'{arm}.long_late_f1'] = longer['rounds'], longer['late']['f1_100ms']
            h[f'{arm}.long_gain'] = longer['gain']['beat_lock']['mean']
            if paired(longer, 'heldout') is not None:
                h[f'{arm}.long_heldout_gain'], h[f'{arm}.long_delay_gain'] = paired(longer, 'heldout'), paired(longer, 'delay')
        for point in summary['dose'].get(arm, {}).get('mean', []):
            h[f'{arm}.dose%d' % point['rollouts_per_context']] = point['gain']
        v = summary['dose'].get(arm, {})
        for point in summary['dose'].get(arm, {}).get('run_mean', []):
            h[f'{arm}.k%d_gain' % point['contexts']] = point['gain']
            h[f'{arm}.k%d_contexts_positive' % point['contexts']] = point['contexts_positive']
            h[f'{arm}.k%d_return_gain' % point['contexts']] = point['return_gain']
            h[f'{arm}.k%d_return_share' % point['contexts']] = point['return_share']
        if 'single_mean' in v:
            h[f'{arm}.k1_return_gain'], h[f'{arm}.k1_return_share'] = v['single_mean']['return_gain'], v['single_mean']['return_share']
            k = runs[point['run']]
            if paired(k, 'heldout') is not None:
                h[f'{arm}.k%d_heldout_gain' % point['contexts']] = paired(k, 'heldout')
    billing = out/'billing.json'
    if billing.exists():
        b = read(billing)
        h['cost_usd'], h['runs_billed'] = float(b['all_resources_usd']), b['runs']
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, default=ROOT/'runs/overfit_control')
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    spec = read(SPEC)
    plan = {a: dict(arm=a, conditions=[spec['condition']], seed=spec['seed'], role='primary') for a in spec['arms']}
    plan.update(spec.get('jobs', {}))
    summary = dict(protocol=dict(primary_condition=spec['condition'], seed=spec['seed'], group_size=spec['group_size'],
                                 groups_per_round=spec['groups_per_round'], late_window_rounds=LATE,
                                 phase_null_shifts=spec['phase_null_shifts'], decision_rule=spec['decision_rule'],
                                 frozen_baseline='round-1 rollouts (sampled before any update) pooled with the frozen CRN evaluation on the training condition'),
                   settings=spec['arms'], runs={})
    for name, meta in plan.items():
        folder = args.runs/name
        if (folder/'training.json').exists():
            run = run_summary(folder, meta, spec)
            if meta.get('role', 'primary') == 'primary':
                run['verdict'] = verdict(run)
            summary['runs'][name] = run
    spread = read(ROOT/'reports/rl_vs_search/summary.json')['ppo_in_sample']
    summary['study2_spread'] = dict(rollouts_per_context=spread['trajectories_per_condition'], return_gain=spread['gain'],
                                    best_of_8_headroom=spread['best_of_8_headroom'], share_of_best_of_8=spread['share_of_headroom'])
    # Pooled contrasts over the single-context runs of each setting (one value per run).
    pooled = {}
    for arm in spec['arms']:
        single = [r for r in summary['runs'].values()
                  if r['arm'] == arm and r['contexts'] == 1 and r['rounds'] == 24 and r['seed'] == spec['seed']]
        if single:
            g = [r['gain']['beat_lock']['mean'] for r in single]
            def paired(cond):
                return [r['eval'][cond]['final']['paired_lock_gain']['mean'] for r in single
                        if 'paired_lock_gain' in r['eval'].get(cond, {}).get('final', {})]
            held, other, delay, train = paired('heldout'), paired('other_start'), paired('delay'), paired('train')
            pooled[arm] = dict(runs=len(single), gain_mean=float(np.mean(g)), gain_min=float(np.min(g)), gain_max=float(np.max(g)),
                               runs_positive=int(np.sum([r['gain']['beat_lock']['lo'] > 0 for r in single])),
                               runs_over_threshold=int(np.sum([r['gain']['beat_lock']['mean'] >= 0.05 and r['gain']['beat_lock']['lo'] > 0
                                                               for r in single])),
                               share_of_best_of_8_f1=float(np.mean([r['share_of_best_of_8_f1'] for r in single])),
                               share_of_best_of_8_return=float(np.mean([r['training_return']['share_of_best_of_8'] for r in single])),
                               evaluated_runs=len(held),
                               train_crn_gain_mean=float(np.mean(train)) if train else None,
                               delay_gain_mean=float(np.mean(delay)) if delay else None,
                               heldout_gain_mean=float(np.mean(held)) if held else None,
                               heldout_gain_max=float(np.max(held)) if held else None,
                               other_start_gain_mean=float(np.mean(other)) if other else None,
                               other_start_gain_max=float(np.max(other)) if other else None)
    summary['single_context_pooled'] = pooled
    # Same context, same seed, same rollout budget: how much more the unanchored settings extract.
    by = {}
    for r in summary['runs'].values():
        if r['contexts'] == 1 and r['rounds'] == 24 and r['seed'] == spec['seed']:
            by.setdefault('%s:%d' % tuple(r['conditions'][0]), {})[r['arm']] = r['gain']['beat_lock']['mean']
    summary['loose_over_study2_gain'] = {k: v['loose']/v['study2'] for k, v in by.items() if len(v) == 2}
    summary['dose'] = dose_response(summary['runs'], spec)
    full = next((v['contexts_at_every_dose'] for v in summary['dose'].values()), [])
    summary['dose_note'] = '%d songs at every dose' % len(full)
    summary['headline'] = headline(summary, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (args.out/'tables.md').write_text(tables(summary))
    # The flat block on its own: the only file of this study that scripts/final_data.py registers as a source.
    (args.out/'headline.json').write_text(json.dumps(summary['headline'], indent=1, sort_keys=True)+'\n')

    def fmt(v):
        return '' if v is None else '%.5f' % v if isinstance(v, float) else v
    with (args.out/'learning_curve.csv').open('w', newline='') as fh:
        cols = ['run']+list(next(iter(summary['runs'].values()))['curve'][0])
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, run in summary['runs'].items():
            for c in run['curve']:
                w.writerow({'run': name, **{k: fmt(v) for k, v in c.items()}})
    with (args.out/'runs.csv').open('w', newline='') as fh:
        cols = ['run', 'arm', 'role', 'seed', 'contexts', 'rounds', 'rollouts_per_context', 'frozen_f1', 'frozen_null', 'frozen_lock',
                'late_f1', 'late_null', 'late_lock', 'lock_gain', 'lock_gain_lo', 'lock_gain_hi', 'lock_gain_at_24',
                'share_of_best_of_8_f1', 'share_of_best_of_8_return', 'late_rms_jerk', 'frozen_rms_jerk', 'late_events_per_s',
                'frozen_events_per_s', 'hours', 'complete', 'evaluated']
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, r in summary['runs'].items():
            w.writerow({k: fmt(v) for k, v in dict(
                run=name, arm=r['arm'], role=r['role'].split(':')[0], seed=r['seed'], contexts=r['contexts'], rounds=r['rounds'],
                rollouts_per_context=r['rollouts_per_context'], frozen_f1=r['frozen']['f1_100ms'], frozen_null=r['frozen']['null_f1_100ms'],
                frozen_lock=r['frozen']['beat_lock']['mean'], late_f1=r['late']['f1_100ms'], late_null=r['late']['null_f1_100ms'],
                late_lock=r['late']['beat_lock']['mean'], lock_gain=r['gain']['beat_lock']['mean'], lock_gain_lo=r['gain']['beat_lock']['lo'],
                lock_gain_hi=r['gain']['beat_lock']['hi'], lock_gain_at_24=r['gain_at_24']['beat_lock']['mean'],
                share_of_best_of_8_f1=r['share_of_best_of_8_f1'], share_of_best_of_8_return=r['training_return']['share_of_best_of_8'],
                late_rms_jerk=r['late']['rms_jerk'], frozen_rms_jerk=r['frozen']['rms_jerk'], late_events_per_s=r['late']['events_per_s'],
                frozen_events_per_s=r['frozen']['events_per_s'], hours=r['seconds_total']/3600, complete=r['complete'],
                evaluated=r['evaluated']).items()})
    with (args.out/'eval_contrasts.csv').open('w', newline='') as fh:
        cols = ['run', 'condition', 'actor', 'n', 'f1_100ms', 'null_f1_100ms', 'beat_lock', 'f1_100ms_vs_delayed_beats', 'kl_seq', 'draw_agreement',
                'distinct_event_lists', 'rms_jerk', 'events_per_s', 'paired_lock_gain', 'paired_lo', 'paired_hi', 'paired_positive']
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, run in summary['runs'].items():
            for cond, block in run['eval'].items():
                for actor, b in block.items():
                    pg = b.get('paired_lock_gain', {})
                    w.writerow({k: fmt(v) for k, v in dict(
                        run=name, condition=cond, actor=actor, n=b['n'], f1_100ms=b['f1_100ms'], null_f1_100ms=b['null_f1_100ms'],
                        beat_lock=b['beat_lock']['mean'], f1_100ms_vs_delayed_beats=b.get('f1_100ms_vs_delayed_beats'),
                        kl_seq=b['kl_seq'], draw_agreement=b['draw_agreement'], distinct_event_lists=b['distinct_event_lists'],
                        rms_jerk=b['rms_jerk'], events_per_s=b['events_per_s'], paired_lock_gain=pg.get('mean'),
                        paired_lo=pg.get('lo'), paired_hi=pg.get('hi'), paired_positive=pg.get('positive')).items()})
    figure(summary, args.out/'fig_overfit_control')
    print('%-15s %2s %3s %6s  %7s %7s  %-26s %6s %6s  %s' % ('run', 'K', 'rnd', 'n/ctx', 'frozen', 'late', 'lock gain [95%]', 'bo8 F1', 'jerk', 'eval: train / delay / other start / heldout'))
    for name, r in summary['runs'].items():
        g = r['gain']['beat_lock']
        ev = ' / '.join('%+.3f' % r['eval'][c]['final']['paired_lock_gain']['mean']
                        if 'paired_lock_gain' in r['eval'].get(c, {}).get('final', {}) else '  -  '
                        for c in ('train', 'delay', 'other_start', 'heldout'))
        print('%-15s %2d %3d %6d  %+.4f %+.4f  %+.4f [%+.4f, %+.4f] %5.0f%% %6.0f  %s%s' % (
              name, r['contexts'], r['rounds'], r['rollouts_per_context'], r['frozen']['beat_lock']['mean'], r['late']['beat_lock']['mean'],
              g['mean'], g['lo'], g['hi'], 100*r['share_of_best_of_8_f1'], r['late']['rms_jerk'], ev,
              '   -> '+r['verdict']['call'] if 'verdict' in r else ''))


if __name__ == '__main__':
    main()
