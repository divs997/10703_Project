"""Poster v3 visuals pv1-pv4 (final_deliverables/poster/poster_v3.tex). Derived from final_poster_figures.py; pv5 is reused from v2.

    python scripts/final_poster_figures_v3.py

Writes final_deliverables/figures/v3_pv*.png/.pdf only. Original docstring follows.


    python scripts/final_poster_figures.py            # all five
    python scripts/final_poster_figures.py pv2        # one

Each figure is drawn at its printed size on the 40 x 30 in poster, so font sizes here are the printed sizes
(nothing below 22 pt). Every plotted or annotated value comes from scripts.final_data.headline(); the only
literals are layout, colours and wording. Output: final_deliverables/figures/pv*.png and .pdf.

pv5 (the keyframe strip) reads rollout arrays under runs/ that are not in git, like Figure 6.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_figures as ff  # noqa: E402

plt, H = ff.plt, ff.H
INK, MUTED, RULE, WASH, OI, C = ff.INK, ff.MUTED, ff.RULE, ff.WASH, ff.OI, ff.C
BLUE, RED, SKY, GREEN, GREY = OI['blue'], OI['vermillion'], OI['sky'], OI['green'], OI['grey']
BLUE_WASH, RED_WASH = '#E8F1F8', '#FBEDE3'
FancyBboxPatch, Rectangle, Line2D = ff.FancyBboxPatch, ff.Rectangle, ff.Line2D
sig, num = ff.sig, ff.num

# CMU brand typeface (Open Sans) from static instances of the Google variable font shipped in poster/fonts/
import glob as _glob
from matplotlib import font_manager as _fm
for _p in sorted(_glob.glob(str(Path(__file__).resolve().parents[1] / 'final_deliverables/poster/fonts/OpenSans-*.ttf'))):
    _fm.fontManager.addfont(_p)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Open Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Open Sans', 'mathtext.it': 'Open Sans:italic',
                     'mathtext.bf': 'Open Sans:bold', 'mathtext.fallback': 'cm'})
CRIMSON = '#C41230'        # Carnegie Red

BASE = 25           # body size inside figures, in printed points
SMALL = 22


def save(fig, name):
    ff.FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(ff.FIGURES / f'v3_{name}.{suffix}', dpi=110 if suffix == 'png' else None, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'wrote {ff.FIGURES / ("v3_" + name)}.png / .pdf')


def card(ax, x, y, w, h, fc, ec, lw=3.0, r=2.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=1))


def node(ax, x, y, w, h, text, fc='white', ec=INK, color=INK, size=BASE, weight='bold', lw=2.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, fontweight=weight, color=color, zorder=4,
            linespacing=1.15)


def arrow(ax, start, end, color=INK, lw=3.0, rad=0.0, head=26, ls='-'):
    ax.add_patch(ff.FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=head, color=color, lw=lw, linestyle=ls,
                                    connectionstyle=f'arc3,rad={rad}', zorder=5, shrinkA=0, shrinkB=0))


# =================================================================================================================
# pv1: the reward, the objective, and two ways to solve it (policy gradient vs causal SMC)
# =================================================================================================================
def pv1_method():
    fig = plt.figure(figsize=(10.9, 11.85))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 109)
    ax.set_ylim(-4.5, 114.0)
    ax.axis('off')
    K, Hc = int(H['smc.K']), int(H['smc.H'])

    # ---- the reward: a beat timeline (the MDP table in poster_v3.tex sits right above) --------------------------
    y0 = 107.4
    beats = np.arange(10, 105, 15.5)
    for b in beats:
        ax.add_patch(Rectangle((b - 3.2, y0 - 5.2), 6.4, 10.4, fc='#E3E7EB', ec='none', zorder=1))
        ax.plot([b, b], [y0 - 5.2, y0 + 5.2], color=MUTED, lw=2.2, ls=(0, (3, 2)), zorder=2)
    ax.plot([2, 107], [y0, y0], color=INK, lw=2.0, zorder=2)
    events = [(beats[0] + 0.8, True), (beats[1] - 1.6, True), (beats[2] + 7.4, False), (beats[3] + 1.0, True),
              (beats[4] - 6.6, False), (beats[5] - 0.6, True), (beats[6] + 1.9, True)]
    for x, hit in events:
        ax.plot(x, y0, 'o', ms=25, mfc=GREEN if hit else 'white', mec=GREEN if hit else MUTED, mew=3.4, zorder=6)
    ly = 97.4
    ax.plot(3.5, ly, 's', ms=22, color='#D5DAE0')
    ax.text(7, ly, 'music beat ± 100 ms', fontsize=SMALL, va='center', color=INK)
    ax.plot(51, ly, 'o', ms=22, mfc=GREEN, mec=GREEN)
    ax.text(54.5, ly, 'motion beat: hit', fontsize=SMALL, va='center')
    ax.plot(87.5, ly, 'o', ms=22, mfc='white', mec=MUTED, mew=3.0)
    ax.text(91, ly, 'miss', fontsize=SMALL, va='center')
    ax.text(0, 91.8, '$\\mathbf{F1@100}$ (beat F1): motion beats matched one-to-one to music beats within ± 100 ms',
            fontsize=21, va='center', color=INK)
    ax.text(0, 87.4, f'$\\mathbf{{Chance}}$ ({H["frozen.aist.null"]:.3f} on AIST++): the same dance scored against time-shifted music beats',
            fontsize=21, va='center', color=INK)
    ax.text(0, 83.0, f'Pretrained $\\pi_0$ {H["frozen.aist.f1"]:.3f}   ·   human dancers {H["human_raw.aist.f1"]:.3f}   (AIST++ test)',
            fontsize=21, va='center', color=INK)
    ax.text(0, 77.6, 'Goal: maximize $R$ while staying close to $\\pi_0$.  Two solvers:', fontsize=26, fontweight='bold', va='center')

    # ---- A: train (policy gradient) -----------------------------------------------------------------------------
    top = 73.2
    card(ax, 0, top - 31.0, 109, 31.0, BLUE_WASH, BLUE)
    ax.text(3.5, top - 4.4, 'A', fontsize=40, fontweight='bold', color=BLUE, va='center')
    ax.text(10.5, top - 4.4, 'Train the policy', fontsize=28, fontweight='bold', color=BLUE, va='center')
    ny = top - 18.2
    node(ax, 3.5, ny, 17, 8, 'music', ec=MUTED)
    node(ax, 29, ny, 27, 8, 'policy $\\pi_\\theta$', ec=BLUE, color=BLUE)
    node(ax, 65, ny, 17, 8, 'dance', ec=MUTED)
    node(ax, 91, ny, 14, 8, 'R', ec=INK, fc='#FFF4D6')
    for x0, x1 in ((20.5, 29), (56, 65), (82, 91)):
        arrow(ax, (x0, ny + 4), (x1 - 0.4, ny + 4))
    arrow(ax, (98, ny + 8), (44, ny + 8.3), color=BLUE, rad=0.15, lw=3.4)
    ax.text(76, top - 3.6, 'policy gradient: update $\\theta$', fontsize=SMALL, color=BLUE, ha='center', va='center', fontweight='bold')
    ax.text(3.5, ny - 4.4, r'$\max_\theta\ \ \mathrm{E}_{x\sim\pi_\theta}[\,R(x)\,]\ -\ \beta\,\mathrm{KL}(\pi_0\,\|\,\pi_\theta)$',
            fontsize=26, va='center', color=BLUE)
    ax.text(105.5, ny - 4.4, 'forward-KL anchor', fontsize=SMALL - 1, color=INK, va='center', ha='right')
    ax.text(3.5, ny - 9.8, '6 methods: PPO, actor-critic (GAE), AWR, DPO, Expert Iteration, musicality RL', fontsize=SMALL - 1,
            color=INK, va='center')

    # ---- B: steer (causal SMC) ----------------------------------------------------------------------------------
    bt = top - 31.0 - 2.2                     # top edge of the B card
    bh = 41.5
    card(ax, 0, bt - bh, 109, bh, RED_WASH, RED)
    ax.text(3.5, bt - 4.4, 'B', fontsize=40, fontweight='bold', color=RED, va='center')
    ax.text(10.5, bt - 4.4, 'Steer the frozen policy: causal SMC', fontsize=28, fontweight='bold', color=RED, va='center')
    cy = bt - 17.6
    node(ax, 3.5, cy, 23, 10, 'frozen\npolicy $\\pi_0$', ec=MUTED, color=INK, size=23)
    rows = np.linspace(cy + 9.6, cy + 0.4, 8)
    x0, xa, xb, x1 = 30, 49, 68, 86
    dead_a, dead_b = {2: 1, 5: 4, 7: 6}, {0: 1, 3: 4, 6: 4}           # particle -> survivor it is replaced from
    for i, y in enumerate(rows):
        ax.plot([x0, xa], [y, y], color=RED, lw=3.0, solid_capstyle='round', zorder=3)
        if i in dead_a:
            ax.plot(xa, y, 'x', ms=14, mew=3.2, color=INK, zorder=6)
            ax.plot([xa, xa + 4.5], [rows[dead_a[i]], y], color=RED, lw=3.0, zorder=3)
            ax.plot([xa + 4.5, xb], [y, y], color=RED, lw=3.0, zorder=3)
        else:
            ax.plot([xa, xb], [y, y], color=RED, lw=3.0, zorder=3)
        if i in dead_b:
            ax.plot(xb, y, 'x', ms=14, mew=3.2, color=INK, zorder=6)
            ax.plot([xb, xb + 4.5], [rows[dead_b[i]], y], color=RED, lw=3.0, zorder=3)
            ax.plot([xb + 4.5, x1], [y, y], color=RED, lw=3.0, zorder=3)
        else:
            ax.plot([xb, x1], [y, y], color=RED, lw=3.0, zorder=3)
    mid = cy + 5.0
    arrow(ax, (26.5, mid), (29.6, mid))
    node(ax, 91, cy, 14, 10, 'R', ec=INK, fc='#FFF4D6')
    arrow(ax, (86.4, mid), (90.6, mid))
    ax.text(3.5, cy - 3.6, f'{K} particles. Every {Hc} tokens: reweight by $e^{{\\eta\\,\\Delta R}}$, resample (×) if ESS < K/2',
            fontsize=SMALL, va='center', color=INK)
    ax.text(3.5, cy - 8.4, r'targets  $\pi^*(x)\ \propto\ \pi_0(x)\,e^{\eta R(x)}$', fontsize=26, va='center', color=RED)
    ax.text(105.5, cy - 8.4, 'no weight updates', fontsize=SMALL, va='center', ha='right', color=INK)
    ax.text(3.5, cy - 12.6, r'the maximizer of $\mathrm{E}_{\pi}[R]-\frac{1}{\eta}\mathrm{KL}(\pi\,\|\,\pi_0)$ (reverse KL)',
            fontsize=SMALL, va='center', color=INK)
    ax.text(3.5, cy - 17.0, f'Our lookahead twist: a beat is final only {int(H["decoder.delay_frames"])} frames after it is',
            fontsize=SMALL, va='center', color=INK)
    ax.text(3.5, cy - 21.0, f'generated, so score each new chunk right away:  {sig(H["tts.look_vs_strict.aist"])} F1 (AIST++)',
            fontsize=SMALL, va='center', color=INK)
    save(fig, 'pv1_method')


# =================================================================================================================
# pv2: hero. Gain in beat F1 over the frozen model on unseen music
# =================================================================================================================
TRAINED = ('bc_only', 'awr_expanded', 'dpo_curated_demos', 'dpo_gated', 'ppo_causal_kl3')
STUDENTS = ('exit_sft_head', 'exit_sft_repr')


def trained_gains(panel):
    return [H[f'{p}.{panel}.f1.delta'] for p in TRAINED] + [H[f'{p}.{panel}.crn_delta'] for p in STUDENTS]


def pv2_hero():
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 11.3), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.815, bottom=0.15, wspace=0.07)
    facets = (('aist', 'AIST++', f'{int(H["tts.smc8.aist.n"])} unseen songs'),
              ('fd', 'FineDance', f'{int(H["tts.smc8.fd.n"])} tracks, unseen dataset'))
    for ax, (panel, name, what) in zip(axes, facets):
        gains = trained_gains(panel)
        jitter = np.linspace(-0.33, 0.33, len(gains))
        order = np.argsort(np.argsort(gains))
        ax.axhline(0, color=INK, lw=2.2, zorder=2)
        ax.plot(jitter[order], gains, 'o', ms=17, mfc=BLUE, mec='white', mew=2.0, zorder=5, clip_on=False)
        ax.text(0, max(gains) + 0.016, f'best {sig(max(gains))}' + ('*' if panel == 'fd' else ''), ha='center', va='bottom', fontsize=BASE, color=BLUE,
                fontweight='bold')
        for x, key, colour in ((1, 'bon8', SKY), (2, 'smc8', RED)):
            d = H[f'tts.{key}.{panel}.d_f1']
            ax.bar(x, d, width=0.7, color=colour, zorder=3)
            ax.plot([x, x], [H[f'tts.{key}.{panel}.d_f1_lo'], H[f'tts.{key}.{panel}.d_f1_hi']], color=INK, lw=3.0, zorder=4)
            big = key == 'smc8'
            ax.text(x, H[f'tts.{key}.{panel}.d_f1_hi'] + 0.008, sig(d), ha='center', va='bottom', fontsize=44 if big else 30,
                    fontweight='bold', color=colour if big else '#2B7BB0')
        wins, n = int(H[f'tts.smc8.{panel}.wins']), int(H[f'tts.smc8.{panel}.n'])
        ax.text(2, H[f'tts.smc8.{panel}.d_f1'] * 0.56, f'{wins}/{n}', ha='center', va='center', fontsize=36, fontweight='bold',
                color='white', zorder=6)
        ax.text(2, H[f'tts.smc8.{panel}.d_f1'] * 0.56 - 0.034, 'songs' if panel == 'aist' else 'tracks', ha='center', va='center',
                fontsize=BASE, fontweight='bold', color='white', zorder=6)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f'Trained\n({len(gains)} policies)', 'Best-of-8\nsamples', 'Steered\nSMC-8'], fontsize=27)
        for tick, colour in zip(ax.get_xticklabels(), (BLUE, '#2B7BB0', RED)):
            tick.set_color(colour)
            tick.set_fontweight('bold')
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(-0.03, 0.325)
        ax.yaxis.set_major_locator(ff.matplotlib.ticker.MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(ff.FuncFormatter(lambda v, _: '0' if abs(v) < 1e-9 else sig(v, 1)))
        ax.tick_params(axis='y', labelsize=BASE, length=0, pad=8)
        ax.tick_params(axis='x', length=0, pad=12)
        ax.grid(axis='y', lw=1.4, color=RULE, zorder=0)
        ax.set_axisbelow(True)
        for side in ('left', 'bottom'):
            ax.spines[side].set_visible(False)
        ax.text(0.5, 1.2, name, transform=ax.transAxes, ha='center', va='bottom', fontsize=36, fontweight='bold')
        ax.text(0.5, 1.125, what, transform=ax.transAxes, ha='center', va='bottom', fontsize=BASE, color=MUTED)
        ax.text(0.5, 1.035, f'beat F1  {H[f"tts.n1.{panel}.f1"]:.3f} to {H[f"tts.smc8.{panel}.f1"]:.3f}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=31, fontweight='bold', color=RED)
    axes[0].set_ylabel('Gain in beat F1 over the frozen policy', fontsize=27, labelpad=14)
    save(fig, 'pv2_hero')


# =================================================================================================================
# pv3: RL locks only on the music it trained on
# =================================================================================================================
def pv3_seen_unseen():
    fig, ax = plt.subplots(figsize=(10.9, 6.9))
    fig.subplots_adjust(left=0.165, right=0.995, top=0.80, bottom=0.25)
    bars = [
        (0.0, H['oc.study2.gain'], H['oc.study2.gain_lo'], H['oc.study2.gain_hi'], 'its\nexcerpt', 'seen'),
        (1.0, H['oc.study2.delay_gain'], H['oc.study2.delay_gain_lo'], H['oc.study2.delay_gain_hi'], 'same excerpt\n250 ms late', 'late'),
        (2.0, H['oc.study2.heldout_gain'], H['oc.study2.heldout_gain_lo'], H['oc.study2.heldout_gain_hi'], 'new\nsongs', 'new'),
        (3.75, H['exit_sft_head.seen.gain'], H['exit_sft_head.seen.gain_lo'], H['exit_sft_head.seen.gain_hi'],
         'training\nsongs', 'seen'),
        (4.75, H['exit_sft_head.aist.crn_gain'], H['exit_sft_head.aist.crn_gain_lo'], H['exit_sft_head.aist.crn_gain_hi'],
         'new\nsongs', 'new'),
    ]
    style = {'seen': dict(color=BLUE), 'late': dict(color='#9CC3E0', hatch='//', edgecolor=BLUE, linewidth=0),
             'new': dict(color=GREY)}
    ax.axhline(0, color=INK, lw=2.2, zorder=2)
    for x, v, lo, hi, label, kind in bars:
        ax.bar(x, v, width=0.78, zorder=3, **style[kind])
        ax.plot([x, x], [lo, hi], color=INK, lw=2.8, zorder=4)
        ax.text(x, max(hi, 0) + 0.007, sig(v), ha='center', va='bottom', fontsize=27 if kind == 'seen' else BASE,
                fontweight='bold', color=BLUE if kind == 'seen' else INK)
    ax.set_xticks([b[0] for b in bars])
    ax.set_xticklabels([b[4] for b in bars], fontsize=SMALL, linespacing=1.1)
    ax.tick_params(axis='x', length=0, pad=10)
    ax.tick_params(axis='y', labelsize=SMALL, length=0, pad=6)
    ax.set_xlim(-0.6, 5.35)
    ax.set_ylim(-0.055, 0.235)
    ax.yaxis.set_major_locator(ff.matplotlib.ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(ff.FuncFormatter(lambda v, _: '0' if abs(v) < 1e-9 else sig(v, 1)))
    ax.grid(axis='y', lw=1.4, color=RULE, zorder=0)
    ax.set_axisbelow(True)
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_ylabel('Beat F1 above chance', fontsize=BASE, labelpad=10)
    ax.text(1.0, 0.262, f'PPO on one song excerpt\n{int(H["oc.rollouts_per_context"]):,} rollouts', ha='center', va='bottom', fontsize=BASE,
            fontweight='bold', linespacing=1.15)
    ax.text(4.25, 0.262, 'Student distilled\nfrom the SMC teacher', ha='center', va='bottom', fontsize=BASE, fontweight='bold',
            linespacing=1.15)
    ax.plot([2.875, 2.875], [-0.05, 0.31], color=RULE, lw=2.0, clip_on=False, zorder=1)
    ax.text(1.35, 0.172, f'best of {int(H["oc.study2.songs_evaluated"])} songs\n(mean {sig(H["oc.study2.songs_gain_mean"])})',
            ha='left', va='center', fontsize=SMALL, color=BLUE, fontweight='bold', linespacing=1.15)
    save(fig, 'pv3_seen_unseen')


# =================================================================================================================
# pv4: what PPO keeps of the best-of-8 gain, by rollouts per song
# =================================================================================================================
def pv4_sample_cost():
    fig, ax = plt.subplots(figsize=(10.9, 5.7))
    fig.subplots_adjust(left=0.165, right=0.985, top=0.93, bottom=0.27)
    total = H['oc.rollouts_per_context']
    xs = [H['oc.spread.rollouts_per_context'], total / 8, total / 4, total / 2, total]
    ys = [100 * H['rlvs.ppo.share'], 100 * H['oc.study2.k8_return_share'], 100 * H['oc.study2.k4_return_share'],
          100 * H['oc.study2.k2_return_share'], 100 * H['oc.study2.k1_return_share']]
    ax.axhline(100, color=SKY, lw=3.0, ls=(0, (5, 3)), zorder=2)
    ax.plot(xs[:1], ys[:1], '-', color=BLUE, lw=4.5, zorder=3)
    ax.plot(xs[0:2], ys[0:2], '--', color=BLUE, lw=3.0, zorder=3, alpha=0.65)
    ax.plot(xs[1:], ys[1:], '-', color=BLUE, lw=4.5, zorder=3)
    ax.text(62, 36, 'not tested', fontsize=SMALL - 2, color=MUTED, style='italic', ha='center', va='center', rotation=0)
    ax.plot(xs, ys, 'o', ms=20, mfc=BLUE, mec='white', mew=2.2, zorder=4)
    ax.plot(8, 100, '*', ms=44, mfc=SKY, mec='white', mew=2.0, zorder=5)
    ax.text(10.6, 112, 'Best-of-8: 8 samples, any song', fontsize=SMALL, color='#2B7BB0', fontweight='bold', va='center')
    ax.text(xs[0] * 0.8, ys[0] + 14, f'our PPO\nruns: {ys[0]:.0f}%', fontsize=SMALL, color=BLUE, fontweight='bold', va='center',
            ha='right', linespacing=1.1)
    ax.text(xs[2], ys[2] - 17, f'{min(ys[1:4]):.0f}–{max(ys[1:4]):.0f}%', fontsize=SMALL, color=BLUE, fontweight='bold', ha='center', va='center')
    ax.set_xscale('log')
    ax.set_xlim(5.5, 2300)
    ax.set_ylim(-8, 128)
    ax.set_xticks([8, 20, 192, 1536])
    ax.set_xticklabels(['8', '20', '192', f'{int(total):,}'], fontsize=SMALL)
    ax.xaxis.set_minor_locator(ff.matplotlib.ticker.NullLocator())
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(['0%', '50%', '100%'], fontsize=SMALL)
    ax.tick_params(axis='both', length=0, pad=8)
    ax.grid(axis='y', lw=1.4, color=RULE, zorder=0)
    ax.set_axisbelow(True)
    for side in ('left',):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_linewidth(2.0)
    ax.set_xlabel('Rollouts per song excerpt during training', fontsize=BASE, labelpad=8)
    ax.set_ylabel('Share of Best-of-8\ngain PPO learns', fontsize=BASE, labelpad=10, linespacing=1.15)
    save(fig, 'pv4_sample_cost')


# =================================================================================================================
# pv5: keyframe strip. Same music, three generators
# =================================================================================================================
STRIP_NAMES = ('Frozen model', 'RL fine-tuned', 'Steered (SMC-8)')


def pv5_strip():
    meta, music, stop, tracks = ff._clip_tracks()
    fig = plt.figure(figsize=(25.6, 6.85))
    ax = fig.add_axes([0.0, 0.085, 1.0, 0.915])
    ax.axis('off')
    first = int(np.searchsorted(music, 8 + 120))     # same fixed rule as Figure 6: the first 9 beats after 2 s
    window = music[first:first + 9]
    t0, t1 = window[0] - 11, window[-1] + 11
    left = 47
    ax.set_xlim(t0 - left, t1 + 2)
    ax.set_ylim(-0.12, 3.12)
    span = max(float(np.percentile(np.abs(t['positions'][t0:t1, :, :2] - t['positions'][t0:t1, :1, :2]), 99.5)) for t in tracks)
    fig.canvas.draw()
    xpix = ax.get_window_extent().width / (ax.get_xlim()[1] - ax.get_xlim()[0])
    ypix = ax.get_window_extent().height / (ax.get_ylim()[1] - ax.get_ylim()[0])
    sy = 0.37 / span
    for beat in window:
        ax.add_patch(Rectangle((beat - 6, -0.06), 12, 3.12, fc='#E9ECEF', ec='none', zorder=0))
        ax.plot([beat, beat], [-0.06, 3.06], color=MUTED, lw=1.8, ls=(0, (3, 2)), zorder=1)
    for r, (track, name) in enumerate(zip(tracks, STRIP_NAMES)):
        base = 2.0 - r
        ax.plot([t0, t1], [base + 0.09, base + 0.09], color=RULE, lw=2.0, zorder=1)
        for beat in window:
            joints = track['positions'][beat]
            xy = (joints[:, :2] - joints[0, :2]) * sy
            cx, cy = beat, base + 0.58
            for a, b_ in ff.EDGES:
                ax.plot([cx + xy[a, 0] * ypix / xpix, cx + xy[b_, 0] * ypix / xpix], [cy + xy[a, 1], cy + xy[b_, 1]],
                        color=MUTED if r == 0 else track['colour'], lw=4.6, solid_capstyle='round', zorder=4)
            ax.plot(cx + xy[:, 0] * ypix / xpix, cy + xy[:, 1], 'o', ms=4.6, color=INK, zorder=5)
        for event in track['events']:
            if t0 <= event <= t1:
                hit = int(event) in track['hit_events']
                ax.plot(event, base + 0.09, marker='o', ms=24, mfc=GREEN if hit else 'white', mec=GREEN if hit else MUTED,
                        mew=3.4, zorder=6)
        hits = sum(int(bb) in track['hit_beats'] for bb in window)
        ax.text(t0 - left + 0.5, base + 0.66, name, fontsize=31, fontweight='bold', color=MUTED if r == 0 else track['colour'],
                va='center')
        ax.text(t0 - left + 0.5, base + 0.27, f'{hits} of {len(window)} beats hit', fontsize=27, color=INK, va='center')
    handles = [ff.Patch(fc='#DDE1E5', ec='none', label='music beat ± 100 ms'),
               Line2D([], [], marker='o', ls='', ms=20, mfc=GREEN, mec=GREEN, mew=3.0, label='motion beat on a music beat'),
               Line2D([], [], marker='o', ls='', ms=20, mfc='white', mec=MUTED, mew=3.0, label='motion beat off the beat')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.56, -0.012), ncol=3, fontsize=SMALL, columnspacing=2.4,
               handletextpad=0.5, frameon=False)
    fig.text(0.0, 0.03, 'One draw each, unseen FineDance track', fontsize=SMALL, color=MUTED, va='center')
    save(fig, 'pv5_strip')


FIGS = {'pv1': pv1_method, 'pv2': pv2_hero, 'pv3': pv3_seen_unseen, 'pv4': pv4_sample_cost}

if __name__ == '__main__':
    for key in sys.argv[1:] or list(FIGS):
        FIGS[key]()
