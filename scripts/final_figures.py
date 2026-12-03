"""Publication figures for the poster and the final paper, drawn only from verified artifacts under reports/.

    /Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 python scripts/final_figures.py            # all six
    /Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 python scripts/final_figures.py fig4       # one

Each figure is written as a 300-dpi PNG and a vector PDF to final_deliverables/figures/. Every plotted or
annotated value comes from `scripts.final_data` (CSV / JSON under reports/, plus the locked SMC config); the
only literals in this file are layout, colours and wording.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_data as fd  # noqa: E402

FIGURES = fd.OUT / 'figures'
H = fd.headline()

# ---- one visual theme: Okabe-Ito palette, Arial, light background -----------------------------------------------
INK = '#1A1A1A'
MUTED = '#5F6368'
RULE = '#D0D4D9'
WASH = '#F3F5F7'
OI = dict(orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442', blue='#0072B2',
          vermillion='#D55E00', purple='#CC79A7', grey='#8A8F96')
C = dict(human=INK, frozen=OI['grey'], smc=OI['vermillion'], strict=OI['orange'], bon=OI['sky'],
         head=OI['blue'], repr=OI['purple'], hit=OI['green'])
POLICY_COLOR = {'bc_only': OI['green'], 'awr_expanded': OI['orange'], 'dpo_curated_demos': OI['purple'],
                'dpo_gated': OI['blue'], 'ppo_causal_kl3': OI['sky'], 'exit_sft_head': OI['blue'],
                'exit_sft_repr': OI['purple']}
SHORT = {'bc_only': 'BC only', 'awr_expanded': 'AWR', 'dpo_curated_demos': 'DPO + curated demos',
         'dpo_gated': 'Online DPO', 'ppo_causal_kl3': 'PPO / RLOO'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 12, 'axes.titlesize': 13.5, 'axes.titleweight': 'bold', 'axes.labelsize': 12.5,
    'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'legend.fontsize': 11, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.9, 'axes.edgecolor': INK,
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.major.width': 0.9, 'ytick.major.width': 0.9, 'grid.color': RULE, 'grid.linewidth': 0.7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100, 'savefig.facecolor': 'white',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
})


CANVAS = 0.8      # canvas scale: text stays in points, so 0.8 makes every label 1.25x larger relative to the figure


def size(width, height, canvas=CANVAS):
    return (width * canvas, height * canvas)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(FIGURES / f'{name}.{suffix}', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'wrote {FIGURES / name}.png / .pdf')


def panel_tag(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=17, fontweight='bold', va='bottom', ha='right')


def sig(v, digits=3):
    return f'{v:+.{digits}f}'.replace('-', '\u2212')


def num(v, digits=3):
    return f'{v:.{digits}f}'.replace('-', '\u2212')


SIGNED2 = FuncFormatter(lambda v, _: sig(v, 2))
SIGNED3 = FuncFormatter(lambda v, _: sig(v, 3))


def pval(p):
    return f'p = {p:.3f}' if p >= 0.001 else 'p < 0.001'


def box(ax, x, y, w, h, text, fc='white', ec=INK, size=11, weight='normal', color=INK, lw=1.1, pad=0.6, zorder=3,
        ls='-', align='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={pad}', fc=fc, ec=ec, lw=lw,
                                zorder=zorder, linestyle=ls))
    if text:
        tx = x + w / 2 if align == 'center' else x + 1.2
        ax.text(tx, y + h / 2, text, ha=align, va='center', fontsize=size, fontweight=weight, color=color,
                zorder=zorder + 1, linespacing=1.25)


def arrow(ax, start, end, color=INK, lw=1.5, ls='-', rad=0.0, head=11, zorder=2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=head, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', zorder=zorder, shrinkA=0, shrinkB=0))


# =================================================================================================================
# Figure 1: architecture, and amortized training-time DRL vs test-time causal SMC
# =================================================================================================================
def fig1_method_overview():
    rf = int(H['decoder.receptive_frames'])
    delay = rf + 22                      # + diff (1) + Gaussian radius (20) + extremum (1): reports/track_b §2.A
    K, Hc, eta, margin = int(H['smc.K']), int(H['smc.H']), H['smc.eta'], int(H['smc.margin'])
    blue_wash, red_wash = '#E6F0F7', '#FBEAE0'

    fig, ax = plt.subplots(figsize=size(14.5, 8.3))
    ax.set_xlim(0, 145)
    ax.set_ylim(0, 83)
    ax.set_aspect('equal')
    ax.axis('off')

    # ---- top row: the pretrained Bailando++ generator -----------------------------------------------------
    ax.text(1.5, 80.6, 'Pretrained Bailando++ generator (autoregressive policy over pose tokens)', fontsize=12.6,
            fontweight='bold', va='center')
    y, h = 63.5, 12.5
    stages = [
        (1.5, 19, 'Music features\n55-D, 60 Hz\n+ beat track', WASH, RULE, 'normal'),
        (25.5, 17.5, 'music_trans\n(encoder)', WASH, MUTED, 'bold'),
        (48, 17.5, 'gpt_base\n(trunk, $s_t$)', WASH, MUTED, 'bold'),
        (70.5, 20.5, 'gpt_head\n(actor $\\pi_\\theta$)', blue_wash, OI['blue'], 'bold'),
        (96, 18.5, 'Pose tokens\n2 x 512 codes\n8 frames each', 'white', RULE, 'normal'),
        (119.5, 24, 'SepVQVAER\ndecoder (frozen)\n3D motion, 60 Hz', WASH, MUTED, 'bold'),
    ]
    for x, w, text, fc, ec, weight in stages:
        box(ax, x, y, w, h, text, fc=fc, ec=ec, size=10.6, weight=weight, lw=1.4 if ec != RULE else 1.1)
    for (x0, w0, *_), (x1, *_rest) in zip(stages[:-1], stages[1:]):
        arrow(ax, (x0 + w0 + 0.4, y + h / 2), (x1 - 0.4, y + h / 2))
    ax.text(34.25, y - 1.4, 'frozen by default', fontsize=9.6, color=MUTED, ha='center', va='top', style='italic')
    ax.text(56.75, y - 1.4, 'frozen by default', fontsize=9.6, color=MUTED, ha='center', va='top', style='italic')
    ax.text(80.75, y - 1.4, 'trained by all RL methods', fontsize=9.6, color=OI['blue'], ha='center', va='top',
            style='italic')

    # ---- causal credit delay + verifier ---------------------------------------------------------------------
    box(ax, 112.5, 44.6, 31, 14.2, '', fc='#FFF8E1', ec=OI['orange'], lw=1.3)
    ax.text(128, 56.0, 'Exact causal delay', fontsize=10.8, fontweight='bold', ha='center', va='center')
    ax.text(128, 50.2, f'{rf} frames (decoder field)\n+ 22 frames (beat detector)\n= {delay} frames = {delay / 60:.2f} s',
            fontsize=9.4, ha='center', va='center', linespacing=1.3)
    arrow(ax, (131.5, y - 0.3), (131.5, 59.2), color=OI['orange'], lw=1.4)

    box(ax, 78.5, 44.6, 31, 14.2, '', fc='white', ec=INK, lw=1.4)
    ax.text(94, 56.0, 'Beat verifier  $R(x)$', fontsize=10.8, fontweight='bold', ha='center', va='center')
    ax.text(94, 50.2, '0.7 F1@100 + 0.3 BAS\ninside a motion-quality gate\n(motion + music beats)',
            fontsize=9.4, ha='center', va='center', linespacing=1.3)
    arrow(ax, (112.1, 51.7), (109.9, 51.7), lw=1.4)
    arrow(ax, (80.5, 44.3), (67.5, 42.3), lw=1.3, color=OI['blue'], rad=0.0)
    ax.text(71.0, 45.2, 'reward', fontsize=9.6, color=OI['blue'], ha='center', va='center', style='italic')
    arrow(ax, (100, 44.3), (100, 42.3), lw=1.3, color=C['smc'])
    ax.text(101.2, 43.3, 'potential', fontsize=9.6, color=C['smc'], ha='left', va='center', style='italic')

    # ---- branch A: amortized training-time DRL ---------------------------------------------------------------
    box(ax, 1.5, 1.5, 68, 40.5, '', fc=blue_wash, ec=OI['blue'], lw=1.8, pad=1.2, zorder=1)
    ax.text(4, 38.4, 'A', fontsize=19, fontweight='bold', color=OI['blue'], va='center')
    ax.text(8.5, 38.9, 'Amortized training-time DRL', fontsize=12.6, fontweight='bold', va='center')
    ax.text(8.5, 35.6, 'update weights $\\theta$, sample once (N = 1)', fontsize=10.2, color=MUTED, va='center')
    families = ['Actor-critic + causal GAE', 'Critic-free PPO + causal RLOO', 'AWR + human demos',
                'Quality-gated online DPO', 'Musicality RL (music_trans / LoRA)', 'Expert Iteration (distil SMC-8)']
    for i, name in enumerate(families):
        yy = 31.2 - i * 3.75
        ax.add_patch(Rectangle((4.2, yy - 1.45), 43.5, 3.0, fc='white', ec=OI['blue'], lw=0.9, zorder=3))
        ax.text(5.3, yy, f'{i + 1}', fontsize=9.6, fontweight='bold', color=OI['blue'], va='center', zorder=4)
        ax.text(8.0, yy, name, fontsize=9.6, va='center', zorder=4)
    box(ax, 50.5, 22.3, 17, 10.8, 'policy\ngradient\n$\\nabla_\\theta J$', fc='white', ec=OI['blue'], size=10.4, weight='bold',
        color=OI['blue'], lw=1.3)
    arrow(ax, (47.9, 27.7), (50.2, 27.7), color=OI['blue'], lw=1.4)
    arrow(ax, (62.5, 33.3), (74.5, y - 3.9), color=OI['blue'], lw=1.8, rad=-0.1, zorder=5)
    arrow(ax, (56.5, 33.3), (57, y - 3.9), color=OI['blue'], lw=1.3, ls=(0, (4, 3)), rad=0.0, zorder=5)
    arrow(ax, (53.5, 33.3), (36, y - 3.9), color=OI['blue'], lw=1.3, ls=(0, (4, 3)), rad=0.16, zorder=5)
    ax.text(30.5, 49.5, 'optional: unfreeze / LoRA', fontsize=9.4, color=OI['blue'], ha='center', va='center',
            style='italic', zorder=6, bbox=dict(fc='white', ec='none', pad=1.2))
    ax.text(59.2, 19.6, 'credit with the\n' + f'exact {delay}-frame\ndelay', fontsize=9.2, color=MUTED,
            ha='center', va='top', linespacing=1.2)
    box(ax, 4.2, 3.0, 63.5, 6.2, f'Held-out music: every N = 1 policy stays at chance phase\n'
        f'F1 \u2212 phase null \u2264 {sig(H["n1.aist.max_gain"])}   (humans {sig(H["human_vq.adapt.gain"])})',
        fc='white', ec=OI['blue'], size=9.8, weight='bold', lw=1.3)

    # ---- branch B: test-time causal SMC ----------------------------------------------------------------------
    box(ax, 73, 1.5, 70.5, 40.5, '', fc=red_wash, ec=C['smc'], lw=1.8, pad=1.2, zorder=1)
    ax.text(75.5, 38.4, 'B', fontsize=19, fontweight='bold', color=C['smc'], va='center')
    ax.text(80, 38.9, 'Test-time causal SMC (control as inference)', fontsize=12.6, fontweight='bold', va='center')
    ax.text(80, 35.6, f'frozen weights; K = {K} particles target  '
            '$\\pi^*(x) \\propto \\pi_0(x)\\,e^{\\eta R(x)}$', fontsize=10.2, color=MUTED, va='center')

    x0, x1 = 80.5, 132.5
    checks = np.linspace(x0, x1, 5)
    lanes = 30.6 - np.arange(K) * 1.5
    # ancestry at each checkpoint: None = ESS above threshold, particles pass straight through
    ancestry = [None, [0, 0, 2, 3, 3, 3, 6, 7], None, [0, 1, 1, 1, 4, 5, 5, 7]]
    alive = [True] * K
    for c in range(4):
        xa, xb = checks[c], checks[c + 1]
        for i in range(K):
            ax.plot([xa + 2.2, xb - 2.2], [lanes[i], lanes[i]], color=C['smc'], lw=1.9, solid_capstyle='butt', zorder=4)
        ax.plot([xb, xb], [lanes[-1] - 1.2, lanes[0] + 1.2], color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=3)
        anc = ancestry[c]
        if c == 3:
            continue
        for i in range(K):
            if anc is None or anc[i] == i:
                ax.plot([xb - 2.2, xb + 2.2], [lanes[i], lanes[i]], color=C['smc'], lw=1.9, zorder=4)
            else:
                ax.plot(xb - 1.5, lanes[i], marker='x', ms=5.5, mew=1.6, color=INK, zorder=6)
                ax.plot([xb - 2.2, xb + 2.2], [lanes[anc[i]], lanes[i]], color=C['smc'], lw=1.9, zorder=4)
    for i in range(K):
        ax.plot(checks[0] + 2.2, lanes[i], 'o', ms=3.8, color=C['smc'], zorder=5)
    best = 2
    ax.plot(checks[-1] + 0.6, lanes[best], marker='*', ms=17, color=OI['yellow'], mec=INK, mew=1.0, zorder=7)
    ax.text(checks[-1] + 2.6, lanes[best], 'best by\nverifier', fontsize=9.2, va='center', linespacing=1.15)
    for c, label in zip(range(1, 5), ('ESS ok', 'resample', 'ESS ok', 'resample')):
        ax.text(checks[c], lanes[0] + 1.2, label, fontsize=9.2, ha='center', va='bottom', color=INK if 'res' in label else MUTED,
                linespacing=1.1, fontweight='bold' if 'res' in label else 'normal')
    ax.text(x0 + 2.2, lanes[-1] - 1.0, f'tokens (chunk H = {Hc})', fontsize=9.2, color=MUTED, va='top')
    arrow(ax, (x0 + 24, lanes[-1] - 1.9), (x1, lanes[-1] - 1.9), color=MUTED, lw=1.0, head=9)

    steps = [('1', 'chunked decode', f'all K prefixes,\nevery {Hc} tokens'),
             ('2', 'lookahead twist', f'score to 8n \u2212 {margin}\n(strict: 8n \u2212 {delay})'),
             ('3', 'ESS resampling', f'$w \\propto e^{{\\eta\\,\\Delta S}}$, $\\eta$ = {eta:g}\nif ESS < K/2')]
    for i, (num, title, body) in enumerate(steps):
        sx = 75.2 + i * 22.4
        box(ax, sx, 8.2, 21.2, 7.6, '', fc='white', ec=C['smc'], lw=1.1)
        ax.text(sx + 1.2, 14.2, f'{num}  {title}', fontsize=9.6, fontweight='bold', color=C['smc'], va='center')
        ax.text(sx + 1.2, 10.7, body, fontsize=8.8, va='center', linespacing=1.2)
    box(ax, 75.2, 2.3, 66.2, 5.2,
        f'AIST++ {H["tts.n1.aist.f1"]:.3f} \u2192 {H["tts.smc8.aist.f1"]:.3f} '
        f'({int(H["tts.smc8.aist.wins"])}/{int(H["tts.smc8.aist.n"])} songs),  zero weight updates\n'
        f'FineDance-12 {H["tts.n1.fd.f1"]:.3f} \u2192 {H["tts.smc8.fd.f1"]:.3f} '
        f'({int(H["tts.smc8.fd.wins"])}/{int(H["tts.smc8.fd.n"])} tracks),  zero-shot',
        fc='white', ec=C['smc'], size=9.8, weight='bold', lw=1.3)
    save(fig, 'fig1_method_overview')


# =================================================================================================================
# Figure 2: why high-draw CRN and phase nulls matter
# =================================================================================================================
def fig2_evaluation_illusion_and_ceiling():
    fig = plt.figure(figsize=size(14.5, 6.3))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=0.42, wspace=0.3, left=0.2, right=0.965, top=0.9,
                            bottom=0.17)
    ax = fig.add_subplot(grid[:, 0])

    rows = []        # (label, f1, null, ci, colour, group)
    rows.append(('Human (raw mocap)', H['human_raw.aist.f1'], H['human_raw.aist.null'], None, C['human'], 'Humans'))
    rows.append(('Human (VQ reconstruction)', H['human_vq.aist.f1'], H['human_vq.aist.null'], None, C['human'], 'Humans'))
    rows.append(('Frozen Bailando++', H['frozen.aist.f1'], H['frozen.aist.null'], None, C['frozen'], 'Pretrained'))
    for p in fd.POLICIES_N1:
        f1 = H[f'{p}.aist.f1']
        ci = (f1 + H[f'{p}.aist.f1.lo'] - H[f'{p}.aist.f1.delta'], f1 + H[f'{p}.aist.f1.hi'] - H[f'{p}.aist.f1.delta'])
        rows.append((SHORT[p], f1, H[f'{p}.aist.null'], ci, POLICY_COLOR[p], 'Trained N = 1 policies'))
    for p, label in (('exit_sft_head', 'ExIt-SFT (gpt_head)'), ('exit_sft_repr', 'ExIt-SFT (music_trans + LoRA)')):
        c = fd.find('exit_main_contrasts', panel='AIST++ reserved_test', policy=p, contrast='policy - frozen', metric='f1_100ms')
        f1 = H[f'{p}.aist.crn_f1']
        rows.append((label, f1, H[f'{p}.aist.crn_null'], (f1 + c['ci_lo'] - c['delta'], f1 + c['ci_hi'] - c['delta']),
                     POLICY_COLOR[p], 'Trained N = 1 policies'))
    smc = H['tts.smc8.aist.f1']
    rows.append((f'Causal SMC-8 on Frozen', smc, H['exit.teacher.null'],
                 (H['tts.n1.aist.f1'] + H['tts.smc8.aist.d_f1_lo'], H['tts.n1.aist.f1'] + H['tts.smc8.aist.d_f1_hi']),
                 C['smc'], 'Test-time search'))

    nulls = [r[2] for r in rows[2:-1]]
    ax.axvspan(min(nulls) - 0.002, max(nulls) + 0.002, color='#E3E6EA', zorder=0, lw=0)
    ypos, yticks, last_group, y = [], [], None, 0.0
    for label, f1, null, ci, colour, group in rows:
        if group != last_group and last_group is not None:
            y += 0.55
            ax.axhline(y - 0.78, color=RULE, lw=0.8, zorder=1)
        last_group = group
        ypos.append(y)
        ax.plot([null, f1], [y, y], color=colour, lw=2.4, alpha=0.55, zorder=2, solid_capstyle='butt')
        if ci:
            ax.plot(ci, [y, y], color=colour, lw=1.3, zorder=3)
            for edge in ci:
                ax.plot([edge, edge], [y - 0.16, y + 0.16], color=colour, lw=1.3, zorder=3)
        ax.plot(null, y, marker='D', ms=7.5, mfc='white', mec=colour, mew=1.7, zorder=4)
        ax.plot(f1, y, marker='o', ms=9.5, color=colour, zorder=5)
        gain = f1 - null
        ax.text(max(f1, ci[1] if ci else f1) + 0.009, y, sig(gain) + ('\u2020' if group == 'Test-time search' else ''), va='center', fontsize=11,
                fontweight='bold' if abs(gain) > 0.03 else 'normal', color=colour if abs(gain) > 0.03 else MUTED)
        yticks.append(label)
        y += 1.0
    ax.set_yticks(ypos)
    ax.set_yticklabels(yticks)
    ax.invert_yaxis()
    ax.set_xlim(0.353, 0.722)
    ax.set_ylim(ypos[-1] + 1.45, ypos[0] - 1.25)
    ax.set_xlabel('Beat F1@100 ms on the AIST++ reserved test (8 held-out songs)')
    ax.grid(axis='x', zorder=0)
    ax.tick_params(axis='y', length=0)
    ax.text(max(nulls) + 0.006, ypos[0] - 0.8, f'random-phase floor (about {H["frozen.aist.null"]:.3f})', ha='left',
            va='center', fontsize=10.3, color=MUTED)
    handles = [Line2D([], [], marker='o', ls='', ms=9, color=MUTED, label='F1@100 with matched music'),
               Line2D([], [], marker='D', ls='', ms=7, mfc='white', mec=MUTED, mew=1.6, label='shifted-beat phase null'),
               Line2D([], [], marker='|', ls='-', ms=9, color=MUTED, lw=1.3, label='95% CI of paired difference vs Frozen')]
    ax.legend(handles=handles, loc='center right', bbox_to_anchor=(1.0, 0.47), fontsize=10.3, handletextpad=0.5,
              borderaxespad=0.2, labelspacing=0.35)
    ax.text(0.995, 0.015, f'\u2020 SMC-8 phase null measured on the {int(H["exit.teacher.n"])}-dance SMC-8 buffer, {int(H["exit.teacher.songs"])} '
            f'training songs (F1 {H["exit.teacher.f1"]:.3f})', transform=ax.transAxes, fontsize=9.6, color=MUTED,
            ha='right', va='bottom', style='italic')
    ax.set_title('Only humans and test-time search clear the phase null', loc='left', pad=10)
    panel_tag(ax, 'A', dx=-0.33, dy=1.02)

    # ---- panel B: 3-draw panels vs high-draw CRN ---------------------------------------------------------------
    top = fig.add_subplot(grid[0, 1])
    bottom = fig.add_subplot(grid[1, 1])
    offsets = np.linspace(-0.07, 0.07, len(fd.POLICIES_N1))
    for off, p in zip(offsets, fd.POLICIES_N1):
        colour = POLICY_COLOR[p]
        d3, d16 = H[f'{p}.aist3.delta'], H[f'{p}.aist.f1.delta']
        top.plot([0, 1 + off], [d3, d16], color=colour, lw=2.0, zorder=3)
        top.plot(0, d3, 'o', ms=8, color=colour, zorder=4)
        top.errorbar(1 + off, d16, yerr=[[d16 - H[f'{p}.aist.f1.lo']], [H[f'{p}.aist.f1.hi'] - d16]], fmt='o', ms=8,
                     color=colour, capsize=3, lw=1.3, zorder=4)
        s3, s8 = H[f'{p}.aist3.speed_pct'], H[f'{p}.aist.speed_pct']
        bottom.plot([0, 1], [s3, s8], color=colour, lw=2.0, zorder=3)
        bottom.plot([0, 1], [s3, s8], 'o', ms=8, color=colour, zorder=4)
    for axis, ref in ((top, 0.0), (bottom, 100.0)):
        axis.axhline(ref, color=C['frozen'], lw=1.4, ls=(0, (4, 3)), zorder=2)
        axis.set_xlim(-0.3, 1.36)
        axis.set_xticks([0, 1])
        axis.grid(axis='y', zorder=0)
    top.set_xticklabels(['3 draws / start\n(locked panels)', '16 draws / song\n(Gumbel-max CRN)'])
    bottom.set_xticklabels(['3 draws / start\n(locked panels)', '8 draws / start\n(Gumbel-max CRN)'])
    top.set_ylabel('$\\Delta$ F1@100 vs Frozen')
    top.set_ylim(-0.022, 0.03)
    top.set_yticks([-0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    top.yaxis.set_major_formatter(SIGNED2)
    bottom.set_ylabel('Speed diversity\n(% of Frozen)')
    bottom.set_ylim(68, 108)
    bottom.set_yticks([70, 80, 90, 100])
    top.text(0.5, 1.0, 'no gain survives', transform=top.transAxes, ha='center', va='bottom', fontsize=10.6, color=MUTED)
    bottom.text(0.5, 1.0, 'the "diversity collapse" disappears', transform=bottom.transAxes, ha='center', va='bottom',
                fontsize=10.6, color=MUTED)
    top.set_title('3-draw effects vanish at high draws', loc='left', pad=20)
    panel_tag(top, 'B', dx=-0.2, dy=1.17)
    legend = [Line2D([], [], marker='o', ls='-', lw=2, ms=7, color=POLICY_COLOR[p], label=SHORT[p]) for p in fd.POLICIES_N1]
    legend.append(Line2D([], [], ls=(0, (4, 3)), lw=1.4, color=C['frozen'], label='Frozen'))
    bottom.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.45, -0.36), ncol=3, fontsize=10.3,
                  columnspacing=1.2, handlelength=1.8, handletextpad=0.5)
    save(fig, 'fig2_evaluation_illusion_and_ceiling')


# =================================================================================================================
# Figure 3: expert iteration, seen vs unseen songs
# =================================================================================================================
def fig3_exit_generalization_bottleneck():
    arms = [('frozen', 'Frozen (N = 1)', C['frozen']), ('exit_sft_head', 'ExIt-SFT, gpt_head only', C['head']),
            ('exit_sft_repr', 'ExIt-SFT, music_trans + LoRA', C['repr'])]
    fig, (a, b) = plt.subplots(1, 2, figsize=size(14.5, 6.4), gridspec_kw=dict(width_ratios=[3, 2.0], wspace=0.34))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.86, bottom=0.27)
    width = 0.25

    def bars(ax, groups, getter):
        for g, group in enumerate(groups):
            for k, (policy, _, colour) in enumerate(arms):
                value, lo, hi = getter(group, policy)
                x = g + (k - 1) * (width + 0.02)
                ax.bar(x, value, width, color=colour, zorder=3, ec='white', lw=0.6)
                ax.errorbar(x, value, yerr=[[value - lo], [hi - value]], fmt='none', ecolor=INK, capsize=3.5, lw=1.2, zorder=4)
                strong = lo > 0
                ax.text(x, (hi if value >= 0 else lo) + (0.005 if value >= 0 else -0.005), sig(value), ha='center',
                        va='bottom' if value >= 0 else 'top', fontsize=11.5 if strong else 10.3,
                        fontweight='bold' if strong else 'normal', color=INK if strong else MUTED)
        ax.axhline(0, color=INK, lw=1.0, zorder=5)
        ax.axvspan(-0.5, 0.5, color='#EAF4EE', zorder=0, lw=0)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.grid(axis='y', zorder=0)
        ax.tick_params(axis='x', length=0)

    def gain(group, policy):
        if group == 'seen':
            return H[f'{policy}.seen.gain'], H[f'{policy}.seen.gain_lo'], H[f'{policy}.seen.gain_hi']
        return H[f'{policy}.{group}.crn_gain'], H[f'{policy}.{group}.crn_gain_lo'], H[f'{policy}.{group}.crn_gain_hi']

    def shift(group, policy):
        return (H[f'{policy}.{group}.shift250'], H[f'{policy}.{group}.shift250_lo'], H[f'{policy}.{group}.shift250_hi'])

    bars(a, ['seen', 'aist', 'fd'], gain)
    a.set_xticks([0, 1, 2])
    a.set_xticklabels(['SEEN\n8 of 38 training songs', 'UNSEEN\nAIST++ test (8 songs)', 'UNSEEN\nFineDance-12'])
    a.set_ylabel('Phase-locking:  F1@100 \u2212 phase null')
    a.set_ylim(-0.045, 0.118)
    a.set_yticks([-0.04, 0.0, 0.04, 0.08])
    a.yaxis.set_major_formatter(SIGNED2)
    seed43 = [(0, H['exit43.sft_head.seen.gain']), (1, H['exit43.sft_head.aist.gain']), (2, H['exit43.sft_head.fd.gain'])]
    for g, value in seed43:
        a.plot(g, value, marker='D', ms=8.5, mfc='white', mec=C['head'], mew=2.0, zorder=6)
    a.text(-0.46, 0.1085, f'SMC-8 teacher: {sig(H["exit.teacher.gain"])} (off scale \u2191)', fontsize=10.8, color=C['smc'],
           fontweight='bold', va='center', ha='left')
    a.text(2.0, -0.036, 'seed 42 only;\nseed 43 does not replicate', ha='center', va='center', fontsize=9.8, color=MUTED,
           style='italic', linespacing=1.15)
    a.set_title('Students lock onto training songs, and nowhere else', loc='left', pad=12)
    panel_tag(a, 'A', dx=-0.075, dy=1.03)

    bars(b, ['seen', 'unseen'], shift)
    b.set_xticks([0, 1])
    b.set_xticklabels(['SEEN\ntraining songs', 'UNSEEN\nAIST++ test'])
    b.set_ylabel('F1(matched) \u2212 F1(music +250 ms)')
    b.set_ylim(-0.07, 0.135)
    b.set_yticks([-0.04, 0.0, 0.04, 0.08, 0.12])
    b.yaxis.set_major_formatter(SIGNED2)
    b.set_title('Causal: a 250 ms music delay removes it', loc='left', pad=12)
    panel_tag(b, 'B', dx=-0.2, dy=1.03)

    handles = [Patch(fc=colour, label=label) for _, label, colour in arms]
    handles.append(Line2D([], [], marker='D', ls='', ms=8, mfc='white', mec=C['head'], mew=2, label='gpt_head only, seed 43 (partial)'))
    handles.append(Line2D([], [], marker='|', ls='-', color=INK, ms=9, lw=1.2, label='95% CI over songs'))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=10.6, bbox_to_anchor=(0.53, 0.0), columnspacing=1.3,
               handletextpad=0.5)
    fig.text(0.53, 0.1, f'Same result with and without an unfrozen music representation: '
             f'{sig(H["exit_sft_head.seen.gain"])} vs {sig(H["exit_sft_repr.seen.gain"])} on seen songs, about zero on unseen songs.',
             ha='center', va='center', fontsize=11.2, fontweight='bold')
    save(fig, 'fig3_exit_generalization_bottleneck')


# =================================================================================================================
# Figure 4: SMC scaling and guardrails
# =================================================================================================================
def fig4_smc_scaling_and_guardrails():
    fig = plt.figure(figsize=size(17.5, 6.9))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.1, left=0.055, right=0.99, top=0.84, bottom=0.25)
    axes = [fig.add_subplot(grid[0, 0])]
    axes.append(fig.add_subplot(grid[0, 1], sharey=axes[0]))
    spec = {'aist': ('AIST++ reserved test  (8 songs, 20 s)', 20.0), 'fd': ('FineDance-12  (zero-shot, 12 s)', 12.0)}
    for ax, tag in zip(axes, ('aist', 'fd')):
        title, seconds = spec[tag]
        g = lambda arm, f: H[f'tts.{arm}.{tag}.{f}']      # noqa: E731
        bon = ['n1', 'bon2', 'bon4', 'bon8', 'bon16']
        smc = ['n1', 'smc4', 'smc8', 'smc16']
        ax.plot([g(a, 'gpu_s') for a in bon], [g(a, 'f1') for a in bon], '-o', color=C['bon'], lw=2.4, ms=9, zorder=4,
                mec='white', mew=0.8)
        ax.plot([g(a, 'gpu_s') for a in smc], [g(a, 'f1') for a in smc], '-s', color=C['smc'], lw=2.8, ms=9.5, zorder=5,
                mec='white', mew=0.8)
        ax.plot(g('smc8_strict', 'gpu_s'), g('smc8_strict', 'f1'), 'D', color=C['strict'], ms=10.5, zorder=6, mec=INK, mew=0.9)
        ax.plot(g('n1', 'gpu_s'), g('n1', 'f1'), 'o', color=C['frozen'], ms=11, zorder=7, mec='white', mew=0.9)
        for arm, text in (('bon2', 'N=2'), ('bon4', '4'), ('bon8', '8'), ('bon16', '16')):
            ax.annotate(text, (g(arm, 'gpu_s'), g(arm, 'f1')), xytext=(8, -8), textcoords='offset points', fontsize=10.4,
                        color='#2B7FB3', ha='left', va='center')
        for arm, text in (('smc4', 'K=4'), ('smc16', 'K=16')):
            ax.annotate(text, (g(arm, 'gpu_s'), g(arm, 'f1')), xytext=(-7, 8), textcoords='offset points', fontsize=11,
                        color=C['smc'], ha='right', fontweight='bold')
        ax.set_xscale('log')
        ax.set_xlim(g('n1', 'gpu_s') * 0.62, max(seconds * 1.45, g('smc16', 'gpu_s') * 1.5))
        ticks = [t for t in (0.5, 1, 2, 5, 10, 20) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t:g}' for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axvline(seconds, color=MUTED, lw=1.1, ls=(0, (2, 2)), zorder=1)
        ax.text(seconds * 0.94, 0.5, f'real time ({seconds:g} s clip)', fontsize=10, color=MUTED, ha='right', va='center',
                rotation=90)
        best = max(fd.POLICIES_N1, key=lambda p: H[f'{p}.{tag}.f1.mean'] if tag == 'fd' else H[f'{p}.aist.f1'])
        best_f1 = H[f'{best}.fd.f1.mean'] if tag == 'fd' else H[f'{best}.aist.f1']
        ax.axhline(best_f1, color=OI['blue'], lw=1.3, ls=(0, (5, 3)), zorder=2)
        ax.text(seconds * 0.8, best_f1 - 0.006, f'best trained N = 1 policy: {best_f1:.3f} ({SHORT[best]})',
                fontsize=9.8, color=OI['blue'], va='top', ha='right')
        if tag == 'aist':
            ax.axhline(H['human_raw.aist.f1'], color=INK, lw=1.3, ls=(0, (1, 2)), zorder=2)
            ax.text(seconds * 0.8, H['human_raw.aist.f1'] + 0.005, f'human dancers: {H["human_raw.aist.f1"]:.3f}',
                    fontsize=9.8, color=INK, va='bottom', ha='right')
        ax.annotate(f'K=8:  {g("smc8", "f1"):.3f}\n{sig(g("smc8", "d_f1"))}, {int(g("smc8", "wins"))}/{int(g("smc8", "n"))} songs',
                    (g('smc8', 'gpu_s'), g('smc8', 'f1')), xytext=(-9, 7), textcoords='offset points', fontsize=11,
                    fontweight='bold', color=C['smc'], ha='right', va='bottom', linespacing=1.15)
        ax.set_title(title, loc='left', pad=8, fontsize=12.6)
        ax.grid(axis='y', zorder=0)
    axes[0].set_ylabel('Beat F1@100 ms')
    fig.text(0.305, 0.165, 'T4 GPU-seconds per generated dance (log scale)', ha='center', va='center', fontsize=12.5)
    axes[0].set_ylim(0.355, 0.79)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    panel_tag(axes[0], 'A', dx=-0.09, dy=1.07)
    handles = [Line2D([], [], marker='s', ls='-', lw=2.8, ms=9, color=C['smc'], label='Causal SMC, lookahead twist (ours)'),
               Line2D([], [], marker='D', ls='', ms=9.5, color=C['strict'], mec=INK, mew=0.9, label='Causal SMC-8, strict zero-leakage'),
               Line2D([], [], marker='o', ls='-', lw=2.4, ms=8.5, color=C['bon'], label='Best-of-N (quality-gated)'),
               Line2D([], [], marker='o', ls='', ms=10, color=C['frozen'], label='Frozen, plain sampling')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.05, 0.0), ncol=2, fontsize=10.8, columnspacing=1.6,
               handletextpad=0.5)

    # ---- panel B: guardrails ------------------------------------------------------------------------------------
    ax = fig.add_subplot(grid[0, 2])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.125, pos.y0, pos.width - 0.125, pos.height])
    metrics = [('f1', 'F1@100 ms', '{:.3f}', 'optimized by\nthe verifier'), ('f1_50', 'F1@50 ms', '{:.3f}', None),
               ('alt', 'Alt-F1 (unseen\nend-effector detector)', '{:.3f}', 'held out from\nthe verifier'),
               ('normbin', 'Normalized bin score', '{:.3f}', None),
               ('jerk', 'RMS jerk', '{:.0f}', 'motion\nquality'), ('root', 'Root travel', '{:.2f}', None),
               ('pose', 'Pose diversity (L2)', '{:.3f}', 'diversity across\nindependent runs'),
               ('speed', 'Speed diversity', '{:.2f}', None)]
    bands = [(-0.5, 0.5, '#FBEAE0'), (0.5, 3.5, '#EAF4EE'), (3.5, 5.5, WASH), (5.5, 7.5, '#E6F0F7')]
    for lo, hi, colour in bands:
        ax.axhspan(lo, hi, color=colour, zorder=0, lw=0)
    ax.axvline(100, color=C['frozen'], lw=1.5, zorder=2)
    for i, (key, label, pattern, _) in enumerate(metrics):
        for tag, marker, dy in (('aist', 'o', -0.17), ('fd', 's', 0.17)):
            base, value = H[f'tts.n1.{tag}.{key}'], H[f'tts.smc8.{tag}.{key}']
            pct = 100 * value / base
            ax.plot([100, pct], [i + dy, i + dy], color=C['smc'], lw=2.0, zorder=3, alpha=0.7)
            ax.plot(pct, i + dy, marker=marker, ms=8.5, color=C['smc'], zorder=4, mec='white', mew=0.7)
            ax.text(max(pct, 100) + 4, i + dy, f'{pattern.format(base)} \u2192 {pattern.format(value)}', fontsize=9.5,
                    va='center', ha='left', color=INK)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([m[1] for m in metrics], fontsize=10.8)
    ax.set_ylim(len(metrics) - 0.5, -0.5)
    ax.set_xlim(70, 300)
    ax.set_xticks([100, 150])
    ax.set_xlabel('SMC-8 as % of Frozen N = 1', loc='left')
    ax.tick_params(axis='y', length=0)
    for (lo, hi, _), text in zip(bands, [m[3] for m in metrics if m[3]]):
        ax.text(297, (lo + hi) / 2, text, fontsize=9.5, color=MUTED, ha='right', va='center', style='italic', linespacing=1.15)
    dups = sum(int(H[f'tts.smc8.{t}.dups']) for t in ('aist', 'fd'))
    pairs = ' and '.join(f'{int(H[f"tts.smc8.{t}.dups"])}/{int(H[f"tts.smc8.{t}.pairs"])}' for t in ('aist', 'fd'))
    ax.set_title('No verifier hacking, no collapse', loc='left', pad=8, fontsize=12.6)
    panel_tag(ax, 'B', dx=-0.5, dy=1.07)
    handles = [Line2D([], [], marker='o', ls='', ms=8.5, color=C['smc'], label='AIST++'),
               Line2D([], [], marker='s', ls='', ms=8.5, color=C['smc'], label='FineDance-12'),
               Line2D([], [], ls='-', lw=1.5, color=C['frozen'], label='Frozen N = 1 (100%)')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.3, -0.13), ncol=3, fontsize=10.4, columnspacing=1.0,
              handletextpad=0.4)
    ax.text(1.0, -0.3, f'Duplicate outputs: {pairs} pairs' if dups == 0 else f'Duplicate pairs: {pairs}',
            transform=ax.transAxes, fontsize=10.2, ha='right', va='center', color=MUTED)
    fig.suptitle('Steering the frozen prior at test time: steeper compute scaling than Best-of-N, with held-out metrics '
                 'and diversity intact', x=0.055, y=0.97, ha='left', fontsize=13.2, fontweight='bold')
    save(fig, 'fig4_smc_scaling_and_guardrails')


# =================================================================================================================
# Figure 5: the accent gap, and what drives FineDance transfer
# =================================================================================================================
def fig5_musicality_and_ood_mechanism():
    fig = plt.figure(figsize=size(17.5, 6.6))
    a1 = fig.add_axes([0.05, 0.19, 0.235, 0.63])
    a2 = fig.add_axes([0.415, 0.19, 0.225, 0.63])
    b = fig.add_axes([0.745, 0.19, 0.245, 0.63])

    bars = [('human_raw', 'Human\nraw', C['human']), ('human_vq', 'Human\nVQ', C['human']), ('frozen', 'Frozen', C['frozen']),
            ('bc_only', 'BC\nonly', POLICY_COLOR['bc_only']), ('awr_expanded', 'AWR', POLICY_COLOR['awr_expanded']),
            ('dpo_gated', 'Online\nDPO', POLICY_COLOR['dpo_gated'])]
    for i, (key, label, colour) in enumerate(bars):
        value = H[f'accent.{key}']
        a1.bar(i, value, 0.66, color=colour, zorder=3)
        a1.plot(i, H[f'accent.{key}.null'], marker='D', ms=7.5, mfc='white', mec=INK, mew=1.5, zorder=5)
        a1.text(i, max(value, H[f'accent.{key}.null']) + 0.006, num(value), ha='center', va='bottom', fontsize=10.8,
                fontweight='bold' if value > 0.05 else 'normal')
    a1.axhline(0, color=INK, lw=1.0, zorder=4)
    a1.set_xticks(range(len(bars)))
    a1.set_xticklabels([x[1] for x in bars], fontsize=10)
    a1.tick_params(axis='x', length=0)
    a1.set_ylim(-0.022, 0.168)
    a1.set_ylabel('Accent coupling ($\\sigma$ = 50 ms, lag 0)')
    a1.grid(axis='y', zorder=0)
    a1.annotate('', xy=(1.5, H['accent.human_vq']), xytext=(1.5, 0.0), arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1.3))
    a1.text(1.63, 0.082, f'human\u2013model gap\n{H["accent.gap"]:.3f}', fontsize=10.4, color=MUTED, va='center', linespacing=1.15)
    a1.text(0.03, 0.985, f'held-out humans, matched vs swapped music:\nd = {H["accent.heldout.vq.d"]:.2f}, '
            f'{pval(H["accent.heldout.vq.p"])} (VQ recon)', transform=a1.transAxes, fontsize=10, va='top', color=INK,
            linespacing=1.2)
    a1.legend(handles=[Line2D([], [], marker='D', ls='', ms=7, mfc='white', mec=INK, mew=1.5, label='swapped-music null')],
              loc='upper right', bbox_to_anchor=(1.0, 0.82), fontsize=10, handletextpad=0.3)
    a1.set_title('Models miss the accents humans hit', loc='left', pad=8, fontsize=12.6)
    a1.text(0.0, -0.24, 'AIST++ reserved test', transform=a1.transAxes, fontsize=10.2, color=MUTED, style='italic')
    panel_tag(a1, 'A', dx=-0.12, dy=1.07)

    forest = [('mt_mus_demo', 'music_trans: DPO + demos', 'seeds 42+43', OI['vermillion']),
              ('mt_demo_only', 'music_trans: demos only', 'seeds 42+43', OI['green']),
              ('head_mus_demo', 'gpt_head: DPO + demos', 'seed 42', OI['purple']),
              ('mt_musicality_dpo', 'music_trans: DPO only', 'seed 42', OI['blue']),
              ('head_beat_dpo', 'gpt_head: beat DPO', 'seeds 42+43', OI['sky']),
              ('trackb_dpo_gated', 'Track B online DPO', 'seeds 42+43', C['frozen'])]
    for i, (key, label, seeds, colour) in enumerate(forest):
        stem = f'mus.{key}.fd.accent'
        value, lo, hi, pv = H[stem], H[f'{stem}.lo'], H[f'{stem}.hi'], H[f'{stem}.p']
        holm = key == 'mt_mus_demo'
        a2.plot([lo, hi], [i, i], color=colour, lw=2.6 if holm else 1.8, zorder=3, solid_capstyle='butt')
        a2.plot(value, i, marker='o', ms=11 if holm else 9, color=colour if lo > 0 else 'white', mec=colour, mew=2.0, zorder=4)
        note = f'{sig(value)}, {pval(pv)}' + (f'\n{int(H[stem + ".n_pos"])}/{int(H[stem + ".n"])} tracks, Holm' if holm else '')
        a2.text(0.0405, i, note, fontsize=10, va='center', ha='left', fontweight='bold' if holm else 'normal',
                color=INK if holm else MUTED, linespacing=1.2)
    a2.axvline(0, color=INK, lw=1.0, zorder=2)
    a2.set_yticks(range(len(forest)))
    a2.set_yticklabels([f'{x[1]}\n({x[2]})' for x in forest], fontsize=10.2, linespacing=1.1)
    a2.set_ylim(len(forest) - 0.45, -0.75)
    a2.set_xlim(-0.012, 0.086)
    a2.set_xticks([0.0, 0.02, 0.04])
    a2.xaxis.set_major_formatter(SIGNED2)
    a2.set_xlabel('$\\Delta$ accent vs Frozen, FineDance-12', loc='left')
    a2.grid(axis='x', zorder=0)
    a2.tick_params(axis='y', length=0)
    a2.set_title('Demos, not DPO, carry the OOD accent gain', loc='left', pad=8, fontsize=12.6, x=-0.55)
    a2.text(-0.55, -0.24, f'demos alone recover {100 * H["mus.demo_share"]:.0f}% of the gain; filled = 95% CI excludes 0',
            transform=a2.transAxes, fontsize=10.2, color=MUTED, style='italic')

    marks = {'42': 'o', '43': 's'}
    for row in fd.table('syn_endpoints'):
        if row['d_f1_fd'] is None:
            continue
        policy, seed = row['policy'], row['job'].rsplit('-', 1)[1]
        b.plot(row['human_dnll_test'], row['d_f1_fd'], marker=marks[seed], ms=11.5, color=POLICY_COLOR[policy], mec='white',
               mew=0.9, zorder=4)
    # label = (text, which endpoint to anchor on, x offset, y offset, alignment)
    names = {'awr_expanded': ('AWR', max, 0.0, 0.0017, 'center'), 'bc_only': ('BC only', max, 0.0, 0.0017, 'center'),
             'dpo_curated_demos': ('DPO + curated', min, -0.04, 0.0, 'right'),
             'ppo_causal_kl3': ('PPO / RLOO', min, -0.04, -0.0002, 'right'), 'dpo_gated': ('Online DPO', max, 0.03, 0.0017, 'right')}
    for policy, (label, pick, dx, dy, ha) in names.items():
        pts = [r for r in fd.table('syn_endpoints') if r['policy'] == policy and r['d_f1_fd'] is not None]
        anchor = pick(pts, key=lambda r: r['d_f1_fd'])
        b.text(anchor['human_dnll_test'] + dx, anchor['d_f1_fd'] + dy, label, fontsize=10.8, fontweight='bold',
               color=POLICY_COLOR[policy], ha=ha, va='center')
    b.axhline(0, color=C['frozen'], lw=1.3, ls=(0, (4, 3)), zorder=2)
    b.axvline(0, color=C['frozen'], lw=1.3, ls=(0, (4, 3)), zorder=2)
    b.set_xlim(-1.02, 0.14)
    b.set_ylim(-0.0085, 0.0205)
    b.yaxis.set_major_formatter(SIGNED3)
    b.set_xlabel('$\\Delta$ NLL of held-out human dances (nats / step)\nlower = more human-like')
    b.set_ylabel('FineDance-12  $\\Delta$ F1@100 vs Frozen')
    b.grid(zorder=0)
    b.text(0.035, 0.04, f'Spearman $\\rho$ = {num(H["corr.fd.nll.rho"], 2)}, {pval(H["corr.fd.nll.p"])}\n'
           f'n = {int(H["corr.fd.nll.n"])} endpoints\n(circle: seed 42, square: seed 43)\n'
           f'KL drift from $\\pi_0$:  $\\rho$ = {num(H["corr.fd.kl.rho"], 2)}', transform=b.transAxes, ha='left', va='bottom',
           fontsize=10, linespacing=1.3, bbox=dict(fc='white', ec=RULE, boxstyle='round,pad=0.4'))
    b.set_title('Zero-shot transfer tracks human likelihood', loc='left', pad=8, fontsize=12.6)
    panel_tag(b, 'B', dx=-0.2, dy=1.07)
    fig.suptitle('Beat F1 hides a musicality gap; the only out-of-domain gains come from human demonstrations',
                 x=0.05, y=0.975, ha='left', fontsize=13.2, fontweight='bold')
    save(fig, 'fig5_musicality_and_ood_mechanism')


# =================================================================================================================
# Figure 6: hypothesis-elimination card + beat-annotated keyframe strip
# =================================================================================================================
EDGES = ((0, 1), (1, 4), (4, 7), (7, 10), (0, 2), (2, 5), (5, 8), (8, 11), (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
         (9, 13), (13, 16), (16, 18), (18, 20), (20, 22), (9, 14), (14, 17), (17, 19), (19, 21), (21, 23))
CLIP = 'fd_012'                       # zero-shot FineDance review clip; see reports/test_time_search/rendered_videos.json
STRIP_PANELS = (('Frozen N=1', 'Frozen, N = 1', C['frozen']), ('Track B dpo_gated N=1', 'Online DPO, N = 1', OI['blue']),
                ('Frozen SMC-8', 'Causal SMC-8', C['smc']))


def _clip_tracks():
    """Beats, motion events and joints for the three review panels, from the arrays the review video was rendered from."""
    from scripts.beat_metrics import exported_positions, match_events, motion_events, score_motion
    from scripts.tts_phase_null import beats_for
    meta = next(r for r in json.loads((fd.REPORTS / 'test_time_search/rendered_videos.json').read_text()) if r['song'] == CLIP)
    beats, stop = beats_for(meta['panel'], CLIP)
    music = np.flatnonzero(beats[:stop] > 0.5)
    music = music[music >= 8]
    tracks = []
    for label, shown, colour in STRIP_PANELS:
        raw = np.load(fd.ROOT / meta['sources'][meta['labels'].index(label)], allow_pickle=False)
        positions = exported_positions(raw)
        events = motion_events(positions)
        events = events[(events >= 8) & (events < stop)]
        hits = match_events(music, events, 6)
        tracks.append(dict(label=shown, colour=colour, positions=positions, events=events,
                           hit_beats={m for m, _ in hits}, hit_events={e for _, e in hits},
                           f1=score_motion(raw, beats, 8, stop, full=True)['f1_100ms']))
    return meta, music, stop, tracks


def _video_frame(video, seconds, index, panels=4):
    """Fallback when the rollout arrays are not on disk: crop one panel of the review video with ffmpeg."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'frame.png'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{seconds:.4f}', '-i', str(video), '-frames:v', '1',
                        str(out)], check=True)
        image = Image.open(out).convert('RGB')
    width = image.width // panels
    return image.crop((index * width, 26, (index + 1) * width, image.height - 30))


def _skeleton(ax, joints, cx, cy, scale, colour):
    xy = (joints[:, :2] - joints[0, :2]) * scale
    for a, b in EDGES:
        ax.plot([cx + xy[a, 0], cx + xy[b, 0]], [cy + xy[a, 1], cy + xy[b, 1]], color=colour, lw=2.0, solid_capstyle='round',
                zorder=4)
    ax.plot(cx + xy[:, 0], cy + xy[:, 1], 'o', ms=2.6, color=INK, zorder=5)


def fig6_hypothesis_elimination_summary():
    fig = plt.figure(figsize=size(15.5, 11.2, 0.9))
    top = fig.add_axes([0.02, 0.475, 0.96, 0.5])
    top.set_xlim(0, 150)
    top.set_ylim(0, 56)
    top.axis('off')

    cols = [(0, 39), (39.8, 39), (79.6, 49.5), (129.9, 20.1)]
    heads = ['Hypothesis: RL fails because...', 'Decisive test', 'Evidence', 'Verdict']
    for (x, w), head in zip(cols, heads):
        top.add_patch(Rectangle((x, 50.3), w, 5.2, fc=INK, ec='none'))
        top.text(x + 1.4, 52.9, head, color='white', fontsize=12.6, fontweight='bold', va='center')
    rows = [
        ('1', 'the 133 ms VQ-VAE tokenizer\ndestroys beat timing',
         'Score human dances before and\nafter VQ encode / decode',
         f'Median event shift {H["vq.event_shift_ms"]:.0f} ms; F1 cost {sig(H["vq.adapt.f1_cost"])} over '
         f'{int(H["human_vq.adapt.n"])} clips;\nVQ humans still beat the phase null by {sig(H["human_vq.adapt.gain"])}',
         'RULED OUT'),
        ('2', 'the frozen prior contains no\nphase-locked dances',
         'Steer the frozen policy with\ncausal SMC, no weight updates',
         f'SMC-8 reaches {H["tts.smc8.aist.f1"]:.3f} (AIST++) and {H["tts.smc8.fd.f1"]:.3f} (FineDance-12);\n'
         f'{int(H["tts.smc8.aist.wins"])}/{int(H["tts.smc8.aist.n"])} and {int(H["tts.smc8.fd.wins"])}/{int(H["tts.smc8.fd.n"])} '
         f'songs improve', 'RULED OUT'),
        ('3', 'online RL gradients are too noisy\n(critic, terminal reward, variance)',
         'Track PPO on its training songs; then\ngive one song all 1,536 rollouts',
         f'Spread over 76 contexts PPO keeps {100 * H["rlvs.ppo.share"]:.0f}% of its best-of-8.\n'
         f'On one song it locks ({sig(H["oc.study2.gain"])}); held-out songs gain {sig(H["oc.study2.heldout_gain"])}',
         'PARTLY TRUE'),
        ('4', 'the frozen music encoder and trunk\ncannot read beat phase',
         'Head-only vs unfrozen music_trans\n+ LoRA on gpt_base, same teacher',
         f'Identical causal locking on seen songs: {sig(H["exit_sft_head.seen.gain"])} vs '
         f'{sig(H["exit_sft_repr.seen.gain"])};\nidentical null transfer to unseen songs', 'RULED OUT'),
        ('5', 'training-time RL collapses\nmovement diversity',
         'Re-measure diversity with 8 CRN\ndraws per prompt instead of 3',
         f'RL policies keep {H["rl.aist.speed_pct_min"]:.0f}\u2013{H["rl.aist.speed_pct_max"]:.0f}% of Frozen speed diversity and\n'
         f'{H["rl.aist.pose_pct_min"]:.0f}\u2013{H["rl.aist.pose_pct_max"]:.0f}% of pose diversity; the 3-draw drop was noise',
         'REFUTED'),
    ]
    row_h = 7.9
    for i, (num, hyp, test, evidence, verdict) in enumerate(rows):
        y = 50.3 - (i + 1) * row_h
        fill = WASH if i % 2 == 0 else 'white'
        for x, w in cols:
            top.add_patch(Rectangle((x, y), w, row_h - 0.5, fc=fill, ec=RULE, lw=0.8))
        top.text(2.6, y + (row_h - 0.5) / 2, num, fontsize=21, fontweight='bold', color=MUTED, va='center', ha='center')
        top.text(5.6, y + (row_h - 0.5) / 2, hyp, fontsize=12, fontweight='bold', va='center', linespacing=1.22)
        top.text(cols[1][0] + 1.4, y + (row_h - 0.5) / 2, test, fontsize=11.5, va='center', linespacing=1.22)
        top.text(cols[2][0] + 1.4, y + (row_h - 0.5) / 2, evidence, fontsize=11.3, va='center', linespacing=1.22)
        chip = OI['green'] if verdict == 'PARTLY TRUE' else C['smc']
        cx, cw = cols[3]
        top.add_patch(FancyBboxPatch((cx + 2.2, y + 1.9), cw - 4.4, row_h - 4.3, boxstyle='round,pad=0,rounding_size=1.4',
                                     fc=chip, ec='none', zorder=3))
        top.text(cx + cw / 2, y + (row_h - 0.5) / 2, verdict, color='white', fontsize=12.2, fontweight='bold', ha='center',
                 va='center', zorder=4)
    y = 50.3 - 6 * row_h - 0.6
    top.add_patch(FancyBboxPatch((0, y - 1.3), 150, row_h + 0.7, boxstyle='round,pad=0,rounding_size=1.0', fc='#EAF4EE',
                                 ec=OI['green'], lw=1.8))
    top.text(2.2, y + 4.3, 'What is left:', fontsize=13.5, fontweight='bold', color='#00694E', va='center')
    top.text(17.3, y + 4.3, f'a sample-hungry policy gradient (3), then generalization from '
             f'{int(H["exit.teacher.songs"])} songs: PPO and distilled students lock only on music they trained on.',
             fontsize=12, fontweight='bold', va='center')
    top.text(2.2, y + 0.9, f'What works today: song-local control as inference. Causal SMC-8 optimizes the verifier on the '
             f'test song itself ({sig(H["tts.smc8.aist.d_f1"])} AIST++, {sig(H["tts.smc8.fd.d_f1"])} FineDance-12), '
             f'so nothing has to generalize.', fontsize=11.2, va='center', color=INK)

    # ---- keyframe strip -----------------------------------------------------------------------------------------
    ax = fig.add_axes([0.02, 0.035, 0.96, 0.385])
    ax.axis('off')
    try:
        meta, music, stop, tracks = _clip_tracks()
    except Exception as error:                      # arrays missing: show cropped video frames instead
        print(f'  keyframe strip: falling back to video frames ({error})')
        meta = next(r for r in json.loads((fd.REPORTS / 'test_time_search/rendered_videos.json').read_text()) if r['song'] == CLIP)
        times = np.linspace(1.5, 5.0, 8)
        ax.set_xlim(0, 8.6)
        ax.set_ylim(0, 3)
        for r, (label, shown, colour) in enumerate(STRIP_PANELS):
            ax.text(0.02, 2.5 - r, shown, fontsize=12.5, fontweight='bold', color=colour, va='center')
            for k, t in enumerate(times):
                image = _video_frame(fd.ROOT / meta['video'], t, meta['labels'].index(label))
                ax.imshow(image, extent=(0.85 + k * 0.95, 0.85 + k * 0.95 + 0.9, 2.1 - r, 2.95 - r), zorder=2, aspect='auto')
        ax.set_title('Review-clip keyframes (rollout arrays not on disk; beats not annotated)', loc='left')
        save(fig, 'fig6_hypothesis_elimination_summary')
        return

    first = int(np.searchsorted(music, 8 + 120))     # fixed rule: the first 9 beats after 2 s of scored motion
    window = music[first:first + 9]
    t0, t1 = window[0] - 11, window[-1] + 11
    ax.set_xlim(t0 - 40, t1 + 2)
    ax.set_ylim(-0.62, 3.42)
    span = max(float(np.percentile(np.abs(t['positions'][t0:t1, :, :2] - t['positions'][t0:t1, :1, :2]), 99.5)) for t in tracks)
    xpix = ax.get_window_extent().width / (ax.get_xlim()[1] - ax.get_xlim()[0])
    ypix = ax.get_window_extent().height / (ax.get_ylim()[1] - ax.get_ylim()[0])
    sy = 0.36 / span                                  # data-y units per decoder unit
    for beat in window:
        ax.add_patch(Rectangle((beat - 6, -0.1), 12, 3.1, fc='#ECEFF2', ec='none', zorder=0))
        ax.plot([beat, beat], [-0.1, 3.0], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=1)
        ax.text(beat, 3.1, f'{(beat - 8) / 60:.2f} s', ha='center', va='bottom', fontsize=10.4, color=MUTED)
    ax.text(t0 - 39, 3.1, 'music beat at', ha='left', va='bottom', fontsize=10.4, color=MUTED)
    for r, track in enumerate(tracks):
        base = 2.0 - r
        ax.plot([t0, t1], [base + 0.07, base + 0.07], color=RULE, lw=1.0, zorder=1)
        for beat in window:
            joints = track['positions'][beat]
            xy = (joints[:, :2] - joints[0, :2]) * sy
            cx, cy = beat, base + 0.56
            for a, b_ in EDGES:
                ax.plot([cx + xy[a, 0] * ypix / xpix, cx + xy[b_, 0] * ypix / xpix], [cy + xy[a, 1], cy + xy[b_, 1]],
                        color=track['colour'], lw=2.1, solid_capstyle='round', zorder=4)
            ax.plot(cx + xy[:, 0] * ypix / xpix, cy + xy[:, 1], 'o', ms=2.4, color=INK, zorder=5)
        for event in track['events']:
            if t0 <= event <= t1:
                hit = int(event) in track['hit_events']
                ax.plot(event, base + 0.07, marker='o', ms=10.5, mfc=C['hit'] if hit else 'white',
                        mec=C['hit'] if hit else MUTED, mew=1.8, zorder=6)
        in_window = [int(bb) in track['hit_beats'] for bb in window]
        ax.text(t0 - 39, base + 0.62, track['label'], fontsize=13.5, fontweight='bold', color=track['colour'], va='center')
        ax.text(t0 - 39, base + 0.36, f'clip F1@100 = {track["f1"]:.2f}', fontsize=11, color=INK, va='center')
        ax.text(t0 - 39, base + 0.14, f'{sum(in_window)} of {len(window)} beats hit here', fontsize=11, color=MUTED, va='center')
    handles = [Line2D([], [], marker='o', ls='', ms=10, mfc=C['hit'], mec=C['hit'], mew=1.8, label='motion beat within 100 ms of a music beat (hit)'),
               Line2D([], [], marker='o', ls='', ms=10, mfc='white', mec=MUTED, mew=1.8, label='motion beat off the music beat'),
               Patch(fc='#ECEFF2', ec='none', label='music beat \u00b1 100 ms'),
               Line2D([], [], ls='-', lw=2.1, color=MUTED, label='pose at the music beat')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.56, -0.02), ncol=4, fontsize=11, columnspacing=1.6,
              handletextpad=0.5)
    panel = 'FineDance-12, zero-shot' if meta['panel'] == 'finedance_test' else 'AIST++ reserved test'
    fig.text(0.02, 0.432, f'Same music, three generators: where do the motion beats land?   '
             f'Review clip {CLIP} ({panel}), start {meta["start"]}, run {meta["run"]}; one illustrative draw per method.',
             fontsize=13, fontweight='bold', va='center')
    save(fig, 'fig6_hypothesis_elimination_summary')


FIGS = {'fig1': fig1_method_overview, 'fig2': fig2_evaluation_illusion_and_ceiling, 'fig3': fig3_exit_generalization_bottleneck,
        'fig4': fig4_smc_scaling_and_guardrails, 'fig5': fig5_musicality_and_ood_mechanism,
        'fig6': fig6_hypothesis_elimination_summary}

if __name__ == '__main__':
    wanted = sys.argv[1:] or list(FIGS)
    for key in wanted:
        FIGS[key]()
