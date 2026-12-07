"""Poster v4 figures. Does not write or modify any v3_* figure.

    python scripts/final_poster_figures_v4.py

v4_pv4_phase_null: F1@100 minus each method's own shifted-beat phase null.
Every plotted value is from scripts.final_data.headline() / headline_numbers.json.
Output: final_deliverables/poster/v4_pv4_phase_null.pdf and v4_pv2_hero.pdf (and .png).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_data as fd
from scripts import final_figures as ff
from scripts.final_poster_figures_v3 import (
    INK, MUTED, BLUE, RED, GREEN, SKY, RULE, H, plt, np, sig,
    trained_gains, BASE,
)

OUT = Path(__file__).resolve().parents[1] / 'final_deliverables' / 'poster'

# trained single-pass policies on the 16-draw AIST++ reserved test (f1 − own null)
TRAINED = [
    ('bc_only', 'BC', H['bc_only.aist.gain']),
    ('awr_expanded', 'AWR', H['awr_expanded.aist.gain']),
    ('dpo_curated_demos', 'DPO+demo', H['dpo_curated_demos.aist.gain']),
    ('dpo_gated', 'Online DPO', H['dpo_gated.aist.gain']),
    ('ppo_causal_kl3', 'PPO', H['ppo_causal_kl3.aist.gain']),
    ('exit_sft_head', 'ExIt-SFT', H['exit_sft_head.aist.crn_f1'] - H['exit_sft_head.aist.crn_null']),
    ('exit_sft_repr', 'ExIt-SFT*', H['exit_sft_repr.aist.crn_f1'] - H['exit_sft_repr.aist.crn_null']),
    ('exit_dpo_head', 'ExIt-DPO', H['exit_dpo_head.aist.crn_f1'] - H['exit_dpo_head.aist.crn_null']),
]


def save_local(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=110 if suffix == 'png' else None,
                    bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f'wrote {OUT / name}.png / .pdf')


def pv4_phase_null():
    frozen = H['frozen.aist.crn_f1'] - H['frozen.aist.crn_null']
    human = H['human_vq.adapt.gain']
    smc = H['exit.teacher.gain']
    trained_vals = [g for _, _, g in TRAINED]

    fig, ax = plt.subplots(figsize=(10.6, 5.55))
    fig.subplots_adjust(left=0.18, right=0.98, top=0.92, bottom=0.30)
    ax.axhline(0.0, color=INK, lw=1.6, zorder=2)
    xs = [0, 1, 2, 3]
    # Frozen bar
    ax.bar([0], [frozen], width=0.62, color='#8A8F96', zorder=3)
    ax.plot(0, frozen, 'o', ms=14, color='#8A8F96', zorder=5)
    ax.text(0, 0.018, sig(frozen), ha='center', va='bottom', fontsize=24, fontweight='bold', color='#5C6166')
    # Trained: no misleading single bar; a span + dots at each policy
    lo, hi = min(trained_vals), max(trained_vals)
    ax.plot([1, 1], [lo, hi], color=BLUE, lw=6, solid_capstyle='round', zorder=3, alpha=0.35)
    rng = np.linspace(-0.16, 0.16, len(trained_vals))
    ax.scatter(1 + rng, trained_vals, s=90, color=BLUE, zorder=5, edgecolors='white', linewidths=0.8)
    ax.text(1, 0.028, f'all ≤ {sig(max(trained_vals))}', ha='center', va='bottom', fontsize=22,
            fontweight='bold', color=BLUE)
    # Humans
    ax.bar([2], [human], width=0.62, color=INK, zorder=3)
    ax.text(2, human + 0.008, sig(human), ha='center', va='bottom', fontsize=24, fontweight='bold', color=INK)
    # SMC
    ax.bar([3], [smc], width=0.62, color=RED, zorder=3)
    ax.text(3, smc + 0.008, sig(smc) + '†', ha='center', va='bottom', fontsize=24, fontweight='bold', color=RED)

    ax.set_xticks(xs)
    ax.set_xticklabels(['Frozen', 'Trained\npolicies', 'Humans\n(VQ, 105 clips)', 'SMC-8'], fontsize=22)
    ax.set_ylabel('F1 above shifted-beat chance', fontsize=22, labelpad=10)
    ax.set_ylim(-0.04, 0.28)
    ax.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.tick_params(axis='y', labelsize=20)
    ax.tick_params(axis='x', length=0, pad=6)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.grid(axis='y', color='#E3E6EA', zorder=0)
    ax.text(0.5, -0.28,
            'F1@100 above each method\'s own shifted-beat chance.  '
            'Frozen and trained: 8 AIST++ test songs, 16-draw CRN.\n'
            f'Humans: {int(H["human_vq.adapt.n"])} clips after VQ reconstruction.  '
            f'†SMC-8 null measured on the {int(H["exit.teacher.n"])}-dance training buffer '
            f'({int(H["exit.teacher.songs"])} songs).',
            transform=ax.transAxes, fontsize=15.5, color=MUTED, ha='center', va='top')
    save_local(fig, 'v4_pv4_phase_null')
    print('trained gains:', {n: round(g, 6) for n, _, g in TRAINED})
    print('frozen', frozen, 'human', human, 'smc', smc)



def pv2_hero(aist_what='unseen songs', out='v4_pv2_hero'):
    """Same hero as v3_pv2, plus a short in-figure ExIt note (no poster footnote).
    The video deck uses aist_what='held-out songs': AIST++ test songs are in Bailando++'s pretraining split."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 11.55), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.80, bottom=0.18, wspace=0.07)
    facets = (('aist', 'AIST++', f'{int(H["tts.smc8.aist.n"])} {aist_what}'),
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
    fig.text(0.99, 0.015, '*ExIt student, seed 42; seed 43: \u22120.004.', ha='right', va='bottom',
             fontsize=16, color=MUTED)
    save_local(fig, out)


if __name__ == '__main__':
    pv4_phase_null()
    pv2_hero()
