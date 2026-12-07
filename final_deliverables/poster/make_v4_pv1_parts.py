"""Split v3_pv1 into a beat diagram and a two-solver schematic for poster v4.
Does not write to or modify v3_pv1_method.pdf. Numbers come from headline().
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import final_figures as ff  # noqa: E402
from scripts.final_poster_figures_v3 import (  # noqa: E402
    BASE, SMALL, BLUE, RED, MUTED, INK, GREEN, BLUE_WASH, RED_WASH,
    card, node, arrow, H, plt, Rectangle, np, sig,
)

OUT = Path(__file__).resolve().parent


def save_local(fig, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=110 if suffix == 'png' else None,
                    bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f'wrote {OUT / name}.png / .pdf')


def pv1_beats():
    fig = plt.figure(figsize=(10.9, 3.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 109)
    ax.set_ylim(80.6, 114.0)
    ax.axis('off')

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
    save_local(fig, 'v4_pv1_beats')


def pv1_solvers(b_title='Steering the Frozen Policy', out='v4_pv1_solvers', simple=False):
    """simple=True: video-deck version. Plain-language SMC text, no lookahead twist, shorter B box."""
    # A and B share BOX_W, wide enough that the bold 6-methods line sits fully inside A.
    BOX_W = 146.0
    ylo = 2.6 if simple else -8.2
    fig = plt.figure(figsize=(10.9 * BOX_W / 109.0, 8.25 * (74.6 - ylo) / 82.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, BOX_W)
    ax.set_ylim(ylo, 74.6)
    ax.axis('off')
    K, Hc = int(H['smc.K']), int(H['smc.H'])
    sx = BOX_W / 109.0

    def X(x):
        return x * sx

    top = 73.2
    card(ax, 0, top - 31.0, BOX_W, 31.0, BLUE_WASH, BLUE)
    ax.text(X(3.5), top - 4.4, 'A', fontsize=40, fontweight='bold', color=BLUE, va='center')
    ax.text(X(10.5), top - 4.4, 'Train an Online RL Policy', fontsize=26, fontweight='bold', color=BLUE, va='center')
    ny = top - 18.2
    node(ax, X(3.5), ny, X(17), 8, 'music', ec=MUTED)
    node(ax, X(29), ny, X(27), 8, r'policy $\pi_\theta$', ec=BLUE, color=BLUE)
    node(ax, X(65), ny, X(17), 8, 'dance', ec=MUTED)
    node(ax, X(91), ny, X(14), 8, 'R', ec=INK, fc='#FFF4D6')
    for x0, x1 in ((20.5, 29), (56, 65), (82, 91)):
        arrow(ax, (X(x0), ny + 4), (X(x1 - 0.4), ny + 4))
    arrow(ax, (X(98), ny + 8), (X(44), ny + 8.3), color=BLUE, rad=0.15, lw=3.4)
    ax.text(X(105.5), top - 3.8, r'policy gradient: update $\theta$', fontsize=SMALL-1, color=BLUE, ha='right', va='center', fontweight='bold')
    ax.text(X(3.5), ny - 4.4, r'$\max_\theta\ \ \mathrm{E}_{x\sim\pi_\theta}[\,R(x)\,]\ -\ \beta\,\mathrm{KL}(\pi_0\,\|\,\pi_\theta)$',
            fontsize=26, va='center', color=BLUE)
    ax.text(X(105.5), ny - 4.4, 'forward-KL anchor', fontsize=SMALL - 1, color=INK, va='center', ha='right')
    ax.text(X(3.5), ny - 9.8, '6 methods: PPO, actor-critic (GAE), AWR, DPO, Expert Iteration, musicality RL',
            fontsize=SMALL, fontweight='bold', color=INK, va='center')

    bt = top - 31.0 - 2.2
    bh = 36.0 if simple else 46.2
    card(ax, 0, bt - bh, BOX_W, bh, RED_WASH, RED)
    ax.text(X(3.5), bt - 4.4, 'B', fontsize=40, fontweight='bold', color=RED, va='center')
    ax.text(X(10.5), bt - 4.4, b_title, fontsize=28, fontweight='bold', color=RED, va='center')
    cy = bt - 17.6
    node(ax, X(3.5), cy, X(23), 10, 'frozen\npolicy $\\pi_0$', ec=MUTED, color=INK, size=23)
    rows = np.linspace(cy + 9.6, cy + 0.4, 8)
    x0, xa, xb, x1 = X(30), X(49), X(68), X(86)
    dead_a, dead_b = {2: 1, 5: 4, 7: 6}, {0: 1, 3: 4, 6: 4}
    for i, y in enumerate(rows):
        ax.plot([x0, xa], [y, y], color=RED, lw=3.0, solid_capstyle='round', zorder=3)
        if i in dead_a:
            ax.plot(xa, y, 'x', ms=14, mew=3.2, color=INK, zorder=6)
            ax.plot([xa, xa + X(4.5)], [rows[dead_a[i]], y], color=RED, lw=3.0, zorder=3)
            ax.plot([xa + X(4.5), xb], [y, y], color=RED, lw=3.0, zorder=3)
        else:
            ax.plot([xa, xb], [y, y], color=RED, lw=3.0, zorder=3)
        if i in dead_b:
            ax.plot(xb, y, 'x', ms=14, mew=3.2, color=INK, zorder=6)
            ax.plot([xb, xb + X(4.5)], [rows[dead_b[i]], y], color=RED, lw=3.0, zorder=3)
            ax.plot([xb + X(4.5), x1], [y, y], color=RED, lw=3.0, zorder=3)
        else:
            ax.plot([xb, x1], [y, y], color=RED, lw=3.0, zorder=3)
    mid = cy + 5.0
    arrow(ax, (X(26.5), mid), (X(29.6), mid))
    node(ax, X(91), cy, X(14), 10, 'R', ec=INK, fc='#FFF4D6')
    arrow(ax, (X(86.4), mid), (X(90.6), mid))
    if simple:
        ax.text(X(3.5), cy - 3.8, f'{K} dances grow in parallel. Every {Hc} tokens: score each with R,',
                fontsize=SMALL, va='center', color=INK)
        ax.text(X(3.5), cy - 8.2, 'copy the on-beat ones, drop the off-beat ones (×). Keep the best one.',
                fontsize=SMALL, va='center', color=INK)
        ax.text(X(3.5), cy - 13.2, r'targets  $\pi^*(x)\ \propto\ \pi_0(x)\,e^{\eta R(x)}$', fontsize=26, va='center', color=RED)
        ax.text(X(105.5), cy - 13.2, 'frozen weights, no training', fontsize=SMALL, va='center', ha='right', color=INK)
    else:
        ax.text(X(3.5), cy - 3.6, f'{K} particles. Every {Hc} tokens: reweight by $e^{{\\eta\\,\\Delta R}}$, resample (×) if ESS < K/2',
                fontsize=SMALL, va='center', color=INK)
        ax.text(X(3.5), cy - 8.4, r'targets  $\pi^*(x)\ \propto\ \pi_0(x)\,e^{\eta R(x)}$', fontsize=26, va='center', color=RED)
        ax.text(X(105.5), cy - 8.4, 'frozen weights, no training', fontsize=SMALL, va='center', ha='right', color=INK)
        ax.text(X(3.5), cy - 12.6, r'the maximizer of $\mathrm{E}_{\pi}[R]-\frac{1}{\eta}\mathrm{KL}(\pi\,\|\,\pi_0)$ (reverse KL)',
                fontsize=SMALL, va='center', color=INK)
        delay = int(H['decoder.delay_frames'])
        gain = sig(H['tts.look_vs_strict.aist'])
        ax.text(X(3.5), cy - 17.4, f'Our lookahead twist: a beat is final only {delay} frames after it is',
                fontsize=SMALL, fontweight='bold', color=INK, va='center')
        ax.text(X(3.5), cy - 21.4, f'generated, so score each new chunk right away:  {gain} F1 (AIST++)',
                fontsize=SMALL, fontweight='bold', color=INK, va='center')
        ax.text(X(3.5), cy - 25.4, 'Returns the best particle.',
                fontsize=SMALL, fontweight='bold', color=INK, va='center')
    save_local(fig, out)


if __name__ == '__main__':
    pv1_beats()
    pv1_solvers()
    # Video deck (slide 4): same figure, with B named as SMC.
    pv1_solvers('Steering the Frozen Policy with Sequential Monte Carlo (SMC)', 'v4_pv1_solvers_video', simple=True)
