#!/usr/bin/env python
"""Step 1 with and without the cond penalty: where each run collapses, and what its median model is.

Same seeds and 1300 epochs, two losses: log_ratio_exp_cond_8 (step 1's: L_obj + L_reg + L_struct, the cond(P)
penalty) and log_ratio_exp (L_obj + L_reg; phase1_logm/results/step1_loss_balance.md). The question: does
taking the penalty out make training less stable? One row per run, the two runs of a seed one above the
other, in two blocks (linear arm, quadratic arm). Written by the head on 4 November.

  left:  a tick at each held-out collapse (a log ratio below 0), on the fraction of training. Shaded per row:
         the start-up (the first 5%), the cool-down's first half and the plateau, as in plot_collapses.py.
         At the right end, the collapses after start-up.
  right: the median model of the plateau, in times Chebyshev of degree 10 (the trainer's reference), on a
         log scale; a dot if the run is usable, a cross if not (src/utils/plateau.py's rule, read by
         report_backbones.py). Dashed: Chebyshev of degree 11, the linear arm's ceiling (1.19 times), and the
         compositions of degree 63 and 124 at the same 10 products (29.1 and 91.3 times), all on Part A's draw
         (phase1_logm/results/step1_matrix_product_baselines.md).

    python phase1_logm/tools/step1/plot_loss_pairs.py [--with-linear DIR] [--without-linear DIR]
        [--with-quadratic DIR] [--without-quadratic DIR] [--out PNG]

The defaults: job_summary/2026-10-30/step1_logs, job_summary/2026-11-03/l1300_nocond,
job_summary/2026-11-03/q1300, job_summary/2026-11-03/q1300_nocond, and
phase1_logm/results/step1_cond_penalty_collapses.png. A run missing from its folder is an empty row,
"not copied yet".
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_collapses import (AXIS, GRID, INK, INK2, MUTED, PHASE, PLATEAU, ROOT, STARTUP, SURFACE, TRACK,  # noqa: E402
                            load, seed_of)
from report_backbones import read_run  # noqa: E402  (on the path once plot_collapses is imported)

# the reference palette's first two categorical slots (a validated pair): the new loss in slot 1
WITHOUT, WITH = '#2a78d6', '#eb6834'
CHEB11, COMP63, COMP124 = 14.23 / 11.98, 349.1 / 11.98, 1094.2 / 11.98   # Part A's means, in times Chebyshev of degree 10


def logs(d, arm):
    return {seed_of(p): p for p in glob.glob(os.path.join(d, '%s_*stdout.log' % arm))}


def run(path):
    """plot_collapses.load's summary of a run, with the median model's held-out score."""
    r = load(path, '')
    r['score'] = read_run(path)['median_held_out']
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    js = os.path.join(ROOT, 'job_summary')
    ap.add_argument('--with-linear', default=os.path.join(js, '2026-10-30', 'step1_logs'))
    ap.add_argument('--without-linear', default=os.path.join(js, '2026-11-03', 'l1300_nocond'))
    ap.add_argument('--with-quadratic', default=os.path.join(js, '2026-11-03', 'q1300'))
    ap.add_argument('--without-quadratic', default=os.path.join(js, '2026-11-03', 'q1300_nocond'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_cond_penalty_collapses.png'))
    a = ap.parse_args()

    # rows from the top: per arm a header, then per seed the run with the penalty and the run without
    rows, headers, y = [], [], 0
    for arm, title, d_with, d_without in (('linear', 'Linear arm (P of degree 11)', a.with_linear, a.without_linear),
                                          ('quadratic', 'Quadratic arm', a.with_quadratic, a.without_quadratic)):
        w, wo = logs(d_with, arm), logs(d_without, arm)
        headers.append((y, title))
        for seed in sorted(set(w) | set(wo)):
            for path, loss, colour in ((w.get(seed), 'with the penalty', WITH), (wo.get(seed), 'without', WITHOUT)):
                y += 1
                rows.append((y, 'seed %d, %s' % (seed, loss), colour, run(path) if path else None))
        y += 2
    bottom = y - 1.5
    done = [r for _, _, _, r in rows if r]

    plt.rcParams['font.family'] = 'sans-serif'
    fig, (ax, ax_m) = plt.subplots(1, 2, figsize=(14, 2.2 + 0.42 * y), sharey=True,
                                   gridspec_kw=dict(width_ratios=[4.2, 2.0], wspace=0.16))
    fig.patch.set_facecolor(SURFACE)
    for axis in (ax, ax_m):
        axis.set_facecolor(SURFACE)
        for side in ('top', 'right', 'left'):
            axis.spines[side].set_visible(False)
        axis.spines['bottom'].set_color(AXIS)
        axis.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8.5, length=0, axis='y')
        axis.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8.5, axis='x')
    ax.set_ylim(bottom, -1.2)

    # left: one strip per run, its phases shaded, a tick at each collapse
    for y, _, colour, r in rows:
        if r is None:
            ax.add_patch(Rectangle((0, y - 0.38), 1, 0.76, facecolor=TRACK, edgecolor='none', zorder=0))
            ax.text(0.5, y, 'not copied yet', color=MUTED, fontsize=8.5, ha='center', va='center')
            continue
        for x0, x1, fill in ((0, 1, TRACK), (0, STARTUP, PHASE), (r['cooldown'], r['plateau'], PHASE), (r['plateau'], 1, PLATEAU)):
            ax.add_patch(Rectangle((x0, y - 0.38), x1 - x0, 0.76, facecolor=fill, edgecolor='none', zorder=0))
        ax.vlines(r['collapses'], y - 0.3, y + 0.3, color=colour, linewidth=1.1, zorder=2)
        ax.text(1.012, y, '%d' % r['after'], color=INK if r['after'] else MUTED, fontsize=8.5, va='center',
                transform=ax.get_yaxis_transform())
    ax.text(1.012, -0.95, 'after\nstart-up', color=INK2, fontsize=8, va='bottom', transform=ax.get_yaxis_transform())
    for y, title in headers:
        ax.text(0, y, title, color=INK, fontsize=9.5, va='center', weight='bold')
    first = done[0]                           # every run has its phases at the same fractions, to 0.001
    for x0, x1, name in ((0, STARTUP, 'start-up'), (first['cooldown'], first['plateau'], 'cool-down'), (first['plateau'], 1, 'plateau')):
        ax.text((x0 + x1) / 2, -0.95, name, color=INK2, fontsize=8, ha='center', va='bottom')
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.set_xlabel('fraction of training (epoch divided by 1300)', color=INK2, fontsize=9.5)
    ax.set_yticks([y for y, _, _, _ in rows])
    ax.set_yticklabels([label for _, label, _, _ in rows])

    # right: the median model of the plateau, in times Chebyshev of degree 10, with its held-out score
    ax_m.set_xscale('log')
    ax_m.grid(axis='x', color=GRID, linewidth=0.8)
    ax_m.set_axisbelow(True)
    for x, name in ((CHEB11, 'Cheb.\ndeg. 11'), (COMP63, 'comp.\ndeg. 63'), (COMP124, 'comp.\ndeg. 124')):
        ax_m.axvline(x, color=INK2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax_m.text(x, -0.95, name, color=INK2, fontsize=7.5, ha='center', va='bottom')
    for y, _, colour, r in rows:
        if r is None:
            continue
        if r['usable']:
            ax_m.scatter([r['ratio']], [y], s=42, color=colour, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            note = '%.1f' % r['score']
        else:
            ax_m.scatter([r['ratio']], [y], s=60, color=colour, marker='x', linewidth=2, zorder=3)
            note = 'not usable: %.1f' % r['score']
        ax_m.text(r['ratio'] * 1.12, y, note, color=INK, fontsize=8.5, va='center')
    ax_m.set_xlim(0.5, 400)
    ax_m.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    ax_m.xaxis.set_minor_locator(NullLocator())
    ax_m.set_xticklabels(['1', '3', '10', '30', '100', '300'])
    ax_m.set_xlabel('median model of the plateau, times\nChebyshev degree 10 (log scale);\nbeside it, its held-out score', color=INK2, fontsize=9.5)

    def tally(colour):
        runs = [r for _, _, c, r in rows if r and c == colour]
        return sum(r['usable'] for r in runs), len(runs), sum(r['after'] > 0 for r in runs)

    handles = [Line2D([], [], color=WITH, linewidth=1.5, label="with the cond penalty (step 1's loss)"),
               Line2D([], [], color=WITHOUT, linewidth=1.5, label='without it'),
               Patch(facecolor=PLATEAU, edgecolor='none', label='plateau, where the rule judges'),
               Line2D([], [], color=INK2, marker='o', linestyle='none', markersize=6, label='usable'),
               Line2D([], [], color=INK2, marker='x', linestyle='none', markersize=7, markeredgewidth=2, label='not usable')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.13, 0.89), ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=INK2, handlelength=1.8)
    def scores(colour):
        s = [r['score'] for y, label, c, r in rows if r and c == colour and y > headers[1][0]]
        return (min(s), max(s)) if s else (float('nan'), float('nan'))

    u, n, c = tally(WITHOUT)
    u0, n0, c0 = tally(WITH)
    fig.text(0.13, 0.985, 'Step 1 without the cond penalty: the quadratic arm at %.0f to %.0f (with it: %.0f to %.0f)'
             % (scores(WITHOUT) + scores(WITH)), fontsize=13, color=INK, weight='bold', va='top')
    fig.text(0.13, 0.95, '%d of %d runs usable, %d with collapses after start-up (with the penalty: %d of %d, %d). The same '
             'seeds at 1300 epochs under the two losses.\nEach tick is a collapse, a held-out evaluation whose log ratio '
             'is below 0; the start-up is the first 5%% of training. Right: each run\'s median model of the plateau;\n'
             'dashed, on Part A\'s draw: Chebyshev of degree 11 and the compositions of degree 63 and 124, all at 10 '
             'matrix products.' % (u, n, c, u0, n0, c0), fontsize=9.5, color=INK2, va='top', linespacing=1.5)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.80, bottom=0.1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print('written', a.out)
    for y, label, _, r in rows:
        if r:
            print('%-30s collapses %3d, after start-up %3d, median %.2f (%.2f times Chebyshev), %s' % (
                label, len(r['collapses']), r['after'], r['score'], r['ratio'],
                'usable' if r['usable'] else 'NOT usable'))


if __name__ == '__main__':
    main()
