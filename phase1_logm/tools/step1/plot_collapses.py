#!/usr/bin/env python
"""Step 1 at 400 epochs (T69, T70): where each run collapses, and what its median model is.

One row per run, in two blocks: the seeds of the failure rate (T70, 400 epochs), sorted by their
number of collapses after start-up; then the seeds rerun at 400 epochs (T69), each beside its
1300-epoch run of step 1, which has the same spectra and starting network.

  left:  a tick at each held-out collapse (a log ratio below 0), on the fraction of training (the
         epoch divided by the schedule's epochs), so that both schedules line up. Shaded per row:
         the start-up (the first 5%), the cool-down's first half, and the plateau (its second half),
         both as src/utils/plateau.py defines them. At the right end, the collapses after start-up.
  right: the median model of the plateau, in times Chebyshev with the same number of matrix
         products; a dot if the run is usable, a cross if not (the rule of src/utils/plateau.py).

The verdicts come from phase1_logm/tools/report_backbones.py; only the held-out evaluations of every
epoch are read here, with its pattern.

    python phase1_logm/tools/step1/plot_collapses.py [--rate DIR] [--rerun DIR] [--long DIR] [--out PNG]

The defaults are the copies of 2 November: --rate job_summary/2026-11-02/t70_rate, --rerun
job_summary/2026-11-02/t69_rerun, --long job_summary/2026-10-30/step1_logs, and --out
phase1_logm/results/step1_reliability_400.png. A rerun is paired with the --long log of the same
seed (quadratic_seed_<S>_stdout.log).
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'phase1_logm', 'tools'))
from report_backbones import HELD, read_run  # the rule's verdict and the held-out pattern, defined once

STARTUP = 0.05    # the start-up: the first 5% of the schedule

# colours: one hue for the runs, the palette's second categorical slot as the accent on the one run
# that is not usable; chart chrome as in plot_step1.py
RUN, ACCENT = '#2a78d6', '#eb6834'
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
TRACK, PHASE, PLATEAU = '#f3f2ee', '#e6e5df', '#d7d6ce'   # the row, the start-up and first half of the cool-down, the plateau


def load(path, label):
    """One run: its held-out collapses as fractions of training, and the rule's verdict."""
    held = {}
    with open(path, errors='ignore') as f:
        for line in f:
            m = HELD.search(line)
            if m:
                held[int(m.group(1))] = float(m.group(2))
    n = max(held) + 1                      # the copies are of finished runs: one evaluation per epoch
    v = read_run(path)
    collapses = [e for e in sorted(held) if held[e] < 0]
    return dict(label=label, epochs=n, collapses=[e / n for e in collapses],
                after=sum(e >= STARTUP * n for e in collapses), cooldown=v['cooldown_first_epoch'] / n,
                plateau=v['first_epoch'] / n, ratio=v['median_held_out'] / v['cheb'], usable=v['usable'])


def seed_of(path):
    return int(re.search(r'seed_(\d+)', path).group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--rate', default=os.path.join(ROOT, 'job_summary', '2026-11-02', 't70_rate'))
    ap.add_argument('--rerun', default=os.path.join(ROOT, 'job_summary', '2026-11-02', 't69_rerun'))
    ap.add_argument('--long', default=os.path.join(ROOT, 'job_summary', '2026-10-30', 'step1_logs'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_reliability_400.png'))
    a = ap.parse_args()

    rate = [load(p, 'seed %d' % seed_of(p)) for p in glob.glob(os.path.join(a.rate, 'quadratic_*stdout.log'))]
    rate.sort(key=lambda r: (r['after'], int(r['label'].split()[1])))
    pairs = []
    for p in sorted(glob.glob(os.path.join(a.rerun, 'quadratic_*stdout.log')), key=seed_of):
        long_log = os.path.join(a.long, 'quadratic_seed_%d_stdout.log' % seed_of(p))
        for q in ([long_log] if os.path.exists(long_log) else []) + [p]:
            r = load(q, 'seed %d' % seed_of(q))
            r['label'] += ', %d epochs' % r['epochs']
            pairs.append(r)

    # rows from the top: a header, the failure rate, a gap, a header, the pairs
    blocks = [('The failure rate (T70): %d seeds at 400 epochs, sorted by their collapses after start-up' % len(rate), rate),
              ('The same spectra and starting network at both schedules (T69)', pairs)]
    rows, headers, y = [], [], 0
    for title, runs in blocks:
        headers.append((y, title))
        for r in runs:
            y += 1
            rows.append((y, r))
        y += 2
    bottom = y - 1.5

    plt.rcParams['font.family'] = 'sans-serif'
    fig, (ax, ax_m) = plt.subplots(1, 2, figsize=(14, 9.6), sharey=True, gridspec_kw=dict(width_ratios=[4.6, 1], wspace=0.16))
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
    for y, r in rows:
        colour = RUN if r['usable'] else ACCENT
        for x0, x1, fill in ((0, 1, TRACK), (0, STARTUP, PHASE), (r['cooldown'], r['plateau'], PHASE), (r['plateau'], 1, PLATEAU)):
            ax.add_patch(Rectangle((x0, y - 0.38), x1 - x0, 0.76, facecolor=fill, edgecolor='none', zorder=0))
        ax.vlines(r['collapses'], y - 0.3, y + 0.3, color=colour, linewidth=1.1, zorder=2)
        ax.text(1.012, y, '%d' % r['after'], color=INK if r['after'] else MUTED, fontsize=8.5, va='center',
                transform=ax.get_yaxis_transform())
    ax.text(1.012, -0.95, 'after\nstart-up', color=INK2, fontsize=8, va='bottom', transform=ax.get_yaxis_transform())
    for y, title in headers:
        ax.text(0, y, title, color=INK, fontsize=9.5, va='center', weight='bold')
    first = rows[0][1]                        # every run has its phases at the same fractions, to 0.001
    for x0, x1, name in ((0, STARTUP, 'start-up'), (first['cooldown'], first['plateau'], 'cool-down'), (first['plateau'], 1, 'plateau')):
        ax.text((x0 + x1) / 2, -0.95, name, color=INK2, fontsize=8, ha='center', va='bottom')
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.set_xlabel('fraction of training (epoch divided by the schedule\'s epochs)', color=INK2, fontsize=9.5)
    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([r['label'] for _, r in rows])

    # right: the median model of the plateau, in times Chebyshev
    ax_m.grid(axis='x', color=GRID, linewidth=0.8)
    ax_m.set_axisbelow(True)
    ax_m.axvline(1, color=INK2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    ax_m.text(1.25, -0.95, 'Chebyshev', color=INK2, fontsize=8, va='bottom')
    for y, r in rows:
        if r['usable']:
            ax_m.scatter([r['ratio']], [y], s=42, color=RUN, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        else:
            ax_m.scatter([r['ratio']], [y], s=60, color=ACCENT, marker='x', linewidth=2, zorder=3)
            ax_m.text(r['ratio'] + 0.9, y, 'not usable: %.1f' % r['ratio'], color=INK, fontsize=8.5, va='center')
    ax_m.set_xlim(0, 14.5)
    ax_m.xaxis.set_major_locator(FixedLocator([1, 5, 10]))
    ax_m.set_xlabel('median model of the plateau,\ntimes Chebyshev', color=INK2, fontsize=9.5)

    usable = sum(r['usable'] for r in rate)
    collapsing = sum(r['after'] > 0 for r in rate)
    handles = [Line2D([], [], color=RUN, linewidth=1.5, label='a held-out collapse (log ratio below 0)'),
               Patch(facecolor=PLATEAU, edgecolor='none', label='plateau: second half of the cool-down, where the rule judges'),
               Line2D([], [], color=RUN, marker='o', linestyle='none', markersize=6, label='usable'),
               Line2D([], [], color=ACCENT, marker='x', linestyle='none', markersize=7, markeredgewidth=2, label='not usable')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.12, 0.9), ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=INK2, handlelength=1.8)
    fig.text(0.12, 0.985, 'Step 1 at 400 epochs: %d of %d seeds usable, though %d collapse after start-up'
             % (usable, len(rate), collapsing), fontsize=13, color=INK, weight='bold', va='top')
    fig.text(0.12, 0.955, 'Each tick is a collapse, a held-out evaluation whose log ratio is below 0; the start-up is the first 5% of '
             'training. Every collapse ends before the plateau,\nexcept at 1300 epochs for seed 6000. Right: each run\'s median '
             'model of the plateau, in times Chebyshev with the same 10 matrix products.', fontsize=9.5, color=INK2, va='top',
             linespacing=1.5)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.835, bottom=0.08)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print('written', a.out)


if __name__ == '__main__':
    main()
