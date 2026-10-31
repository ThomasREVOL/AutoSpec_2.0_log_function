#!/usr/bin/env python
"""Step 1 (T59): the four training runs, epoch by epoch, in one figure.

Columns: the linear arm and the quadratic arm, each with its two seeds (the same seed means the
same training spectra, sketches and starting networks in both arms). Rows, sharing the epoch axis:

  1. the held-out log ratio: the log of AutoSpec's residual divided by the log of the degree-T
     Neumann residual, averaged over the held-out spectra. Higher is better; below 0 the residual
     exceeds 1 (a collapse). Symmetric log scale, so that collapses show. The shaded band is the
     plateau of the Phase 1 usability rule (src/utils/plateau.py, the second half of the cool-down),
     the dot each run's median model in it. The dashed line is Chebyshev with the same number of
     matrix products, on the exact interval.
  2. collapses: the number of held-out evaluations below 0 in each --bin epochs (50 by default),
     one bar per seed side by side; replicates drawn in one hue are stacked, one bar per bin.
  3. the training loss as logged (per epoch, the median of the logged values), log scale.
  4. the learning rate, the same schedule in every run.

    python phase1_logm/tools/step1/plot_step1.py [--root DIR] [--out PNG] [--title T] [--subtitle S]
                                                 [--reference VALUE --reference-label TEXT]

--root is searched for stdout.log files: the checkpoint folder on the cluster, or a copy of the logs
named like quadratic_seed_6000_stdout.log. There is one column per arm found. --reference draws a
horizontal line in the top row (another run's level, say). Up to three seeds get a hue each; more
seeds are replicates, drawn in one hue, because the palette validates only three hues for lines
that overlap. The four 400-epoch runs of step 1b (T68, D115), on one line:

    python phase1_logm/tools/step1/plot_step1.py --root job_summary/2026-10-31
        --out phase1_logm/results/step1b_convergence.png
        --title "Step 1b: the quadratic arm on a 400-epoch schedule, 10 matrix products"
        --subtitle "Four seeds, step 1's set-up with the schedule shortened from 1300 to 400 epochs; a run is usable when no held-out evaluation collapses in its plateau"
        --reference 153.3 --reference-label "median model at 1300 epochs (step 1, seed 7000)" --bin 10
"""
import argparse
import os
import re
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from utils.plateau import in_plateau, judge  # the usability rule, defined in one place

BIN = 50     # epochs per bar in the collapse row, the default of --bin

HELD = re.compile(r"^Held-out Evaluation: Epoch\s+(\d+).*?objective\):\s*(\S+) #")
EVAL = re.compile(r"^Evaluation: Epoch\s+(\d+) \|.*?objective\):\s*(\S+) #")
TRAIN = re.compile(r"^Training Step \d+ \| Epoch\s+(\d+) \| Loss: (\S+) \|.*\| LR: (\S+)$")
BASE = re.compile(r"^Base-line:.*Chebyshev Log Improvement: (\S+)")

# colours: the reference palette's first three categorical slots, one per seed, the same in both
# columns; chart chrome from the same palette
SEED_COLOURS = ['#2a78d6', '#eb6834', '#1baf7a']
SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ecebe6'


def read_run(path):
    held, sel, loss, lr, cheb = {}, {}, defaultdict(list), {}, None
    with open(path, errors='ignore') as f:
        for line in f:
            m = HELD.search(line)
            if m:
                held[int(m.group(1))] = float(m.group(2))
                continue
            m = EVAL.search(line)
            if m:
                sel[int(m.group(1))] = float(m.group(2))
                continue
            m = TRAIN.search(line)
            if m:
                ep, value = int(m.group(1)), float(m.group(2))
                if value == value and value != float('inf'):
                    loss[ep].append(value)
                lr.setdefault(ep, float(m.group(3)))
                continue
            m = BASE.search(line)
            if m and cheb is None:
                cheb = float(m.group(1))
    epochs = sorted(set(held) & set(sel) & set(lr))
    lrs, cooldown = [], []
    for e in epochs:
        lrs.append(lr[e])
        if in_plateau(lrs):
            cooldown.append(e)
    verdict = judge(cooldown, [sel[e] for e in cooldown], [held[e] for e in cooldown])
    return dict(epochs=epochs, ratio=[held[e] for e in epochs], loss_epochs=sorted(loss),
                loss=[statistics.median(loss[e]) for e in sorted(loss)], lr_epochs=sorted(lr),
                lr=[lr[e] for e in sorted(lr)], cheb=cheb, verdict=verdict)


def find_runs(root):
    runs = []
    for d, _, files in os.walk(root):
        for name in files:
            if not name.endswith('stdout.log'):
                continue
            path = os.path.join(d, name).replace(os.sep, '/')
            arm, seed = re.search(r'(quadratic|linear)_', path), re.search(r'seed_(\d+)', path)
            if arm and seed:
                runs.append(dict(arm=arm.group(1), seed=int(seed.group(1)), **read_run(path)))
    return runs


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', default=os.path.join(ROOT, 'checkpoints', 'randnla', 'logm_backbone'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_convergence.png'))
    ap.add_argument('--title', default='Step 1: the quadratic transition against its linear arm, 10 matrix products each')
    ap.add_argument('--subtitle', default='Training spectra, loss and schedule of the Phase 0 linear backbone; a run is usable '
                    'when no held-out evaluation collapses in its plateau')
    ap.add_argument('--reference', type=float, help='a horizontal line in the top row at this held-out log ratio')
    ap.add_argument('--reference-label', default='reference', help='its label, written on the line with the value')
    ap.add_argument('--bin', type=int, default=BIN, help='epochs per bar in the collapse row')
    a = ap.parse_args()

    runs = find_runs(a.root)
    seeds = sorted({r['seed'] for r in runs})
    one_hue = len(seeds) > len(SEED_COLOURS)       # replicates, beyond the hues the palette validates
    colour = {s: SEED_COLOURS[0 if one_hue else i] for i, s in enumerate(seeds)}
    arms = [arm for arm in ('linear', 'quadratic') if any(r['arm'] == arm for r in runs)]
    most_seeds = max(sum(r['arm'] == arm for r in runs) for arm in arms)   # lines in the tallest column title

    plt.rcParams['font.family'] = 'sans-serif'
    fig, axes = plt.subplots(4, len(arms), figsize=(13, 12), sharex=True, sharey='row', squeeze=False,
                             gridspec_kw=dict(height_ratios=[3.2, 1.3, 1.5, 0.8], hspace=0.12, wspace=0.06))
    fig.patch.set_facecolor(SURFACE)
    last_epoch = max(r['epochs'][-1] for r in runs)

    for col, arm in enumerate(arms):
        arm_runs = sorted((r for r in runs if r['arm'] == arm), key=lambda r: r['seed'])
        ax_ratio, ax_coll, ax_loss, ax_lr = axes[:, col]
        for ax in axes[:, col]:
            style(ax)
        v0 = arm_runs[0]['verdict']
        for ax in axes[:, col]:
            ax.axvspan(v0['first_epoch'], v0['last_epoch'] + 1, color=BAND, zorder=0, linewidth=0)

        # 1. held-out log ratio, the plateau's median model, the Chebyshev reference
        ax_ratio.axhline(0, color=AXIS, linewidth=1, zorder=1)
        cheb = statistics.mean(r['cheb'] for r in arm_runs if r['cheb'] is not None)
        ax_ratio.axhline(cheb, color=INK2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        # labels where the step 1 figure has them (epochs 420 and 215 of 1300), as fractions of the epoch axis
        x_text = (420 if arm == 'linear' else 215) / 1300
        ax_ratio.text(x_text, cheb * 1.25, 'Chebyshev: %.1f' % cheb, color=INK2, fontsize=8.5, va='bottom',
                      transform=ax_ratio.get_yaxis_transform())
        if a.reference is not None:
            ax_ratio.axhline(a.reference, color=INK, linewidth=1.2, linestyle=(0, (1, 2)), zorder=3)
            ax_ratio.text(0.99, a.reference * 1.6, '%s: %.1f' % (a.reference_label, a.reference), color=INK2, fontsize=8.5,
                          ha='right', va='bottom', transform=ax_ratio.get_yaxis_transform())
        summary = []
        for r in arm_runs:
            c, v = colour[r['seed']], r['verdict']
            ax_ratio.plot(r['epochs'], r['ratio'], color=c, linewidth=1.1, alpha=0.9, zorder=2)
            ax_ratio.scatter([v['median_epoch']], [v['median_held_out']], s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=5)
            summary.append('seed %d: median model %.1f, %s' % (
                r['seed'], v['median_held_out'], 'usable' if v['usable'] else 'NOT usable (%d collapses in the plateau)' % v['collapses']))
        ax_ratio.set_title('%s arm\n%s' % (arm.capitalize(), '\n'.join(summary)), loc='left', fontsize=10,
                           color=INK, linespacing=1.5, pad=8)
        ax_ratio.set_yscale('symlog', linthresh=1)
        ax_ratio.set_ylim(-1500, 3000)
        ax_ratio.yaxis.set_major_locator(FixedLocator([-1000, -100, -10, -1, 0, 1, 10, 100]))
        ax_ratio.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v).replace('-', '−')))
        if col == 0:
            ax_ratio.set_ylabel('held-out log ratio\n(higher is better; symmetric log scale)', color=INK2, fontsize=9.5)
        if arm == 'quadratic':
            ax_ratio.text(x_text, -0.5, 'below 0: a collapse', color=MUTED, fontsize=8.5, va='center',
                          transform=ax_ratio.get_yaxis_transform())

        # 2. collapses per a.bin epochs: one bar per seed side by side or, for replicates in one hue,
        # one bar per bin with the seeds stacked
        starts = [b * a.bin for b in range(last_epoch // a.bin + 1)]
        width, stacked = a.bin / (len(arm_runs) + 1), [0] * len(starts)
        for k, r in enumerate(arm_runs):
            counts = defaultdict(int)
            for e, v in zip(r['epochs'], r['ratio']):
                counts[e // a.bin] += v < 0
            heights = [counts[s // a.bin] for s in starts]
            if one_hue:      # a surface-coloured edge separates the seeds; empty segments are not drawn
                drawn = [i for i, h in enumerate(heights) if h]
                ax_coll.bar([starts[i] + a.bin / 2 for i in drawn], [heights[i] for i in drawn], bottom=[stacked[i] for i in drawn],
                            width=a.bin * 0.9, color=colour[r['seed']], edgecolor=SURFACE, linewidth=1, zorder=2)
                stacked = [b + h for b, h in zip(stacked, heights)]
            else:
                ax_coll.bar([s + (k + 0.5) * width + width / 2 for s in starts], heights,
                            width=width * 0.9, color=colour[r['seed']], linewidth=0, zorder=2)
        top = a.bin * (len(arm_runs) if one_hue else 1)     # every evaluation in the bin collapsed
        ax_coll.set_ylim(0, top)
        ax_coll.yaxis.set_major_locator(FixedLocator([0, top // 2, top]))
        if col == 0:
            together = '%d seeds together\n' % len(arm_runs) if one_hue else ''
            ax_coll.set_ylabel('collapses per %d epochs\n%s(held-out ratio below 0)' % (a.bin, together), color=INK2, fontsize=9.5)

        # 3. training loss
        for r in arm_runs:
            ax_loss.plot(r['loss_epochs'], r['loss'], color=colour[r['seed']], linewidth=1.1, alpha=0.9)
        ax_loss.set_yscale('log')
        if col == 0:
            ax_loss.set_ylabel('training loss\n(median per epoch, log scale)', color=INK2, fontsize=9.5)

        # 4. learning rate, identical in every run
        ref = arm_runs[0]
        ax_lr.plot(ref['lr_epochs'], ref['lr'], color=MUTED, linewidth=1.5)
        ax_lr.set_ylim(0, max(ref['lr']) * 1.15)
        ax_lr.yaxis.set_major_locator(FixedLocator([0, max(ref['lr'])]))
        ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '0' if v == 0 else '%.0e' % v))
        ax_lr.set_xlabel('epoch', color=INK2, fontsize=9.5)
        if col == 0:
            ax_lr.set_ylabel('learning rate', color=INK2, fontsize=9.5)
        ax_lr.set_xlim(0, last_epoch + 1)

    handles = ([Line2D([], [], color=SEED_COLOURS[0], linewidth=2, label='%d seeds, one line each' % len(seeds))] if one_hue
               else [Line2D([], [], color=colour[s], linewidth=2, label='seed %d' % s) for s in seeds])
    handles += [Line2D([], [], color=INK2, marker='o', linestyle='none', markersize=8, label='median model of the plateau'),
                Patch(facecolor=BAND, edgecolor='none', label='plateau: second half of the cool-down'),
                Line2D([], [], color=INK2, linewidth=1.2, linestyle=(0, (5, 3)), label='Chebyshev, same number of matrix products')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.065, 0.945), ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=INK2, handlelength=2.2)
    fig.text(0.065, 0.985, a.title, fontsize=13, color=INK, weight='bold', va='top')
    fig.text(0.065, 0.963, a.subtitle, fontsize=9.5, color=INK2, va='top')
    # each seed's line in the column titles takes 0.0175 of the height
    fig.subplots_adjust(left=0.065, right=0.985, top=0.835 - 0.0175 * (most_seeds - 2), bottom=0.05)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print('written', a.out)


if __name__ == '__main__':
    main()
