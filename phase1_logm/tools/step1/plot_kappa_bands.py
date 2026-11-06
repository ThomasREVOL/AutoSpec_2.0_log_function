"""Step 1's score by condition number: the exact models against the compositions, for the deck.

Two measured sources, no new evaluation:
- below kappa = 1e5, Part A's held-out draw (640 spectra of dimension 1000,
  `phase1_logm/results/step1_matrix_product_baselines.csv`), binned by half-decade of kappa;
- from 1e5 to 1e6, Part C's natural spectra at a prescribed kappa (dimension 2000, within a factor
  10^0.25 of the target; `job_summary/2026-11-04/step1_condition_number.csv`).
Each point is the mean score of a bin. The score is the trainer's: log(residual) / (10 log(1 - 1/kappa)),
so at a given kappa the ratio of two scores is the ratio of their correct digits.

Usage, from the repository root:
  python phase1_logm/tools/step1/plot_kappa_bands.py
Writes phase1_logm/results/step1_kappa_bands.png and prints the plotted values.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EXACT = [f'quadratic_e1300_exact_seed_{s}_plateau_model' for s in (8000, 8100, 8200, 8300)]
# Part A's method name, Part C's method name, label
REFS = [
    ('Polar Express-style, degree 5 x 3 steps', 'Polar Express-style, degree 5 x 3 (10 products)',
     'Composition 5 × 5 × 5 (degree 124)'),
    ('Polar Express-style, degree 2 x 6 steps', 'Polar Express-style, degree 2 x 6 (10 products)',
     'Composition 2 × 6 (degree 63)'),
    ("Chebyshev, three-term, degree 10 (the trainer's reference; it counts 10)",
     "Chebyshev, degree 10 (the trainer's reference, 9 products)", 'Chebyshev, degree 10'),
]
MIN_BIN = 5


def part_a(path):
    """Mean score per half-decade bin of kappa, held-out half; returns {method: [(x, mean, n)]}."""
    acc = defaultdict(lambda: defaultdict(list))
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['half'] != 'held-out':
                continue
            k = float(row['kappa'])
            if k >= 1e5:
                continue
            acc[row['method']][math.floor(2 * math.log10(k)) / 2].append(float(row['score']))
    out = {}
    for m, bins in acc.items():
        out[m] = [(10 ** (b + 0.25), sum(v) / len(v), len(v)) for b, v in sorted(bins.items()) if len(v) >= MIN_BIN]
    return out


def part_c(path):
    """Mean score on the natural prescribed sets 1e5, 3e5, 1e6; returns {method: [(x, mean, n)]}."""
    acc = defaultdict(lambda: defaultdict(list))
    targets = {'prescribed 1e+05, natural': 1e5, 'prescribed 3e+05, natural': 3e5, 'prescribed 1e+06, natural': 1e6}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t = targets.get(row['set'])
            if t is not None:
                acc[row['method']][t].append(float(row['score']))
    return {m: [(t, sum(v) / len(v), len(v)) for t, v in sorted(bins.items())] for m, bins in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--part-a', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_matrix_product_baselines.csv'))
    p.add_argument('--part-c', default=os.path.join(ROOT, 'job_summary', '2026-11-04', 'step1_condition_number.csv'))
    p.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_kappa_bands.png'))
    args = p.parse_args()
    a, c = part_a(args.part_a), part_c(args.part_c)

    def series(name_a, name_c):
        assert name_a in a, name_a
        assert name_c in c, name_c
        return a[name_a] + c[name_c]

    exact = [series(m, m) for m in EXACT]
    xs = [pt[0] for pt in exact[0]]
    for s in exact:
        assert [pt[0] for pt in s] == xs
    lo = [min(s[i][1] for s in exact) for i in range(len(xs))]
    hi = [max(s[i][1] for s in exact) for i in range(len(xs))]
    med = [sorted(s[i][1] for s in exact)[1:3] for i in range(len(xs))]
    med = [(u + v) / 2 for u, v in med]

    ink, ink2, grid = '#14171C', '#4B5361', '#E3E6EA'
    blue, orange, grey, grey2 = '#2a78d6', '#eb6834', '#6B7480', '#9AA3AE'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.edgecolor': grey2,
                         'axes.labelcolor': ink, 'xtick.color': ink2, 'ytick.color': ink2})
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=130)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='major', color=grid, linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    ax.fill_between(xs, lo, hi, color=blue, alpha=0.16, linewidth=0)
    ax.plot(xs, med, color=blue, linewidth=2.4, marker='o', markersize=8, markeredgecolor='white',
            markeredgewidth=1.5, label='Learned, exact rescaling (4 seeds: median and range)')
    styles = [(orange, '-', 's', 2.4), (grey, '--', '^', 2.0), (grey2, ':', None, 2.0)]
    ref_series = []
    for (na, nc, label), (col, ls, mk, lw) in zip(REFS, styles):
        s = series(na, nc)
        ref_series.append((label, s))
        ax.plot([pt[0] for pt in s], [pt[1] for pt in s], color=col, linestyle=ls, linewidth=lw,
                marker=mk, markersize=8 if mk else 0, markeredgecolor='white', markeredgewidth=1.5, label=label)

    ax.axvline(1e5 / 10 ** 0.125, color=grey2, linewidth=1, linestyle='-')
    ax.text(1e5 / 10 ** 0.2, 2.6e4, "Part A's held-out draw\n(dimension 1000)", ha='right', va='top', fontsize=12, color=ink2)
    ax.text(1e5 / 10 ** 0.05, 2.6e4, 'natural spectra\n(dimension 2000)', ha='left', va='top', fontsize=12, color=ink2)
    ax.set_xlim(20, 2e6)
    ax.set_ylim(5, 3e4)
    ax.set_xlabel('Condition number κ')
    ax.set_ylabel('Score, mean per band (log scale)')
    ax.legend(loc='upper left', frameon=False, fontsize=13)
    ax.annotate('', xy=(1e6, med[-1]), xytext=(1e6, ref_series[0][1][-1][1]),
                arrowprops=dict(arrowstyle='<->', color=ink2, linewidth=1.2))
    ratio = med[-1] / ref_series[0][1][-1][1]
    ax.text(1.12e6, (med[-1] * ref_series[0][1][-1][1]) ** 0.5, f'× {ratio:.1f}\n(median)', va='center', fontsize=13, color=ink)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f'Written to {args.out}')

    print('\nkappa (bin centre) | n | exact min / median / max | ' + ' | '.join(lbl for lbl, _ in ref_series))
    for i, x in enumerate(xs):
        n = exact[0][i][2]
        refs = ' | '.join(f'{s[i][1]:.1f}' for _, s in ref_series)
        print(f'{x:9.3g} | {n:4d} | {lo[i]:.1f} / {med[i]:.1f} / {hi[i]:.1f} | {refs}')


if __name__ == '__main__':
    main()
