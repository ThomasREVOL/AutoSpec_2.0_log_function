"""Step 1's score by condition number: the log-input models (the standard configuration from 6 November)
against the exact models with the raw input (before) and the compositions, for the deck.

Measured sources only:
- below kappa = 1e5, Part D's dimension-1000 set of the night evaluation (10,240 spectra,
  `job_summary/2026-11-06/step1_robustness_night.csv`), binned by half-decade of kappa; every method on the
  same matrices;
- from 1e5 to 1e6, Part C's natural spectra at prescribed kappa (dimension 2000): the log-input models and the
  references from `job_summary/2026-11-06/step1_condition_number_inlog.csv`, the exact models from
  `job_summary/2026-11-04/step1_condition_number.csv`.
Each point is a band mean of the trainer's score.

Usage, from the repository root:  python phase1_logm/tools/step1/plot_kappa_bands_inlog.py
Writes phase1_logm/results/step1_kappa_bands_inlog.png and prints the plotted values.
"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
J = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
SEEDS = (8000, 8100, 8200, 8300)
LOG = [f'quadratic_e1300_exact_inlog_seed_{s}_plateau_model' for s in SEEDS]
EXACT = [f'quadratic_e1300_exact_seed_{s}_plateau_model' for s in SEEDS]
# (Part D name, Part C name, label)
REFS = [('Polar Express-style, degree 5 x 3 (degree 124, 10 products)', 'Polar Express-style, degree 5 x 3 (10 products)',
         'Composition 5 × 5 × 5 (degree 124)'),
        ('Polar Express-style, degree 2 x 6 (degree 63, 10 products)', 'Polar Express-style, degree 2 x 6 (10 products)',
         'Composition 2 × 6 (degree 63)')]
MIN_BIN = 20


def part_d(path):
    acc = defaultdict(lambda: defaultdict(list))
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if not r['set'].startswith('dimension 1000'):
                continue
            k = float(r['kappa'])
            if k >= 1e5:
                continue
            acc[r['model']][math.floor(2 * math.log10(k)) / 2].append(float(r['score']))
    return {m: {b: v for b, v in bins.items()} for m, bins in acc.items()}


def part_c(path):
    acc = defaultdict(lambda: defaultdict(list))
    t = {'prescribed 1e+05, natural': 1e5, 'prescribed 3e+05, natural': 3e5, 'prescribed 1e+06, natural': 1e6}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['set'] in t:
                acc[r['method']][t[r['set']]].append(float(r['score']))
    return {m: {k: sum(v) / len(v) for k, v in d.items()} for m, d in acc.items()}


def main():
    d = part_d(J('job_summary', '2026-11-06', 'step1_robustness_night.csv'))
    c_log = part_c(J('job_summary', '2026-11-06', 'step1_condition_number_inlog.csv'))
    c_ex = part_c(J('job_summary', '2026-11-04', 'step1_condition_number.csv'))
    bins = sorted(b for b, v in d[REFS[0][0]].items() if len(v) >= MIN_BIN)
    xs = [10 ** (b + 0.25) for b in bins] + [1e5, 3e5, 1e6]

    def series(name_d, name_c, cdict):
        return [sum(d[name_d][b]) / len(d[name_d][b]) for b in bins] + [cdict[name_c][k] for k in (1e5, 3e5, 1e6)]

    def band(models, cdict):
        ss = [series(m, m, cdict) for m in models]
        lo = [min(s[i] for s in ss) for i in range(len(xs))]
        hi = [max(s[i] for s in ss) for i in range(len(xs))]
        med = [sum(sorted(s[i] for s in ss)[1:3]) / 2 for i in range(len(xs))]
        return lo, med, hi

    log_b, ex_b = band(LOG, c_log), band(EXACT, c_ex)
    refs = [(lbl, series(nd, nc, c_log)) for nd, nc, lbl in REFS]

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
    ax.fill_between(xs, log_b[0], log_b[2], color=blue, alpha=0.18, linewidth=0)
    ax.plot(xs, log_b[1], color=blue, linewidth=2.6, marker='o', markersize=8, markeredgecolor='white',
            markeredgewidth=1.5, label='Learned, log input (standard; 4 seeds: median and range)')
    ax.plot(xs, ex_b[1], color=blue, linewidth=1.8, linestyle=(0, (4, 3)), marker='o', markersize=6,
            markerfacecolor='white', label='Learned, raw input (before; median of 4 seeds)')
    for (lbl, s), (col, ls, mk) in zip(refs, [(orange, '-', 's'), (grey, '--', '^')]):
        ax.plot(xs, s, color=col, linestyle=ls, linewidth=2.2, marker=mk, markersize=8, markeredgecolor='white',
                markeredgewidth=1.5, label=lbl)
    ax.axvline(1e5 / 10 ** 0.125, color=grey2, linewidth=1)
    ax.text(1e5 / 10 ** 0.2, 2.6e4, 'Part D, dimension 1000\n(10,240 spectra)', ha='right', va='top', fontsize=12, color=ink2)
    ax.text(1e5 / 10 ** 0.05, 2.6e4, 'natural spectra\n(dimension 2000)', ha='left', va='top', fontsize=12, color=ink2)
    ax.set_xlim(8, 2e6)
    ax.set_ylim(5, 3e4)
    ax.set_xlabel('Condition number κ')
    ax.set_ylabel('Score, mean per band (log scale)')
    ax.legend(loc='upper left', frameon=False, fontsize=13)
    fig.tight_layout()
    out = J('phase1_logm', 'results', 'step1_kappa_bands_inlog.png')
    fig.savefig(out)
    print(f'Written to {out}')
    print('kappa | n | log min/med/max | exact median | ' + ' | '.join(l for l, _ in refs))
    for i, x in enumerate(xs):
        n = len(d[REFS[0][0]][bins[i]]) if i < len(bins) else '-'
        print(f'{x:9.3g} | {n} | {log_b[0][i]:.1f} / {log_b[1][i]:.1f} / {log_b[2][i]:.1f} | {ex_b[1][i]:.1f} | '
              + ' | '.join(f'{s[i]:.1f}' for _, s in refs))


if __name__ == '__main__':
    main()
