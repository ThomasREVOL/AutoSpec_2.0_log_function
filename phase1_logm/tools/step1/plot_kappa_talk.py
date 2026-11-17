"""Step 1 by condition number, simplified for Michael's talk (results slides, due 13 November).

The same measured data as plot_kappa_methods.py (the weekly deck's slide 16), with only the standard configuration
(log input, exact rescaling, no cond penalty; seeds 8000 to 8300, median per band, range shaded) against the best
classical composition at the same cost (5 x 5 x 5, degree 124, 10 products) and the 1024-term Neumann series.
The y axis is the score times 10: the number of Neumann series terms that would give the same accuracy.

Usage, from the repository root:  python phase1_logm/tools/step1/plot_kappa_talk.py
Writes phase1_logm/results/step1_kappa_talk.png and prints the plotted values.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_kappa_methods as pk  # noqa: E402

J = pk.J


def main():
    d = pk.part_d([J('job_summary', '2026-11-04', 'step1_robustness.csv'),
                   J('job_summary', '2026-11-06', 'step1_robustness_night.csv')])
    c = pk.part_c([J('job_summary', '2026-11-04', 'step1_condition_number.csv'),
                   J('job_summary', '2026-11-06', 'step1_condition_number_inlog.csv')])
    bins = sorted(b for b, v in d[pk.PE5[0]].items() if len(v) >= pk.MIN_BIN)
    ks = (1e5, 3e5, 1e6)
    xs = [10 ** (b + 0.25) for b in bins] + list(ks)
    mean = lambda v: sum(v) / len(v)  # noqa: E731

    def series(name_d, name_c):
        return [10 * mean(d[name_d][b]) for b in bins] + [10 * c[name_c][k] for k in ks]

    prefix = 'quadratic_e1300_exact_inlog_seed_'
    ss = [series(f'{prefix}{s}_plateau_model', f'{prefix}{s}_plateau_model') for s in pk.SEEDS]
    lo = [min(s[i] for s in ss) for i in range(len(xs))]
    hi = [max(s[i] for s in ss) for i in range(len(xs))]
    med = [sum(sorted(s[i] for s in ss)[1:3]) / 2 for i in range(len(xs))]
    pe5 = series(*pk.PE5)
    neu = series('neumann', pk.NEU_C)

    ink, ink2, grid = '#17202B', '#46505C', '#E3E6EA'
    blue, orange, grey, grey2 = '#1F6F8B', '#C8611F', '#6B7480', '#9AA3AE'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17, 'axes.edgecolor': grey2,
                         'axes.labelcolor': ink, 'xtick.color': ink2, 'ytick.color': ink2})
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=140)
    fig.patch.set_facecolor('#FAF9F6')
    ax.set_facecolor('#FAF9F6')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='major', color=grid, linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.fill_between(xs, lo, hi, color=blue, alpha=0.16, linewidth=0)
    ax.plot(xs, med, color=blue, linewidth=3.0, marker='o', markersize=8, markeredgecolor='white',
            markeredgewidth=1.5, label='Learned recurrence, 10 products (4 seeds)')
    ax.plot(xs, pe5, color=orange, linewidth=2.6, marker='s', markersize=8, markeredgecolor='white',
            markeredgewidth=1.5, label='Best classical composition, 10 products')
    ax.plot(xs, neu, color=grey, linewidth=2.2, linestyle=(0, (5, 3)),
            label='Neumann series, 1024 terms (18 products)')
    ax.set_xlim(30, 2e6)
    ax.set_ylim(30, 4.5e5)
    ax.set_xlabel('Condition number κ')
    ax.set_ylabel('Series terms for the same accuracy')
    ax.legend(loc='upper left', frameon=False, fontsize=15)
    fig.tight_layout()
    out = J('phase1_logm', 'results', 'step1_kappa_talk.png')
    fig.savefig(out, facecolor=fig.get_facecolor())
    print(f'Written to {out}')
    print('kappa | learned median | learned min-max | 5x5x5 | neumann (terms)')
    for i, x in enumerate(xs):
        print(f'{x:9.3g} | {med[i]:.0f} | {lo[i]:.0f}-{hi[i]:.0f} | {pe5[i]:.0f} | {neu[i]:.0f}')


if __name__ == '__main__':
    main()
