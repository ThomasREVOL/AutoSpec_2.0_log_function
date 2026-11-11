"""Step 1's score by condition number, one curve per training configuration, against the references that
matter (for the deck of 10 November, slide 15; Thomas's comment of 9 November).

Learned (quadratic arm, seeds 8000 to 8300, median of the four seeds per band), each configuration the previous
one plus one change:
  - 3 November: step 1's loss with the cond(P) penalty, rms rescaling, raw input (quadratic_e1300_seed_*);
  - cond(P) penalty removed (quadratic_e1300_nocond_seed_*);
  - exact rescaling (quadratic_e1300_exact_seed_*);
  - log input, the standard configuration since 6 November (quadratic_e1300_exact_inlog_seed_*), with the range
    of the four seeds shaded.
References:
  - composition 5 x 5 x 5 (Chebyshev of degree 124, 10 products), the best composition at 10 products;
  - Neumann series of 1024 terms (18 products), the loss reference agreed with Oleg on 3 November, floored
    where it is below float32 rounding as in the robustness count (column neumann_1024_floored_residual);
  - Chebyshev of degree 10 (9 products), the take-off line of the usability rule (column chebyshev_10_score).

Measured sources only, every method on the same matrices:
  - below kappa = 1e5: Part D's dimension-1000 set (10,240 spectra, the same matrices in every file), binned by
    half-decade of kappa: job_summary/2026-11-04/step1_robustness.csv (3 November, cond removed, exact, the
    references) and job_summary/2026-11-06/step1_robustness_night.csv (log input);
  - 1e5, 3e5 and 1e6: Part C's natural spectra at prescribed kappa (dimension 2000):
    job_summary/2026-11-04/step1_condition_number.csv and job_summary/2026-11-06/step1_condition_number_inlog.csv.
Score: log(residual) / (10 log(1 - 1/kappa)); the floored series' score is computed from its residual the same way.

Usage, from the repository root:  python phase1_logm/tools/step1/plot_kappa_methods.py
Writes phase1_logm/results/step1_kappa_methods.png and prints the plotted values.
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
CONFIGS = [  # (model prefix, label)
    ('quadratic_e1300_seed_', '3 November: step 1’s loss as it was'),
    ('quadratic_e1300_nocond_seed_', '+ cond(P) penalty removed'),
    ('quadratic_e1300_exact_seed_', '+ exact rescaling (raw input)'),
    ('quadratic_e1300_exact_inlog_seed_', '+ log input (standard; range of 4 seeds shaded)'),
]
PE5 = ('Polar Express-style, degree 5 x 3 (degree 124, 10 products)', 'Polar Express-style, degree 5 x 3 (10 products)')
NEU_C = 'Neumann series, 1024 terms (18 products)'
CH10_C = "Chebyshev, degree 10 (the trainer's reference, 9 products)"
MIN_BIN = 20
PART_C = {'prescribed 1e+05, natural': 1e5, 'prescribed 3e+05, natural': 3e5, 'prescribed 1e+06, natural': 1e6}


def part_d(paths):
    """Band -> list of scores, per model, plus the two per-matrix references."""
    acc = defaultdict(lambda: defaultdict(list))
    seen, loaded = set(), set()
    for path in paths:
        here = set()
        with open(path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if not r['set'].startswith('dimension 1000') or r['model'] in loaded:
                    continue  # a model already read from an earlier file (the references) is not counted twice
                here.add(r['model'])
                k = float(r['kappa'])
                if k >= 1e5:
                    continue
                b = math.floor(2 * math.log10(k)) / 2
                acc[r['model']][b].append(float(r['score']))
                key = int(r['matrix'])
                if key not in seen:
                    seen.add(key)
                    neu = float(r['neumann_1024_floored_residual'])
                    acc['neumann'][b].append(math.log(neu) / (10 * math.log1p(-1 / k)))
                    acc['chebyshev10'][b].append(float(r['chebyshev_10_score']))
        loaded |= here
    return acc


def part_c(paths):
    acc = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with open(path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['set'] in PART_C:
                    acc[r['method']][PART_C[r['set']]].append(float(r['score']))
    return {m: {k: sum(v) / len(v) for k, v in d.items()} for m, d in acc.items()}


def main():
    d = part_d([J('job_summary', '2026-11-04', 'step1_robustness.csv'),
                J('job_summary', '2026-11-06', 'step1_robustness_night.csv')])
    c = part_c([J('job_summary', '2026-11-04', 'step1_condition_number.csv'),
                J('job_summary', '2026-11-06', 'step1_condition_number_inlog.csv')])
    bins = sorted(b for b, v in d[PE5[0]].items() if len(v) >= MIN_BIN)
    ks = (1e5, 3e5, 1e6)
    xs = [10 ** (b + 0.25) for b in bins] + list(ks)
    mean = lambda v: sum(v) / len(v)  # noqa: E731

    def series(name_d, name_c):
        return [mean(d[name_d][b]) for b in bins] + [c[name_c][k] for k in ks]

    def band(prefix):
        ss = [series(f'{prefix}{s}_plateau_model', f'{prefix}{s}_plateau_model') for s in SEEDS]
        lo = [min(s[i] for s in ss) for i in range(len(xs))]
        hi = [max(s[i] for s in ss) for i in range(len(xs))]
        med = [sum(sorted(s[i] for s in ss)[1:3]) / 2 for i in range(len(xs))]
        return lo, med, hi

    learned = [(lbl, band(p)) for p, lbl in CONFIGS]
    pe5 = series(*PE5)
    neu = series('neumann', NEU_C)
    ch10 = series('chebyshev10', CH10_C)

    ink, ink2, grid = '#14171C', '#4B5361', '#E3E6EA'
    blues = ['#9ec5ea', '#5d9fdb', '#2a78d6', '#0d3d78']
    orange, grey, grey2 = '#eb6834', '#6B7480', '#9AA3AE'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.edgecolor': grey2,
                         'axes.labelcolor': ink, 'xtick.color': ink2, 'ytick.color': ink2})
    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=130)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='major', color=grid, linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    lo, _, hi = learned[-1][1]
    ax.fill_between(xs, lo, hi, color=blues[3], alpha=0.14, linewidth=0)
    for (lbl, (_, med, _)), col, lw in zip(learned, blues, (2.0, 2.0, 2.0, 2.8)):
        ax.plot(xs, med, color=col, linewidth=lw, marker='o', markersize=7, markeredgecolor='white',
                markeredgewidth=1.4, label=lbl)
    ax.plot(xs, pe5, color=orange, linewidth=2.4, marker='s', markersize=7, markeredgecolor='white',
            markeredgewidth=1.4, label='Composition 5 × 5 × 5 (degree 124, 10 products): best composition')
    ax.plot(xs, neu, color=grey, linewidth=2.0, linestyle=(0, (5, 3)),
            label='Neumann series, 1024 terms (18 products): the loss reference')
    ax.plot(xs, ch10, color=grey, linewidth=2.0, linestyle=(0, (1, 2.5)),
            label='Chebyshev, degree 10 (9 products): the usability rule’s line')
    ax.axvline(1e5 / 10 ** 0.125, color=grey2, linewidth=1)
    ax.text(1e5 / 10 ** 0.2, 4e4, 'dimension 1000\n(10,240 spectra)', ha='right', va='top', fontsize=12, color=ink2)
    ax.text(1e5 / 10 ** 0.05, 4e4, 'natural spectra\n(dimension 2000)', ha='left', va='top', fontsize=12, color=ink2)
    ax.set_xlim(30, 2e6)
    ax.set_ylim(3, 4.5e4)
    ax.set_xlabel('Condition number κ')
    ax.set_ylabel('Score, mean per band (log scale)')
    ax.legend(loc='upper left', frameon=False, fontsize=12)
    fig.tight_layout()
    out = J('phase1_logm', 'results', 'step1_kappa_methods.png')
    fig.savefig(out)
    print(f'Written to {out}')
    print('kappa | n | ' + ' | '.join(l for l, _ in learned) + ' | log min-max | 5x5x5 | neumann | cheb10')
    for i, x in enumerate(xs):
        n = len(d[PE5[0]][bins[i]]) if i < len(bins) else '-'
        print(f'{x:9.3g} | {n} | ' + ' | '.join(f'{b[1][i]:.1f}' for _, b in learned)
              + f' | {lo[i]:.0f}-{hi[i]:.0f} | {pe5[i]:.1f} | {neu[i]:.1f} | {ch10[i]:.1f}')


if __name__ == '__main__':
    main()
