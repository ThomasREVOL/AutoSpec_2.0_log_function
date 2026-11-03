#!/usr/bin/env python
"""Step 1's robustness against Oleg's target: fewer than 0.1% of matrices on which the algorithm does worse
than the truncated series (meeting of 3 November, point 3; Part D of sessions/tasks/2026-11-03_step1_baselines.md).

Measures as in matrix_product_baselines.py (Part A), at the eigenvalue level in float64; the models get the
spectra divided by the evaluation's norm estimate (seed 12345 sketches), as the trainer's held-out evaluation.
Two test sets, drawn with the generator and its Sobol engine reseeded (condition_number.draw), so that none
repeats a training draw:
  - 10,240 spectra of dimension 1000 (the trainer's test set's kind);
  - 2,048 at each training size (100, 200, 500, 1000, 2000).
Per model and set, three kinds of failure, each with its count, its fraction and the one-sided 95% upper
bound on its rate (Clopper-Pearson; zero failures in 10,240 gives 2.9e-4):
  - below the series: score below 1, that is a residual above the series' (1 - lambda_min/lambda_max)^10,
    the step 1 reference (L_obj above 1);
  - residual above 1;
  - below Chebyshev: score below the same matrix's Chebyshev of degree 10 (the trainer's reference).
Where the failures are: by condition-number band and by size.

The hypotheses, stated before the run, are in HYPOTHESES below and at the top of the report.

    python phase1_logm/tools/step1/robustness.py [--models DIR ...] [--seed 20261110] [--out MD]

Writes phase1_logm/results/step1_robustness.md, the matrices below the series or with a residual above 1 to
step1_robustness_failures.csv beside it, and every matrix's numbers to --csv (default
job_summary/<today>/step1_robustness.csv, ignored by git: about 14 MB).
"""
import argparse
import csv
import datetime
import math
import os
import sys

import torch
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
import matrix_product_baselines as M  # noqa: E402
from condition_number import draw, kappa_of  # noqa: E402

LARGE = 10240
PER_SIZE = 2048
SIZES = [100, 200, 500, 1000, 2000]
BANDS = [(0, 1e1), (1e1, 1e2), (1e2, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6), (1e6, math.inf)]
TARGET = 1e-3
KINDS = [('below the series', 'series'), ('residual above 1', 'above_1'), ('below Chebyshev', 'cheb')]

HYPOTHESES = [
    "The brief's: no model fails the series on more than 0.1% of the matrices; failures, if any, sit at the "
    "largest condition numbers.",
    "Added from Part C, before this run: the quadratic models' scores fall to 3 to 7 times Chebyshev near "
    "kappa = 1e6, so if they fail anywhere it is at size 2000 near the top of its range. The linear models are "
    "below Chebyshev on most matrices (seed 7000 at 0.8 times it), so that column measures nothing for them.",
]


def upper95(k, n):
    """One-sided 95% Clopper-Pearson upper bound on a rate with k events in n trials."""
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def band_name(lo, hi):
    return '%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf')


def evaluate(lam, models):
    """Per model: residual and score; and Chebyshev degree 10's score."""
    cheb = M.score(M.residual_from_e(lam * chebyshev_iteration(lam, 10)), lam)
    lam_scaled = M.scaled_by_norm_estimate(lam)
    out = {}
    for name, (model, _) in models.items():
        r = M.model_residuals(model, lam_scaled, torch.float64)
        out[name] = (r, M.score(r, lam))
    return out, cheb


def failures(res, sc, cheb):
    return {'series': sc < 1, 'above_1': res > 1, 'cheb': sc < cheb}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    ap.add_argument('--seed', type=int, default=20261110)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_robustness.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', datetime.date.today().isoformat(), 'step1_robustness.csv'))
    a = ap.parse_args()

    models = M.load_models(a.models)
    names = list(models)
    sets = {'dimension 1000, %d spectra' % LARGE: [draw(a.seed, LARGE, 1000)],
            'training sizes, %d each' % PER_SIZE: [draw(a.seed + d, PER_SIZE, d) for d in SIZES]}

    lines = ['# Step 1 against the 0.1% target', '',
             'Written by `phase1_logm/tools/step1/robustness.py` on %s, seed %d. Scores as in '
             '`step1_matrix_product_baselines.md` (eigenvalue level, float64). Target: fewer than 0.1%% of the '
             'matrices below the series.' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), a.seed), '',
             '## Hypotheses, stated before the run', ''] + ['- ' + h for h in HYPOTHESES] + ['']
    csv_rows, pooled = [], {n: {k: [] for _, k in KINDS} for n in names}
    pooled_kappa, pooled_size = [], []
    for set_name, parts in sets.items():
        per = {n: {k: [] for _, k in KINDS} for n in names}
        scores, kappas, sizes = {n: [] for n in names}, [], []
        for lam in parts:
            out, cheb = evaluate(lam, models)
            kap = kappa_of(lam)
            kappas.append(kap)
            sizes.append(torch.full((lam.shape[0],), lam.shape[1]))
            for n in names:
                r, s = out[n]
                scores[n].append(s)
                for k, f in failures(r, s, cheb).items():
                    per[n][k].append(f)
                for i in range(lam.shape[0]):
                    csv_rows.append([set_name, i, lam.shape[1], '%.6g' % kap[i].item(), n, '%.6e' % r[i].item(),
                                     '%.6g' % s[i].item(), '%.6g' % cheb[i].item()])
        kappas, sizes = torch.cat(kappas), torch.cat(sizes)
        pooled_kappa.append(kappas)
        pooled_size.append(sizes)
        total = len(kappas)
        lines += ['## %s' % set_name.capitalize(), '',
                  'condition number: median %.3g, largest %.3g.' % (kappas.median(), kappas.max()), '',
                  '| Model | Mean score | Worst score | ' + ' | '.join('%s: count (fraction, 95%% upper bound)' % label for label, _ in KINDS) + ' | Meets the target |',
                  '|---|---|---|' + '---|' * len(KINDS) + '---|']
        for n in names:
            s = torch.cat(scores[n])
            cells = []
            for _, k in KINDS:
                f = torch.cat(per[n][k])
                pooled[n][k].append(f)
                c = int(f.sum())
                cells.append('%d (%.2g%%, %.2g%%)' % (c, 100 * c / total, 100 * upper95(c, total)))
            c = int(torch.cat(per[n]['series']).sum())
            verdict = 'yes' if upper95(c, total) < TARGET else ('yes, observed rate; not shown at 95%' if c / total < TARGET else 'no')
            lines.append('| %s | %.1f | %.2f | %s | %s |' % (n, s.mean(), s.min(), ' | '.join(cells), verdict))
        if len(parts) > 1:
            lines += ['', 'Below the series, by size (count of %d):' % PER_SIZE, '',
                      '| Model | ' + ' | '.join(str(d) for d in SIZES) + ' |', '|---|' + '---|' * len(SIZES)]
            for n in names:
                f = torch.cat(per[n]['series'])
                lines.append('| %s | %s |' % (n, ' | '.join(str(int(f[sizes == d].sum())) for d in SIZES)))
        lines += ['']

    kap_all, size_all = torch.cat(pooled_kappa), torch.cat(pooled_size)
    masks = [(kap_all >= lo) & (kap_all < hi) for lo, hi in BANDS]
    used = [i for i, m in enumerate(masks) if m.any()]
    lines += ['## Where: by condition number, both sets together', '',
              'Count below the series, then residual above 1, per band (matrices in the band in the first row).', '',
              '| Model | ' + ' | '.join(band_name(*BANDS[i]) for i in used) + ' |', '|---|' + '---|' * len(used),
              '| (matrices) | ' + ' | '.join(str(int(masks[i].sum())) for i in used) + ' |']
    for n in names:
        fs, fa = torch.cat(pooled[n]['series']), torch.cat(pooled[n]['above_1'])
        lines.append('| %s | %s |' % (n, ' | '.join('%d / %d' % (int(fs[masks[i]].sum()), int(fa[masks[i]].sum())) for i in used)))
    lines += ['', 'The eigenvalue level ignores rounding: on a dense matrix in float32 a model at score s also meets '
              'the precision limits of T71 (`inference_precision.md`). The norm estimate is the evaluation\'s, without '
              'the training\'s random factor.', '']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    header = ['set', 'matrix', 'size', 'kappa', 'model', 'residual', 'score', 'chebyshev_10_score']
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(csv_rows)
    with open(os.path.splitext(a.out)[0] + '_failures.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(r for r in csv_rows if float(r[6]) < 1 or float(r[5]) > 1)
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
