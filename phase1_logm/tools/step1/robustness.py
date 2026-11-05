#!/usr/bin/env python
"""Step 1's robustness against Oleg's target: fewer than 0.1% of matrices on which the algorithm does worse
than the truncated series (meeting of 3 November, point 3; Part D of sessions/tasks/2026-11-03_step1_baselines.md).

Measures as in matrix_product_baselines.py (Part A), at the eigenvalue level in float64; the models get the
spectra divided by the evaluation's norm estimate (seed 12345 sketches), as the trainer's held-out evaluation.
Two test sets, drawn with the generator and its Sobol engine reseeded (condition_number.draw), so that none
repeats a training draw:
  - 10,240 spectra of dimension 1000 (the trainer's test set's kind);
  - 2,048 at each training size (100, 200, 500, 1000, 2000).
Per model and set, four kinds of failure, each with its count, its fraction and the one-sided 95% upper
bound on its rate (Clopper-Pearson; zero failures in 10,240 gives 2.9e-4):
  - below the series: score below 1, that is a residual above the series' (1 - lambda_min/lambda_max)^10,
    the step 1 reference (L_obj above 1);
  - below the 1024-term series: a residual above (1 - lambda_min/lambda_max)^1024 (score below 102.4), what 10
    steps of Newton-Schulz reach, with that reference floored at float32 rounding, 2^-24 (where it is below,
    kappa under about 62, the bar is 2^-24). The line to beat from the Slack with Oleg of 3 November;
  - residual above 1;
  - below Chebyshev: score below the same matrix's Chebyshev of degree 10 (the trainer's reference).
Where the failures are: by condition-number band and by size. Three methods at the same 10 products are
measured the same way as references (given the exact lambda_min and lambda_max, which the models are not):
the Polar Express-style compositions of degree 2 x 6 and 5 x 3, and Chebyshev of degree 36 by
Paterson-Stockmeyer.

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
NEUMANN_TERMS = 1024
FLOOR = 2.0 ** -24
KINDS = [('below the series', 'series'), ('below the 1024-term series', 'neumann'), ('residual above 1', 'above_1'),
         ('below Chebyshev', 'cheb')]
REFERENCES = {
    'Polar Express-style, degree 2 x 6 (degree 63, 10 products)': lambda lam: M.residual_from_delta(M.pe_delta(lam, [2] * 6)),
    'Polar Express-style, degree 5 x 3 (degree 124, 10 products)': lambda lam: M.residual_from_delta(M.pe_delta(lam, [5] * 3)),
    'Chebyshev, Paterson-Stockmeyer, degree 36 (10 products)': lambda lam: M.residual_from_e(lam * chebyshev_iteration(lam, 36)),
}

HYPOTHESES = [
    "The brief's: no model fails the series on more than 0.1% of the matrices; failures, if any, sit at the "
    "largest condition numbers.",
    "Added from Part C, before the first run: the quadratic models' scores fall to 3 to 7 times Chebyshev near "
    "kappa = 1e6, so if they fail anywhere it is at size 2000 near the top of its range. The linear models are "
    "below Chebyshev on most matrices (seed 7000 at 0.8 times it), so that column measures nothing for them.",
    "Added with the 1024-term column, before its run (the first run showed every quadratic failure of the series "
    "at kappa below 3): against the 1024-term series, floored at 2^-24, the quadratic models fail on about a "
    "third of the matrices (the head's count on Part A's draw: 34 to 39%), every one with kappa below about 1e4, "
    "so none meets 0.1% on that bar; more often on the training-size set, whose small sizes have smaller kappa. "
    "The composition of degree 63 fails on about 1% (the head's count: 0.8%), in a narrow band just above the "
    "floor (kappa about 60 to 100), and the one of degree 124 on fewer.",
    "Added on 4 November by the head, before the rerun with the models trained without the cond penalty (loss "
    "log_ratio_exp, listed first): on the dimension-1000 set they fail against the floored 1024-term series on "
    "about 5% of the matrices, all with kappa below 1e3; more on the training-size set, whose small sizes have "
    "small kappa; none meets 0.1%.",
    "Added on 4 November by Code, before the rerun with the models trained with state_norm exact (\"exact\" in their "
    "names, listed first; their hypotheses are in step1_exact_checks.md; the head's count on Part A's draw: 1.9 to "
    "4.4% fail): at dimension 1000 they fail against the floored 1024-term series on 2 to 5% of the matrices, all "
    "with kappa below 1e3, fewer than the rms models (5.0 to 6.4%); on the training-size set more, but fewer than the "
    "rms models (19 to 21%); none meets 0.1%; residuals above 1 on no more matrices than the rms models (0 to 3 per "
    "set).",
    "Added on 5 November, before the run on the models trained with the per-matrix penalty (loss log_ratio_exp_neu_1, "
    "\"neu1\" in their names, seeds 8000 to 8300 paired with the exact runs), from the head's check on Part A's draw "
    "(1.6 to 4.5% below the floored series, against 1.9 to 4.4% for the exact models): the penalty barely moves the "
    "failures. At dimension 1000 each penalty model fails on about as many matrices as its exact twin (within 2 "
    "points), all with kappa below 1e3, and every matrix below 1e2 fails; the training floor 2^-16 changes the "
    "counts by less than a point, since below kappa = 1e2 the residuals are far above both floors.",
]



def upper95(k, n):
    """One-sided 95% Clopper-Pearson upper bound on a rate with k events in n trials."""
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def band_name(lo, hi):
    return '%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf')


def verdict(c, total):
    return 'yes' if upper95(c, total) < TARGET else ('yes, observed rate; not shown at 95%' if c / total < TARGET else 'no')


def evaluate(lam, models):
    """Per model and reference: residual and score; and Chebyshev degree 10's score."""
    cheb = M.score(M.residual_from_e(lam * chebyshev_iteration(lam, 10)), lam)
    lam_scaled = M.scaled_by_norm_estimate(lam)
    out = {}
    for name, (model, _) in models.items():
        r = M.model_residuals(model, lam_scaled, torch.float64)
        out[name] = (r, M.score(r, lam))
    for name, f in REFERENCES.items():
        r = f(lam)
        out[name] = (r, M.score(r, lam))
    return out, cheb


def neumann_reference(lam):
    """log of the 1024-term series' residual (1 - lambda_min/lambda_max)^1024, floored at 2^-24."""
    return (NEUMANN_TERMS * torch.log1p(-lam.min(dim=1).values / lam.max(dim=1).values)).clamp_min(math.log(FLOOR))


def failures(res, sc, cheb, log_ref):
    return {'series': sc < 1, 'neumann': torch.log(res) > log_ref, 'above_1': res > 1, 'cheb': sc < cheb}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    ap.add_argument('--seed', type=int, default=20261110)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_robustness.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', datetime.date.today().isoformat(), 'step1_robustness.csv'))
    a = ap.parse_args()

    models = M.load_models(a.models)
    names = list(models) + list(REFERENCES)
    sets = {'dimension 1000, %d spectra' % LARGE: [draw(a.seed, LARGE, 1000)],
            'training sizes, %d each' % PER_SIZE: [draw(a.seed + d, PER_SIZE, d) for d in SIZES]}

    lines = ['# Step 1 against the 0.1% target', '',
             'Written by `phase1_logm/tools/step1/robustness.py` on %s, seed %d. Scores as in '
             '`step1_matrix_product_baselines.md` (eigenvalue level, float64). Target: fewer than 0.1%% of the '
             'matrices below the series, the 10-term series of the meeting and, as agreed with Oleg on 3 November, '
             'the 1024-term series (floored at float32 rounding, 2^-24). The last three rows are references at the '
             'same 10 products, given the exact lambda_min and lambda_max.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), a.seed), '',
             '## Hypotheses, stated before the run', ''] + ['- ' + h for h in HYPOTHESES] + ['']
    csv_rows, pooled = [], {n: {k: [] for _, k in KINDS} for n in names}
    pooled_kappa, pooled_size = [], []
    for set_name, parts in sets.items():
        per = {n: {k: [] for _, k in KINDS} for n in names}
        scores, kappas, sizes = {n: [] for n in names}, [], []
        for lam in parts:
            out, cheb = evaluate(lam, models)
            log_ref = neumann_reference(lam)
            kap = kappa_of(lam)
            kappas.append(kap)
            sizes.append(torch.full((lam.shape[0],), lam.shape[1]))
            for n in names:
                r, s = out[n]
                scores[n].append(s)
                for k, f in failures(r, s, cheb, log_ref).items():
                    per[n][k].append(f)
                for i in range(lam.shape[0]):
                    csv_rows.append([set_name, i, lam.shape[1], '%.6g' % kap[i].item(), n, '%.6e' % r[i].item(),
                                     '%.6g' % s[i].item(), '%.6g' % cheb[i].item(), '%.6e' % math.exp(log_ref[i].item())])
        kappas, sizes = torch.cat(kappas), torch.cat(sizes)
        pooled_kappa.append(kappas)
        pooled_size.append(sizes)
        total = len(kappas)
        lines += ['## %s' % set_name.capitalize(), '',
                  'condition number: median %.3g, largest %.3g.' % (kappas.median(), kappas.max()), '',
                  '| Model | Mean score | Worst score | ' + ' | '.join('%s: count (fraction, 95%% upper bound)' % label for label, _ in KINDS)
                  + ' | Meets 0.1%: the series | Meets 0.1%: the 1024-term series |',
                  '|---|---|---|' + '---|' * len(KINDS) + '---|---|']
        for n in names:
            s = torch.cat(scores[n])
            cells = []
            for _, k in KINDS:
                f = torch.cat(per[n][k])
                pooled[n][k].append(f)
                c = int(f.sum())
                cells.append('%d (%.2g%%, %.2g%%)' % (c, 100 * c / total, 100 * upper95(c, total)))
            verdicts = [verdict(int(torch.cat(per[n][k]).sum()), total) for k in ('series', 'neumann')]
            lines.append('| %s | %.1f | %.2f | %s | %s |' % (n, s.mean(), s.min(), ' | '.join(cells), ' | '.join(verdicts)))
        if len(parts) > 1:
            lines += ['', 'Below the series, by size (count of %d):' % PER_SIZE, '',
                      '| Model | ' + ' | '.join(str(d) for d in SIZES) + ' |', '|---|' + '---|' * len(SIZES)]
            for n in names:
                f = torch.cat(per[n]['series'])
                lines.append('| %s | %s |' % (n, ' | '.join(str(int(f[sizes == d].sum())) for d in SIZES)))
            lines += ['', 'Below the 1024-term series, by size (fraction of the %d):' % PER_SIZE, '',
                      '| Model | ' + ' | '.join(str(d) for d in SIZES) + ' |', '|---|' + '---|' * len(SIZES)]
            for n in names:
                f = torch.cat(per[n]['neumann'])
                lines.append('| %s | %s |' % (n, ' | '.join('%.1f%%' % (100 * f[sizes == d].double().mean()) for d in SIZES)))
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
    lines += ['', 'Below the 1024-term series (floored at 2^-24), as a fraction of the band\'s matrices:', '',
              '| Model | ' + ' | '.join(band_name(*BANDS[i]) for i in used) + ' |', '|---|' + '---|' * len(used)]
    for n in names:
        fn = torch.cat(pooled[n]['neumann'])
        lines.append('| %s | %s |' % (n, ' | '.join('%.1f%%' % (100 * fn[masks[i]].double().mean()) for i in used)))
    lines += ['', 'The eigenvalue level ignores rounding: on a dense matrix in float32 a model at score s also meets '
              'the precision limits of T71 (`inference_precision.md`). The norm estimate is the evaluation\'s, without '
              'the training\'s random factor. The floor 2^-24 is float32\'s unit roundoff; the 1024-term series is '
              'below it for kappa under about 62.', '']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    header = ['set', 'matrix', 'size', 'kappa', 'model', 'residual', 'score', 'chebyshev_10_score', 'neumann_1024_floored_residual']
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
