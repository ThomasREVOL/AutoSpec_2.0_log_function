#!/usr/bin/env python
"""The interval the learned polynomial is built for (asked by the head on 5 November): does the network act as if
lambda_min were smaller than it is?

Part F found that below kappa = 1e3 the exact models score about as well on [lambda_min / 2, lambda_max] as at
their own eigenvalues, while the composition falls from about 470 to 159. That would fit a polynomial built for an
interval wider than [lambda_min, lambda_max], as if the network hedged on lambda_min. An asymmetric cost would
explain it: assuming lambda_min too large makes the residual blow up below it (the exponential guard, or r > 1);
assuming it too small only costs accuracy.

For each model and spectrum (divided by the evaluation's norm estimate, as in Part A), with the coefficients and
scales of the real spectrum (dense_grid.polynomial_at), let e(x) = x P(x) / M, M the largest |x P(x)| at the
eigenvalues (the trainer's normalization), and t the largest |1 - e(x)| on [lambda_min, lambda_max] (the
eigenvalues, a geometric grid and Chebyshev nodes; t is the model's own residual to within the grid, Part F). Then
l_eff is the smallest x <= lambda_min such that |1 - e| stays at or below t (1 + TOL) on the whole of [x, lambda_max],
found on a geometric grid and the Chebyshev nodes of [lambda_min / EXT, lambda_min]. The report gives lambda_min /
l_eff by condition number. References: the compositions of degree 2 x 6 (Chebyshev of degree 63) and 5 x 3 (degree
124) on the exact interval, for which 1 - x P(x) grows as soon as x leaves [lambda_min, lambda_max], so their ratio
is 1 by construction (a check of the method). A ratio above EXT is reported as censored.
A second table separates the interval from the quality on it: the Chebyshev-equivalent degree, the degree m whose
Chebyshev polynomial on an interval of condition number k has the same trainer's residual t, m + 1 =
acosh((2 - t) / t) / acosh((k + 1) / (k - 1)), with k = kappa (the real interval) and k = kappa lambda_min / l_eff
(the effective one). The compositions give 63 and 124 on both.

Spectra: Part A's held-out half (640, dimension 1000), and Part D's dimension-1000 set (robustness.py, seed
20261110): all its matrices with kappa below 1e3 and every 8th of the others.

    python phase1_logm/tools/step1/effective_interval.py [--models DIR ...] [--out MD]

Writes phase1_logm/results/step1_effective_interval.md and every matrix's numbers to --csv (default
job_summary/<today>/step1_effective_interval.csv, ignored by git).
"""
import argparse
import csv
import datetime
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import matrix_product_baselines as M  # noqa: E402
import condition_number as C  # noqa: E402
from dense_grid import polynomial_at  # noqa: E402

GRID = 4000                   # geometric points on each of the two intervals
NODES = 16384                 # Chebyshev nodes on each: a degree-1025 polynomial is at most 1.005 times its
                              # largest value at the nodes (Ehlich and Zeller)
EXT = 1e4                     # how far below lambda_min the scan goes
TOL = 0.005                   # the nodes' resolution. Where the residual is close to 1 (large kappa), a polynomial
                              # built for the exact interval rises slowly below it, so the references' ratio there
                              # shows the measure's floor
CHUNK = 16
BANDS = [(0, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, 1e4), (1e4, math.inf)]
PART_D_SEED, PART_D_SIZE = 20261110, 10240
REFERENCES = {'composition 2 x 6 (degree 63)': 64, 'composition 5 x 3 (degree 124)': 125}

HYPOTHESES = [
    "The head's, written before the run (5 November). At small kappa, lambda_min / l_eff is well above 1 for every "
    "model: the network acts as if kappa were larger. Then the next arm would be an input that resolves small "
    "eigenvalues (for example log eigenvalues) instead of capacity. At large kappa, where the models win, "
    "lambda_min / l_eff is close to 1. If instead it is close to 1 at small kappa too, the polynomial is aimed at the "
    "right interval but suboptimal on it, which points to optimization (H2 of sessions/tasks/2026-11-05_small_kappa.md).",
    "What the run can test: where each polynomial stops being as good as on its own spectrum, below lambda_min. It "
    "cannot say why the network chose that interval, nor whether another input would change it.",
]


def grid(lo, hi):
    t = torch.linspace(0, 1, GRID, dtype=lo.dtype).unsqueeze(0)
    k = torch.arange(1, NODES + 1, dtype=lo.dtype).unsqueeze(0)
    cheb = (hi + lo) / 2 - (hi - lo) / 2 * torch.cos((2 * k - 1) * math.pi / (2 * NODES))
    return torch.cat([lo * (hi / lo) ** t, cheb], dim=1)


def l_eff_ratio(e, n_eig, n_inside, below):
    """lambda_min / l_eff per spectrum. e: x P(x) at [eigenvalues, inside points, below points]; below: the below
    points' x, (B, k), with lambda_min in column 0 of the result's reference. Returns (ratio, censored)."""
    m = e[:, :n_eig].abs().max(dim=1, keepdim=True).values
    dev = (1 - e / m).abs()
    t = dev[:, :n_eig + n_inside].max(dim=1, keepdim=True).values
    xb, db = below, dev[:, n_eig + n_inside:]
    order = xb.argsort(dim=1, descending=True)                    # from lambda_min down
    xb, db = xb.gather(1, order), db.gather(1, order)
    over = db > t * (1 + TOL)
    first = torch.where(over.any(dim=1), over.float().argmax(dim=1), torch.full_like(over[:, 0], xb.shape[1], dtype=torch.long))
    lo = xb[:, :1]
    # l_eff: the last point before the first one over the threshold (lambda_min itself if the first is over)
    l_eff = torch.where(first > 0, xb.gather(1, (first - 1).clamp_min(0).unsqueeze(1)).squeeze(1), lo.squeeze(1))
    return lo.squeeze(1) / l_eff, ~over.any(dim=1), t.squeeze(1)


def measure_model(model, lam_s):
    ratios, cens, res = [], [], []
    for ls in lam_s.split(CHUNK):
        lo, hi = ls.min(dim=1, keepdim=True).values, ls.max(dim=1, keepdim=True).values
        inside, below = grid(lo, hi), grid(lo / EXT, lo)
        e, _ = polynomial_at(model, ls, torch.cat([inside, below], dim=1))
        r, c, t = l_eff_ratio(e, ls.shape[1], inside.shape[1], below)
        ratios.append(r), cens.append(c), res.append(t)
    return torch.cat(ratios), torch.cat(cens), torch.cat(res)


def measure_reference(degree_plus_one, lam_s):
    ratios, cens, res = [], [], []
    for ls in lam_s.split(CHUNK):
        lo, hi = ls.min(dim=1, keepdim=True).values, ls.max(dim=1, keepdim=True).values
        inside, below = grid(lo, hi), grid(lo / EXT, lo)
        x = torch.cat([ls, inside, below], dim=1)
        d = M.cheb_T(degree_plus_one, (hi + lo - 2 * x) / (hi - lo)) / M.cheb_T(degree_plus_one, (hi + lo) / (hi - lo))
        r, c, t = l_eff_ratio(1 - d, ls.shape[1], inside.shape[1], below)
        ratios.append(r), cens.append(c), res.append(t)
    return torch.cat(ratios), torch.cat(cens), torch.cat(res)


def band_name(lo, hi):
    return '%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf')


def summary(ratio, cens, kappa):
    cells = []
    for lo, hi in BANDS:
        sel = (kappa >= lo) & (kappa < hi)
        if not sel.any():
            cells.append('-')
            continue
        q = torch.quantile(ratio[sel].double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
        cells.append('%.3g (%.3g to %.3g)%s' % (q[1], q[0], q[2], ', %d censored' % int(cens[sel].sum()) if cens[sel].any() else ''))
    return ' | '.join(cells)


def cheb_degree(t, k):
    """The Chebyshev-equivalent degree of a trainer's residual t on an interval of condition number k."""
    t = t.double()
    m = torch.acosh((2 - t) / t) / torch.acosh((k + 1) / (k - 1)) - 1
    return torch.where((t > 0) & (t < 1), m, torch.full_like(m, float('nan')))


def degree_summary(deg_real, deg_eff, kappa):
    cells = []
    for lo, hi in BANDS:
        sel = (kappa >= lo) & (kappa < hi)
        a, b = deg_real[sel], deg_eff[sel]
        cells.append('%.0f -> %.0f' % (a.nanmedian().item(), b.nanmedian().item()) if sel.any() else '-')
    return ' | '.join(cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-04', 'q1300_exact'),
                                                     os.path.join(ROOT, 'job_summary', '2026-11-05', 'q1300_neu1')])
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_effective_interval.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', datetime.date.today().isoformat(), 'step1_effective_interval.csv'))
    a = ap.parse_args()

    models = {n: m for n, (m, tr) in M.load_models(a.models).items() if tr == 'quadratic'}
    lam_d = C.draw(PART_D_SEED, PART_D_SIZE, 1000)
    k_d = C.kappa_of(lam_d)
    keep = (k_d < 1e3) | (torch.arange(lam_d.shape[0]) % 8 == 0)
    sets = {'Part A\'s held-out draw (640)': C.part_a_draw()[640:],
            'Part D\'s dimension-1000 set: kappa below 1e3 (all %d) and every 8th above (%d)'
            % (int((k_d < 1e3).sum()), int((keep & (k_d >= 1e3)).sum())): lam_d[keep]}

    lines = ['# The interval the learned polynomial is built for', '',
             'Written by `phase1_logm/tools/step1/effective_interval.py` on %s. Models: %s. See the tool\'s docstring '
             'for the method: lambda_min / l_eff, where l_eff is the lowest point down to which the polynomial stays as '
             'good as on [lambda_min, lambda_max] (its normalized residual within %d%% of its largest value there). '
             'Median by condition number, interquartile range in brackets; scanned down to lambda_min / %.0e.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), ', '.join(models), round(100 * TOL), EXT), '',
             '## Hypotheses, stated before the run', ''] + ['- ' + h for h in HYPOTHESES] + ['']
    rows = []
    for set_name, lam in sets.items():
        lam_s = M.scaled_by_norm_estimate(lam)
        kappa = C.kappa_of(lam)
        lines += ['## %s' % set_name, '', '| Polynomial | ' + ' | '.join(band_name(*b) for b in BANDS) + ' |',
                  '|---|' + '---|' * len(BANDS),
                  '| (matrices) | ' + ' | '.join(str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in BANDS) + ' |']
        results = {name: measure_reference(d, lam_s) for name, d in REFERENCES.items()}
        results.update({name: measure_model(m, lam_s) for name, m in models.items()})
        for name, (ratio, cens, res) in results.items():
            lines.append('| %s | %s |' % (name, summary(ratio, cens, kappa)))
            rows += [[set_name, i, '%.6g' % kappa[i].item(), name, '%.6g' % ratio[i].item(), int(cens[i]), '%.6e' % res[i].item()]
                     for i in range(lam.shape[0])]
        lines += ['', 'Chebyshev-equivalent degree, median: on [lambda_min, lambda_max] -> on [l_eff, lambda_max] '
                  '(nan where the residual is at the float64 floor).', '',
                  '| Polynomial | ' + ' | '.join(band_name(*b) for b in BANDS) + ' |', '|---|' + '---|' * len(BANDS)]
        for name, (ratio, cens, res) in results.items():
            k = kappa.double()
            lines.append('| %s | %s |' % (name, degree_summary(cheb_degree(res, k), cheb_degree(res, k * ratio.double()), kappa)))
        lines.append('')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['set', 'matrix', 'kappa', 'polynomial', 'lambda_min_over_l_eff', 'censored', 'residual_on_interval'])
        w.writerows(rows)
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
