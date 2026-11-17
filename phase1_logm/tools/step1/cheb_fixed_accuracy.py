#!/usr/bin/env python
"""Step 1 (the inverse) at fixed accuracy against Chebyshev with the true extremes, by Paterson-Stockmeyer (head's
request, 11 November, so that Michael's step 1 slide uses the same fair baseline as step 2).

For each matrix of Part D's dimension-1000 set (10,240 spectra, condition_number.draw seed 20261110, divided by the
trainer's norm estimate), the step 1 model's residual r (the trainer's measure, max |1 - lambda P| with lambda P scaled
to a maximum of 1) and the smallest Paterson-Stockmeyer budget p whose Chebyshev polynomial of degree d reaches it on the
exact interval: d is the largest degree with ps_count(d) <= p, and Chebyshev's residual has the closed form
2 eps / (1 + eps), eps = 1 / T_{d+1}((kappa + 1) / (kappa - 1)) (checked against matrix_product_baselines'
chebyshev_residuals). The learned models cost 10 products. Reported per kappa band: the median over seeds of the band
median of the products Chebyshev needs, and its ratio to 10.

Models: the standard step 1 configuration (log input, exact, D141), seeds 8000 to 8900:
job_summary/2026-11-06/q1300_inlog and job_summary/2026-11-07/q1300_inlog.

    python phase1_logm/tools/step1/cheb_fixed_accuracy.py [--out MD]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1'):
    sys.path.insert(0, os.path.join(ROOT, d))
import matrix_product_baselines as M  # noqa: E402
from condition_number import draw  # noqa: E402

BANDS = [(0, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, math.inf)]
MAX_P = 400
DIRS = [os.path.join(ROOT, 'job_summary', '2026-11-06', 'q1300_inlog'), os.path.join(ROOT, 'job_summary', '2026-11-07', 'q1300_inlog')]


def band_name(lo, hi):
    f = lambda x: ('%.0e' % x).replace('e+0', 'e')  # noqa: E731
    return 'below %s' % f(hi) if lo == 0 else ('above %s' % f(lo) if hi == math.inf else '%s to %s' % (f(lo), f(hi)))


def cheb_residual(kappa, d):
    """2 eps / (1 + eps), eps = 1 / T_{d+1}(y0), y0 = (kappa + 1) / (kappa - 1), in log space (no overflow)."""
    y0 = (kappa + 1) / (kappa - 1)
    a = (d + 1) * torch.acosh(y0)
    log_T = a + torch.log1p(torch.exp(-2 * a)) - math.log(2)          # log cosh(a)
    eps = torch.exp(-log_T)
    return 2 * eps / (1 + eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_cheb_fixed_accuracy.md'))
    ap.add_argument('--num', type=int, default=10240)
    a = ap.parse_args()
    lam = M.scaled_by_norm_estimate(draw(20261110, a.num, 1000))
    kappa = lam.max(dim=1).values / lam.min(dim=1).values
    # check the closed form against the recurrence on 64 spectra
    table = M.chebyshev_residuals(lam[:64], 60)
    closed = torch.stack([cheb_residual(kappa[:64], d) for d in range(61)])
    above = closed > 1e-10                                              # below, the recurrence sits at float64 rounding
    ok = ((table - closed).abs() / closed)[above].max().item()
    degs = list(range(0, 20000))
    cost = [M.ps_count(d) for d in range(0, 3000)]
    deg_at = {p: max(d for d in range(len(cost)) if cost[d] <= p) for p in range(0, MAX_P + 1) if p <= cost[-1]}
    models = M.load_models(DIRS)
    names = list(models)
    need = {}
    for name in names:
        res = M.model_residuals(models[name][0], lam, torch.float64)          # load_models: (model, transition)
        out = torch.full_like(res, float('nan'))
        todo = torch.ones_like(res, dtype=torch.bool)
        for p in sorted(deg_at):
            r = cheb_residual(kappa, deg_at[p])
            hit = todo & (r <= res)
            out[hit] = p
            todo &= ~hit
            if not todo.any():
                break
        need[name] = out
        print(name, 'done', flush=True)
    lines = ['# Step 1 at fixed accuracy: products Chebyshev with the true extremes (PS) needs to reach the learned residual', '',
             'Tool: `phase1_logm/tools/step1/cheb_fixed_accuracy.py`. Part D\'s dimension-1000 set (%d spectra). Models: %d step 1 '
             'models, log input, exact (seeds 8000 to 8900). The learned models cost 10 products. Closed form against the '
             'recurrence, where the residual is above 1e-10 (below, the recurrence sits at float64 rounding): largest '
             'relative difference %.1e.' % (a.num, len(names), ok), '',
             '| kappa band | matrices | Chebyshev products, median over seeds (range over seeds) | ratio to the learned 10 |',
             '|---|---|---|---|']
    for lo, hi in BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if int(s.sum()) == 0:
            continue
        meds = [need[n][s].nanmedian().item() for n in names]
        med = float(np.median(meds))
        lines.append('| %s | %d | %.0f (%.0f to %.0f) | %.1f |' % (band_name(lo, hi), int(s.sum()), med, min(meds), max(meds), med / 10))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
