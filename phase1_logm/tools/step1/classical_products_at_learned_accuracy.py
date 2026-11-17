#!/usr/bin/env python
"""The inverse at fixed accuracy against two more classical methods (Records, 11 November, for Michael's talk slide).

Same matrices, models and residual as cheb_fixed_accuracy.py (Part D's dimension-1000 set, 10,240 spectra, the 10 standard
models with log input, exact rescaling). For the learned residual r of a matrix with condition number kappa, the Neumann
series of m terms has residual (1 - 1/kappa)^m, so it needs m = log r / log(1 - 1/kappa) terms (the "score" of the earlier
slides is m / 10). Then:
  - Newton-Schulz doubles the number of terms per iteration: k iterations give 2^k terms and cost 2k - 2 products (the
    count checked in matrix_product_baselines: 5 iterations 8 products, 6 iterations 10, 10 iterations 18). It needs the
    smallest k with 2^k >= m.
  - The Neumann series evaluated directly by Paterson-Stockmeyer (degree m - 1) costs ps_count(m - 1) products.
Both are derived from the learned residual by arithmetic, no new matrix computation, so they are exact for the model's
residual as the trainer measures it. Reported per kappa band: the median over seeds of the band median.

    python phase1_logm/tools/step1/classical_products_at_learned_accuracy.py
"""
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
DIRS = [os.path.join(ROOT, 'job_summary', '2026-11-06', 'q1300_inlog'), os.path.join(ROOT, 'job_summary', '2026-11-07', 'q1300_inlog')]
OUT = os.path.join(ROOT, 'phase1_logm', 'results', 'step1_classical_products.md')


def band_name(lo, hi):
    f = lambda x: ('%.0e' % x).replace('e+0', 'e')  # noqa: E731
    return 'below %s' % f(hi) if lo == 0 else ('above %s' % f(lo) if hi == math.inf else '%s to %s' % (f(lo), f(hi)))


def main():
    lam = M.scaled_by_norm_estimate(draw(20261110, 10240, 1000))
    kappa = lam.max(dim=1).values / lam.min(dim=1).values
    models = M.load_models(DIRS)
    names = list(models)
    terms = {}
    for n in names:
        res = M.model_residuals(models[n][0], lam, torch.float64)
        res = res.clamp(min=1e-300, max=1 - 1e-12)
        terms[n] = torch.log(res) / torch.log1p(-1 / kappa)          # Neumann terms m for the same residual
        print(n, 'done', flush=True)
    lines = ['# The inverse at fixed accuracy: Newton-Schulz and the Neumann series (Records, 11 November)', '',
             'Tool: `phase1_logm/tools/step1/classical_products_at_learned_accuracy.py`. Part D\'s dimension-1000 set (10240 '
             'spectra); %d standard models (log input, exact, seeds 8000 to 8900). The learned models cost 10 products. '
             'Terms m = log r / log(1 - 1/kappa) of the Neumann series with the learned residual r. Newton-Schulz: 2^k terms for '
             '2k - 2 products. Neumann series by Paterson-Stockmeyer: ps_count(m - 1) products. Median over seeds of the band '
             'median.' % len(names), '',
             '| kappa band | matrices | Neumann terms for the learned accuracy | Newton-Schulz products | Neumann series products (PS) |',
             '|---|---|---|---|---|']
    rows = []
    for lo, hi in BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if int(s.sum()) == 0:
            continue
        m = float(np.median([terms[n][s].median().item() for n in names]))
        k = max(1, math.ceil(math.log2(max(m, 2))))
        ns = 2 * k - 2
        ps = M.ps_count(max(1, int(math.ceil(m)) - 1))
        rows.append((band_name(lo, hi), int(s.sum()), m, ns, ps))
        lines.append('| %s | %d | %.0f | %d | %d |' % (band_name(lo, hi), int(s.sum()), m, ns, ps))
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
