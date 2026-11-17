#!/usr/bin/env python
"""Oracle check, Part 3b (head, 16 November): are the best interval-only coefficients a smooth function of kappa?

On a fine grid of kappa (--per_decade points per decade, from --kmin to --kmax), at a fixed scale (lambda_max = 0.5, the
norm-estimate scale with u = 1), fit one coefficient set per kappa on --n_fit spectra of WK's training mix set to that
interval (oracle_interval.py's fit: Adam from WK's coefficients for the interval, seeds 8000 and 8100, then L-BFGS).
Fitting uses training-mix spectra only, never a test matrix.

Smoothness is judged by what matters, the error, and also by the coefficients:
  - every grid point is fitted independently;
  - at each interior point, the coefficients linearly interpolated (in log kappa) between its two neighbours' fitted
    sets are evaluated on --n_val fresh spectra at that point: interpolated error / fitted error near 1 means a table
    with interpolation works there; large values mean neighbouring fits sit in different basins;
  - WK's error on the same fresh spectra, and the relative jump |c(k_i) - c(k_{i-1})| / |c(k_i)| of the coefficient
    vector between neighbours; and a few coefficients tabulated.

    python phase1_logm/tools/step2/oracle_grid.py [--kmin 1e2] [--kmax 1e5] [--per_decade 20]
    python phase1_logm/tools/step2/oracle_grid.py --kmax 251.19 --starts "WK s8100" --tag _s8100   (seed-switch check)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
from model.logm_model import COEFF_NAMES  # noqa: E402

device = O.device
LAM_MAX = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kmin', type=float, default=1e2)
    ap.add_argument('--kmax', type=float, default=1e5)
    ap.add_argument('--per_decade', type=int, default=20)
    ap.add_argument('--n_fit', type=int, default=64)
    ap.add_argument('--n_val', type=int, default=64)
    ap.add_argument('--adam_steps', type=int, default=300)
    ap.add_argument('--adam_lr', type=float, default=3e-3)
    ap.add_argument('--lbfgs_rounds', type=int, default=3)
    ap.add_argument('--lbfgs_iters', type=int, default=50)
    ap.add_argument('--out', default=O.OUT)
    ap.add_argument('--starts', default='WK s8000,WK s8100', help='comma-separated start models (16 November: '
                    'seed 8100 alone, to check the seed-switch points)')
    ap.add_argument('--tag', default='', help='suffix of the output file, interval_grid<tag>.json')
    a = ap.parse_args()
    models = O.load_models()
    wk_tags = a.starts.split(',')
    fit_pool, val_pool = I.shape_pool(a.n_fit, 21), I.shape_pool(a.n_val, 22)
    n = int(round(math.log10(a.kmax / a.kmin) * a.per_decade)) + 1
    grid = np.logspace(math.log10(a.kmin), math.log10(a.kmax), n)
    rows = []
    for k in grid:
        t0 = time.time()
        lam_fit = I.at_interval(fit_pool, k, LAM_MAX).to(device)
        lam_val = I.at_interval(val_pool, k, LAM_MAX).to(device)
        logn_fit = torch.log(lam_fit / lam_fit[:, :1]).norm(dim=1)
        logn_val = torch.log(lam_val / lam_val[:, :1]).norm(dim=1)
        st = O.starts({t: models[t] for t in wk_tags}, lam_val[:1].cpu())       # WK's coefficients for this interval
        c, hist = I.fit([st[t].to(device) for t in wk_tags], lam_fit, logn_fit, a.adam_steps, a.adam_lr,
                        a.lbfgs_rounds, a.lbfgs_iters)
        with torch.no_grad():
            rel = lambda cc: torch.exp(0.5 * O.objective(cc.to(device).expand(lam_val.shape[0], -1, -1), lam_val)) / logn_val  # noqa: E731
            e_fit = rel(c).median().item()
            e_wk = float(np.median([rel(st[t]).median().item() for t in wk_tags]))
        rows.append(dict(kappa=float(k), C=c[0].cpu().tolist(), val_fit=e_fit, val_WK=e_wk, fit_hist=hist))
        print('kappa %.3g | fitted %.2e | WK %.2e | WK / fitted %.2f | %.0f s' % (k, e_fit, e_wk, e_wk / e_fit, time.time() - t0),
              flush=True)
    # interpolation test at interior points: neighbours' coefficients, linear in log kappa, evaluated on fresh spectra
    for i in range(1, len(rows) - 1):
        k = rows[i]['kappa']
        w = (math.log(k) - math.log(rows[i - 1]['kappa'])) / (math.log(rows[i + 1]['kappa']) - math.log(rows[i - 1]['kappa']))
        ci = (1 - w) * torch.tensor(rows[i - 1]['C'], dtype=torch.float64) + w * torch.tensor(rows[i + 1]['C'], dtype=torch.float64)
        lam_val = I.at_interval(val_pool, k, LAM_MAX).to(device)
        logn_val = torch.log(lam_val / lam_val[:, :1]).norm(dim=1)
        with torch.no_grad():
            e = torch.exp(0.5 * O.objective(ci[None].to(device).expand(lam_val.shape[0], -1, -1), lam_val)) / logn_val
        rows[i]['val_interp'] = e.median().item()
        c0, c1 = np.array(rows[i - 1]['C']), np.array(rows[i]['C'])
        rows[i]['jump'] = float(np.linalg.norm(c1 - c0) / np.linalg.norm(c1))
    json.dump(dict(args=vars(a), coeff_names=COEFF_NAMES, rows=rows), open(os.path.join(a.out, 'interval_grid%s.json' % a.tag), 'w'), indent=1)
    inner = rows[1:-1]
    r = [x['val_interp'] / x['val_fit'] for x in inner]
    print('interpolated / fitted at %d interior points: median %.2f, 90th percentile %.2f, max %.2f; '
          'interpolated / WK: median %.2f, max %.2f; coefficient jump between neighbours: median %.3f, max %.3f' % (
              len(inner), float(np.median(r)), float(np.percentile(r, 90)), max(r),
              float(np.median([x['val_interp'] / x['val_WK'] for x in inner])), max(x['val_interp'] / x['val_WK'] for x in inner),
              float(np.median([x['jump'] for x in inner])), max(x['jump'] for x in inner)))


if __name__ == '__main__':
    main()
