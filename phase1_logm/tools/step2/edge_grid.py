#!/usr/bin/env python
"""Step 2's first runs at the edge and between and beyond the eigenvalues (head's request 4, 10 November).

Edge: 640 spectra of dimension 1000 (condition_number.draw, seed 20261112) mapped by lambda -> lambda^q to
kappa = 3e5 and 1e6 (condition_number.power_map, as step 1's Parts C and F), scored as kappa_bands.py does (digits over
s_1024, worse than s_1024, worse than s_11, against s_11 and Chebyshev 11 and 36 on the exact interval), plus the matrices
whose error is not finite.

Grid: the polynomial X(x) whose coefficients come from the real spectrum (the network's input, its 10 extreme
eigenvalues, float32), evaluated by run_exact in float64 on each set of points separately. Under the exact state the
recurrence equals the unnormalized one, so the points in the block rms do not change X mathematically; but one run on
all the points together fails in float32, because X is huge above lambda_max for some models and that region then
dominates the rms (first run: X at the eigenvalues changed by 99%). Checked: X at the eigenvalues, float64 run against
the trainer's float32 run, the largest difference printed. Absolute errors |X(x) - log x| on:
  - the eigenvalues;
  - the interval: a geometric grid of 2000 points on [lambda_min, lambda_max];
  - below: 200 points on [lambda_min / 2, lambda_min), as if the smallest eigenvalue were up to twice smaller than the
    network's input says;
  - above: 200 points on (lambda_max, 1.25 lambda_max].
Per kappa band, the medians over matrices of: rms on the interval / rms at the eigenvalues; max on the interval / max at
the eigenvalues; max below / max at the eigenvalues; max above / max at the eigenvalues; for each model and for
Chebyshev 36 on the exact interval. 512 spectra of dimension 1000 (seed 20261113). In float32 (the models) and float64
(Chebyshev).

    python phase1_logm/tools/step2/edge_grid.py [--models DIR] [--out MD]
"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import run_exact  # noqa: E402
from utils.logm_loss import chebyshev_log  # noqa: E402
from condition_number import draw, power_map  # noqa: E402
from kappa_bands import (BANDS, LN10, band_name, cheb_log_e, device, fmt, load_models, model_log_e, pct, scaled,  # noqa: E402
                         series_log_e)

GRID, SIDE = 2000, 200


def edge(models, lines):
    lam0 = draw(20261112, 640, 1000)
    names = list(models)
    refs = ['s_11', 'Chebyshev 11', 'Chebyshev 36']
    lines += ['## The edge: 640 spectra of dimension 1000 mapped to a condition number', '',
              '| set | ' + ' | '.join(refs + names) + ' |', '|---|' + '---|' * len(refs + names)]
    rows2 = []
    for label, lam_raw in [('natural (kappa %.0e to %.0e)' % ((lam0[:, 0] / lam0[:, -1]).min(), (lam0[:, 0] / lam0[:, -1]).max()), lam0),
                           ('mapped to 3e5', power_map(lam0, 3e5)), ('mapped to 1e6', power_map(lam0, 1e6))]:
        lam = scaled(lam_raw)
        ser = series_log_e(lam, 1024)
        R = {'s_11': series_log_e(lam, 11), 'Chebyshev 11': cheb_log_e(lam, 11), 'Chebyshev 36': cheb_log_e(lam, 36)}
        for k, (m, dt) in models.items():
            R[k] = model_log_e(m, dt, lam)
        dig = {k: -(v - ser) / LN10 for k, v in R.items()}
        lines.append('| %s, digits mean / median | %s |' % (label, ' | '.join('%s / %s' % (fmt(dig[k].mean().item()), fmt(dig[k].median().item())) for k in refs + names)))
        rows2.append('| %s | %s | %s | %s |' % (label, ' | '.join(pct(int((dig[k] < 0).sum()), 640) for k in names),
                                                ' | '.join(pct(int((R[k] > R['s_11']).sum()), 640) for k in names),
                                                ' | '.join(str(int((~torch.isfinite(R[k])).sum())) for k in names)))
    lines += ['', '| set | ' + ' | '.join('%s, worse than s_1024' % k for k in names) + ' | ' +
              ' | '.join('%s, worse than s_11' % k for k in names) + ' | ' + ' | '.join('%s, not finite' % k for k in names) + ' |',
              '|---|' + '---|' * (3 * len(names))] + rows2 + ['']


def grid_errors(X, x, n_eig):
    """|X - log x| split into eigenvalues, interval, below, above (the order in which the points were concatenated)."""
    e = (X.double() - torch.log(x.double())).abs()
    eig = e[:, :n_eig]
    intv = torch.cat([eig, e[:, n_eig:n_eig + GRID]], dim=1)
    below = e[:, n_eig + GRID:n_eig + GRID + SIDE]
    above = e[:, n_eig + GRID + SIDE:]
    return dict(rms_eig=eig.pow(2).mean(1).sqrt(), rms_int=e[:, n_eig:n_eig + GRID].pow(2).mean(1).sqrt(),
                max_eig=eig.max(1).values, max_int=intv.max(1).values, max_below=below.max(1).values,
                max_above=above.max(1).values)


def points(lam):
    lo, hi = lam[:, -1:], lam[:, :1]
    t = torch.linspace(0, 1, GRID, dtype=torch.float64)
    s = torch.linspace(0, 1, SIDE + 1, dtype=torch.float64)[:-1]
    grid = lo * (hi / lo) ** t
    below = (lo / 2) * 2 ** s
    above = hi * 1.25 ** (1 - s)
    return torch.cat([lam, grid, below, above], dim=1)


def grid(models, lines):
    lam = scaled(draw(20261113, 512, 1000))
    kappa = lam[:, 0] / lam[:, -1]
    pts = points(lam)
    n = lam.shape[1]
    res, check = {}, 0.0
    # each region in its own run, in float64 with the network's coefficients (float32): a region where X is huge
    # (above lambda_max) would otherwise dominate the block rms and wash out the others
    cuts = [0, n, n + GRID, n + GRID + SIDE, n + GRID + 2 * SIDE]
    for k, (m, dt) in models.items():
        outs = []
        with torch.no_grad():
            for c, p in zip(lam.split(128), pts.split(128)):
                _, coeffs, _ = m(c.to(device=device, dtype=dt), coeff_only=True)
                coeffs = [x.double() for x in coeffs]
                parts = []
                for i in range(4):
                    pp = p[:, cuts[i]:cuts[i + 1]].to(device)
                    q1, l1, _ = run_exact(pp, coeffs, torch.ones_like(pp))
                    parts.append(q1 * torch.exp(l1))
                X = torch.cat(parts, dim=1)
                c32 = c.to(device=device, dtype=dt)
                q0, l0, _ = run_exact(c32, [x.to(dt) for x in coeffs], torch.ones_like(c32))
                X0 = q0.double() * torch.exp(l0.double())
                check = max(check, ((X[:, :n] - X0).abs().max() / X0.abs().max()).item())
                outs.append(X.cpu())
        res[k] = grid_errors(torch.cat(outs), pts, n)
    cheb = torch.cat([chebyshev_log(p.to(device), c[:, -1:].to(device), c[:, :1].to(device), 36).cpu()
                      for c, p in zip(lam.split(128), pts.split(128))])
    res['Chebyshev 36'] = grid_errors(cheb, pts, n)
    names = list(res)
    lines += ['## Between and beyond the eigenvalues: 512 spectra of dimension 1000', '',
              'X at the eigenvalues, float64 run against the float32 run on the eigenvalues alone (the trainer\'s): '
              'largest difference relative to max |X|, %.1e.' % check, '']
    for title, num, den in [('rms on the interval / rms at the eigenvalues', 'rms_int', 'rms_eig'),
                            ('max on the interval / max at the eigenvalues', 'max_int', 'max_eig'),
                            ('max on [lambda_min / 2, lambda_min) / max at the eigenvalues', 'max_below', 'max_eig'),
                            ('max on (lambda_max, 1.25 lambda_max] / max at the eigenvalues', 'max_above', 'max_eig'),
                            ('max |X - log x| at the eigenvalues (absolute)', 'max_eig', None),
                            ('max |X - log x| on [lambda_min / 2, lambda_min) (absolute)', 'max_below', None)]:
        lines += ['### %s, median over matrices' % title, '', '| kappa band | matrices | ' + ' | '.join(names) + ' |',
                  '|---|---|' + '---|' * len(names)]
        for lo, hi in BANDS + [(0, math.inf)]:
            sel = (kappa >= lo) & (kappa < hi)
            if int(sel.sum()) == 0:
                continue
            cells = []
            for k in names:
                v = res[k][num][sel] if den is None else res[k][num][sel] / res[k][den][sel]
                cells.append('%.3g' % v.median().item())
            lines.append('| %s | %d | %s |' % ('all' if (lo, hi) == (0, math.inf) else band_name(lo, hi), int(sel.sum()), ' | '.join(cells)))
        lines.append('')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_edge_grid.md'))
    a = ap.parse_args()
    models = load_models(a.models)
    lines = ['# Step 2, first runs: the edge and the dense grid', '', 'Tool: `phase1_logm/tools/step2/edge_grid.py`.', '']
    edge(models, lines)
    grid(models, lines)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
