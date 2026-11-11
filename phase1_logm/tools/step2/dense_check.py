#!/usr/bin/env python
"""Step 2 on real dense matrices: Oleg's inference condition (head's request 3, 10 November).

For each spectrum, a dense SPD matrix A = Q diag(lambda) Q^T (Q from the QR of a Gaussian matrix, float64). Inference
uses the matrices only, except for the network's input (Q22, open):
  1. A is divided by 2 est, est = lambda_max u with u uniform in [0.5, 1.5] (decision 3, a simulated norm estimate);
  2. the network reads the 5 largest and 5 smallest eigenvalues of A / (2 est) (the true ones for now; at inference the
     probe's estimates);
  3. the recurrence runs on the dense matrix (src/utils/logm_utils.apply_quadratic_dense, state_norm='exact',
     return_scale=True): X = q1 exp(l1), where l1 is a sum of logs of Frobenius norms of state matrices;
  4. log A = X + log(2 est) I.
It is compared with scipy.linalg.logm(A) in float64 (itself checked against Q diag(log lambda) Q^T), in float32 and in
float64 arithmetic with the same coefficients (computed by the network in its training dtype, float32). Per matrix:
  - the dense route's digits over s_1024, -log10(||log A_model - logm(A)||_F^2 / e_ser), e_ser floored as in the loss;
  - the eigenvalue route's (run_exact on the spectrum, what the trainer scores), in the same arithmetic;
  - the relative error ||log A_model - logm(A)||_F / ||logm(A)||_F;
  - the number of matrix products.
Spectra: 2 per condition-number band from generate_linsolve (condition_number.draw, seed 20261111), dimension --n.

    python phase1_logm/tools/step2/dense_check.py [--models DIR] [--n 1000] [--per_band 2] [--out MD]
"""
import argparse
import math
import os
import sys

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import run_exact  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
from utils.logm_loss import DELTA_F, log_rec_error, log_reference_error, scale_factor  # noqa: E402
from condition_number import draw  # noqa: E402
from kappa_bands import BANDS, band_name, load_models, device  # noqa: E402

LN10 = math.log(10)


def pick(n, per_band, seed=20261111):
    lam = draw(seed, 4096, n)
    kappa = lam[:, 0] / lam[:, -1]
    out = []
    for lo, hi in BANDS:
        idx = torch.nonzero((kappa >= lo) & (kappa < hi)).squeeze(1)[:per_band]
        out += [(band_name(lo, hi), lam[i]) for i in idx.tolist()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--per_band', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_dense_check.md'))
    a = ap.parse_args()
    models = load_models(a.models)
    gen = torch.Generator().manual_seed(7)
    rows = []
    for k, (band, lam_raw) in enumerate(pick(a.n, a.per_band)):
        n = lam_raw.numel()
        G = torch.randn(n, n, generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(G)
        A = (Q * lam_raw) @ Q.T
        A = (A + A.T) / 2
        L_ref = scipy.linalg.logm(A.numpy())
        L_ref = np.real(L_ref)
        L_eig = ((Q * torch.log(lam_raw)) @ Q.T).numpy()
        logm_vs_eig = np.linalg.norm(L_ref - L_eig) / np.linalg.norm(L_eig)
        scale = scale_factor(lam_raw[:1].unsqueeze(0), 0.5, torch.Generator().manual_seed(12345 + k)).item()   # 2 est
        lam = (lam_raw / scale).unsqueeze(0)
        mask = torch.ones_like(lam)
        log_e_ser = log_reference_error(lam, mask, 1024).item()
        floor = math.log(n * DELTA_F ** 2)
        for name, (m, dt) in models.items():
            with torch.no_grad():
                _, coeffs, _ = m(lam.to(device=device, dtype=dt), coeff_only=True)
            for arith in (torch.float32, torch.float64):
                cl = [c[0].to(arith) for c in coeffs]
                with torch.no_grad():
                    Ad = (A / scale).to(device=device, dtype=arith)
                    X, l1, products = apply_quadratic_dense(Ad, cl, state_norm='exact', return_scale=True)
                    logA = (X.double() * math.exp(l1.double().item()) + math.log(scale) * torch.eye(n, device=device, dtype=torch.float64)).cpu().numpy()
                    lm = lam.to(device=device, dtype=arith)
                    q1, l1e, _ = run_exact(lm, [c.unsqueeze(0) for c in cl], torch.ones_like(lm))
                    le_eig = max(log_rec_error(q1, l1e, lm, torch.ones_like(lm)).double().item(), floor)
                err = np.linalg.norm(logA - L_ref)
                le_dense = max(2 * math.log(max(err, 1e-300)), floor)
                rows.append(dict(band=band, kappa=(lam_raw[0] / lam_raw[-1]).item(), model=name,
                                 arith='float32' if arith == torch.float32 else 'float64',
                                 dense=-(le_dense - log_e_ser) / LN10, eig=-(le_eig - log_e_ser) / LN10,
                                 rel=err / np.linalg.norm(L_ref), products=products, logm_vs_eig=logm_vs_eig))
        print(band, '%.3g' % rows[-1]['kappa'], ' '.join('%s %s %.2f/%.2f' % (r['model'], r['arith'][-2:], r['dense'], r['eig'])
                                                          for r in rows if r['kappa'] == rows[-1]['kappa']), flush=True)
    names = list(models)
    lines = ['# Step 2 on dense matrices (Oleg\'s inference condition)', '',
             'Tool: `phase1_logm/tools/step2/dense_check.py`; dimension %d, %d spectra per band, random eigenvectors. '
             'Digits over s_1024 of the dense route (apply_quadratic_dense, exact, return_scale; against scipy logm in '
             'float64) / of the eigenvalue route (run_exact on the spectrum), both floored at n delta_f^2. Coefficients '
             'from the network in float32, the arithmetic in float32 or float64.' % (a.n, a.per_band), '']
    for arith in ('float32', 'float64'):
        lines += ['## %s arithmetic' % arith, '', '| band | kappa | ' + ' | '.join('%s dense / eig' % k for k in names) +
                  ' | relative error (range over models) | products |', '|---|---|' + '---|' * (len(names) + 2)]
        kappas = sorted({r['kappa'] for r in rows}, key=lambda x: x)
        for kp in kappas:
            rs = [r for r in rows if r['kappa'] == kp and r['arith'] == arith]
            cells = ['%.2f / %.2f' % (r['dense'], r['eig']) for r in rs]
            rel = [r['rel'] for r in rs]
            lines.append('| %s | %.3g | %s | %.2g to %.2g | %d |' % (rs[0]['band'], kp, ' | '.join(cells), min(rel), max(rel), rs[0]['products']))
        lines.append('')
        d = [r['dense'] - r['eig'] for r in rows if r['arith'] == arith]
        lines.append('Dense minus eigenvalue route, %s: %.3f to %.3f digits.' % (arith, min(d), max(d)))
        lines.append('')
    lv = [r['logm_vs_eig'] for r in rows]
    lines.append('scipy logm against Q diag(log lambda) Q^T: relative error %.1e to %.1e.' % (min(lv), max(lv)))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
