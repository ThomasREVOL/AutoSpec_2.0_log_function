#!/usr/bin/env python
"""Plan B stage 3 (task sessions/tasks/2026-11-17_stage3.md; results phase1_logm/results/step2_plan_b.md, "Stage 3"): the
fixed scales of the correction, coefficients = table(kappa) + s * sigma (.) correction(features), from the per-spectrum
oracle on training spectra.

  - Pool: --n spectra of WK's mix (oracle_interval.shape_pool, seed 41, dimension 1000; half generator, half realistic
    shapes), log10 kappa uniform in the table's range [0.1, 6.2] (numpy seed 41), lambda_max 0.5. Training spectra only.
  - Oracle per spectrum, from the chosen table's coefficients at its kappa (so it stays in the table's family): Adam on
    every spectrum at once (oracle_coeffs.adam, --adam_steps at --adam_lr, each spectrum keeps its best), then L-BFGS
    run separately per spectrum (coeff_table.lbfgs_batched, --lbfgs_iterations), float64, as the built refit.
  - D = oracle - table, (n, T, 13). sigma[t, c] = 1.4826 median_b |D[b, t, c]| (a robust spread about zero: a few
    stray fits do not set it), floored at 1e-8. s = the 99th percentile of |D| / sigma over every spectrum and entry, so
    a correction output of size 1 covers 99% of the needed changes.
  - Also printed: oracle / table per band (float32 recurrence), a check that the fit did move.
Writes phase1_logm/plan_b/stage3_scales.json (sigma, s, the pool and the fit's settings) and the oracle's coefficients
(job_summary/2026-11-16/plan_b/stage3_oracle_pool.pt, for an optional warm start).

    python phase1_logm/tools/step2/stage3_scales.py [--n 384] [--adam_steps 500] [--adam_lr 1e-3] [--lbfgs_iterations 500]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = O.device
BANDS = [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'), (1e5, 1e7, 'above 1e5')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=384)
    ap.add_argument('--adam_steps', type=int, default=500)
    ap.add_argument('--adam_lr', type=float, default=1e-3)
    ap.add_argument('--lbfgs_iterations', type=int, default=500)
    ap.add_argument('--out', default=os.path.join(O.E.ROOT, 'phase1_logm', 'plan_b', 'stage3_scales.json'))
    a = ap.parse_args()
    t0 = time.time()
    pool = I.shape_pool(a.n, 41)
    lk = np.random.default_rng(41).uniform(0.1, 6.2, a.n)
    lam = (torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(pool, lk)]) * 0.5).to(dev)
    kappa = torch.tensor(10 ** lk)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1).cpu()
    C0 = T.Table()(kappa).to(dev)
    with torch.no_grad():
        v0 = O.objective(C0, lam)
    Ca, va = O.adam(C0, lam, a.adam_steps, a.adam_lr)
    C, hist = T.lbfgs_batched(Ca, va, lam, torch.ones(a.n, device=dev, dtype=F64), a.lbfgs_iterations)
    with torch.no_grad():
        e_tab = torch.exp(0.5 * O.objective(C0.to(F32), lam.to(F32)).double().cpu()) / logn
        e_or = torch.exp(0.5 * O.objective(C.to(F32), lam.to(F32)).double().cpu()) / logn
    k = kappa.numpy()
    q = (e_or / e_tab).numpy()
    print('oracle (from the table) / table, float32, median per band: %s' % ', '.join(
        '%s %.2f (%d)' % (b, np.median(q[(k >= lo) & (k < hi)]), ((k >= lo) & (k < hi)).sum()) for lo, hi, b in BANDS))
    D = (C - C0).cpu()
    sigma = (1.4826 * D.abs().median(0).values).clamp_min(1e-8)                   # (T, 13)
    z = (D.abs() / sigma).flatten()
    s = float(torch.quantile(z, 0.99))
    rel = (D.abs() / C0.cpu().abs().clamp_min(1e-12))
    print('D = oracle - table: |D| / |table| median %.1e, 90th %.1e, 99th %.1e | sigma / median |table| per step: %s' % (
        rel.median().item(), torch.quantile(rel.flatten(), 0.9).item(), torch.quantile(rel.flatten(), 0.99).item(),
        ', '.join('%.1e' % (sigma[t] / C0.cpu()[:, t].abs().median(0).values.clamp_min(1e-12)).median().item() for t in range(sigma.shape[0]))))
    print('s = %.3f (99th percentile of |D| / sigma); 90th %.2f, 99.9th %.2f; %.0f s' % (
        s, torch.quantile(z, 0.9).item(), torch.quantile(z, 0.999).item(), time.time() - t0))
    json.dump(dict(sigma=sigma.tolist(), s=s, n=a.n, pool='oracle_interval.shape_pool seed 41, log10 kappa uniform [0.1, 6.2] '
                   '(numpy seed 41), lambda_max 0.5', fit=dict(adam_steps=a.adam_steps, adam_lr=a.adam_lr,
                   lbfgs_iterations=a.lbfgs_iterations, start='chosen table'),
                   oracle_over_table={b: float(np.median(q[(k >= lo) & (k < hi)])) for lo, hi, b in BANDS},
                   spread='1.4826 median |oracle - table| per (step, coefficient)', s_rule='99th percentile of |D| / sigma'),
              open(a.out, 'w'), indent=1)
    torch.save(dict(kappa=kappa, lam=lam.cpu(), table=C0.cpu(), oracle=C.cpu()), os.path.join(T.OUT, 'stage3_oracle_pool.pt'))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
