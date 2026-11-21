#!/usr/bin/env python
"""Tuesday deck, item 6 (Shenghao's diagnostic): on spectra of WK's training mix, the step 2 training loss (log r + 0.3
max(0, log r)^2, r against s_1024 floored at float32 precision; float32 recurrence) of WK's coefficients (seeds 8000, 8100),
the interval-only grid fits (job_summary/2026-11-15/oracle/interval_grid.json, the nearest grid point, kappa 1e2 to 1e5
only), the table, and the per-spectrum oracle. Spectra: the 384 of job_summary/2026-11-16/plan_b/stage3_oracle_pool.pt
(oracle_interval.shape_pool: half generator, half realistic shapes; lambda_max 0.5), which carry their oracle.

    python phase1_logm/tools/step2/deck_shenghao.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_eval as FE  # noqa: E402
import coeff_table as T  # noqa: E402
from model.logm_model import run_exact  # noqa: E402
from utils.logm_loss import LOG_R_MIN, REFERENCE_TERMS, compute_logm_loss, log_reference_error  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = FE.device
J = lambda *p: os.path.join(FE.E.ROOT, 'job_summary', *p)  # noqa: E731


def loss(C, lam):
    with torch.no_grad():
        l32, m = lam.to(dev, F32), torch.ones_like(lam, device=dev, dtype=F32)
        q1, l1, _ = run_exact(l32, [C[:, t].to(dev, F32) for t in range(C.shape[1])], m)
        ser = log_reference_error(lam.to(dev), torch.ones_like(lam, device=dev), REFERENCE_TERMS)
        per = compute_logm_loss(q1, l1, l32, m, ser, 0.3)['log_r'].double().clamp_min(LOG_R_MIN)
    return (per + 0.3 * torch.relu(per) ** 2).cpu()


def main():
    p = torch.load(J('2026-11-16', 'plan_b', 'stage3_oracle_pool.pt'))
    lam, kappa = p['lam'].double(), p['kappa'].double()
    g = json.load(open(J('2026-11-15', 'oracle', 'interval_grid.json')))['rows']
    gk = np.log10([r['kappa'] for r in g])
    gC = torch.tensor([r['C'] for r in g], dtype=F64)
    lk = torch.log10(kappa).numpy()
    inside = (lk >= gk[0]) & (lk <= gk[-1])
    # nearest grid point (1/40 decade at most): the grid switches WK seed family at kappa = 112 and 224 (step2_oracle.md,
    # Part 3b), and interpolating across a switch averages two distinct coefficient sets
    grid = gC[np.abs(lk[:, None] - gk[None]).argmin(1)]
    L = {'oracle': loss(p['oracle'].double(), lam), 'table': loss(T.Table()(kappa), lam), 'interval grid': loss(grid, lam)}
    wk = [FE.coeffs((m, dt), lam.to(F32)) for _, (m, dt, _, s) in FE.E.load([J('2026-11-12', 's2k_WK')], seeds=[8000, 8100]).items()]
    for s, C in zip((8000, 8100), wk):
        L['WK s%d' % s] = loss(C, lam)
    bands = [('all', np.ones_like(inside)), ('κ 1e2 to 1e5 (grid range)', inside)] + [
        ('κ %.0e to %.0e' % (10 ** a, 10 ** b), (lk >= a) & (lk < b)) for a, b in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 7))]
    out = {b: {k: float(v[torch.tensor(s)].mean()) for k, v in L.items()} | {'n': int(s.sum())} for b, s in bands}
    out['note'] = 'interval grid defined only in kappa 1e2 to 1e5; compare it within that range'
    json.dump(out, open(J('2026-11-24', 'shenghao.json'), 'w'), indent=1)
    for b, r in out.items():
        print(b, r)


if __name__ == '__main__':
    main()
