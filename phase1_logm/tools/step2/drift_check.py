#!/usr/bin/env python
"""Plan B stage 3, the head's check before the mu grid runs (17 November): does the grid (mu_b / 3, mu_b, 3 mu_b, from
rule (b)) reach the mu that would stop a drift of S_table's kind?

S_table moved from its start (the table at 64 knots) by training on WK's mix; it gained on the mix and lost on realistic
test shapes. Here, on training-like spectra only:
  d = mean ||(c_S_table(kappa) - c_start(kappa)) / sigma||^2   (the drift, in the units of stage 3's distance term;
                                                                  sigma from phase1_logm/plan_b/stage3_scales.json)
  g = mean of the step 2 loss of the start minus that of S_table (what the drift bought on the mix, in the loss's units;
      also the mean gain in log e^2 alone)
  mu_stop = g / d: about the distance weight at which S_table's move stops paying.
Also against the chosen table instead of the start (the start differs from it below kappa = 28 and between knots).
Spectra: WK's mix at its training sizes, 256 per size and component (generator: generate_linsolve, torch seed 5151;
realistic shapes kappa-matched: generate_realistic_matched, Generator seed 5252), exact scaling (lambda_max 0.5), float32
recurrence. Both seeds of S_table.

    python phase1_logm/tools/step2/drift_check.py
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
import netarm_eval as NA  # noqa: E402
from build_logm_spread_init import build  # noqa: E402
from model.logm_model import run_exact  # noqa: E402
from model.logm_planb import load_knots  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.realistic_spectra_matched import generate_realistic_matched  # noqa: E402
from utils.logm_loss import LOG_R_MIN, REFERENCE_TERMS, compute_logm_loss, log_rec_error, log_reference_error  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = FE.device
DIMS = [100, 200, 500, 1000, 2000]


def main():
    sig = torch.tensor(json.load(open(os.path.join(NA.E.ROOT, 'phase1_logm', 'plan_b', 'stage3_scales.json')))['sigma'], dtype=F64)
    live = (sig > 1e-7).double()       # one entry is dead (the last step's rho: the oracle never moves it, sigma at the floor)
    knots, rec = load_knots()
    start, _, _ = build(rec['family'], knots=knots)
    models = {'start': NA.E.Called(start.to(device=dev, dtype=F32).eval(), 'interval')}
    for seed in (8000, 8100):
        models['S_table s%d' % seed], _, _ = NA.model_from_log(NA.J('2026-11-17', 's2n_S_table'), 'step2n_S_table_seed_%d' % seed, 'lbfgs')
    tab = T.Table()
    torch.manual_seed(5151)
    rgen = torch.Generator().manual_seed(5252)
    acc = {k: {'dist_start': [], 'dist_table': [], 'loss': [], 'le': []} for k in list(models) + ['table']}
    for dim in DIMS:
        gen = generate_linsolve(num_batches=1, batch_size=256, dim=dim, dtype=F64)[0].double()
        real = generate_realistic_matched(1, 256, dim, rgen, device='cpu', dtype=F64)[0].double()
        for x in (gen, real):
            lam = (x / (2 * x[:, :1])).to(dev)
            mask = torch.ones_like(lam)
            ser = log_reference_error(lam, mask, REFERENCE_TERMS)
            kappa = (lam[:, 0] / lam[:, -1]).cpu()
            C = {'table': tab(kappa)}
            for k, m in models.items():
                C[k] = FE.coeffs((m, F32), lam.to(F32))
            for k, c in C.items():
                with torch.no_grad():
                    l32, m32 = lam.to(F32), mask.to(F32)
                    q1, l1, _ = run_exact(l32, [c[:, t].to(device=dev, dtype=F32) for t in range(c.shape[1])], m32)
                    out = compute_logm_loss(q1, l1, l32, m32, ser, 0.3)
                    le = log_rec_error(q1, l1, l32, m32).double()
                per = out['log_r'].double().clamp_min(LOG_R_MIN)              # the loss per matrix, as compute_logm_loss
                per = per + 0.3 * torch.relu(per) ** 2
                acc[k]['loss'].append(per.cpu())
                acc[k]['le'].append(le.cpu())
                acc[k]['dist_start'].append(((((c - C['start']) / sig) ** 2) * live).sum((1, 2)))
                acc[k]['dist_table'].append(((((c - C['table']) / sig) ** 2) * live).sum((1, 2)))
    cat = {k: {f: torch.cat(v) for f, v in a.items()} for k, a in acc.items()}
    res = {}
    for seed in (8000, 8100):
        k = 'S_table s%d' % seed
        r = {}
        for ref, df in (('start', 'dist_start'), ('table', 'dist_table')):
            d = cat[k][df]
            g = (cat[ref]['loss'] - cat[k]['loss']).mean().item()
            g_le = (cat[ref]['le'] - cat[k]['le']).mean().item()
            r[ref] = dict(d_mean=d.mean().item(), d_median=d.median().item(), d_90=torch.quantile(d, 0.9).item(), g=g, g_log_e2=g_le,
                          mu_stop=g / d.mean().item(), mu_stop_median=g / d.median().item())
            print('%s against its %s: drift |D/sigma|^2 mean %.1f, median %.1f, 90th %.1f | mix-loss gain g %.4f (log e^2 %.4f) | '
                  'mu_stop = g / mean d %.2e (g / median d %.2e)' % (k, ref, d.mean(), d.median(), torch.quantile(d, 0.9), g, g_le,
                                                                     g / d.mean().item(), g / d.median().item()))
        res[k] = r
    print('grid: mu_b / 3 1.92e-4, mu_b 5.75e-4, 3 mu_b 1.73e-3')
    json.dump(res, open(os.path.join(T.OUT, 'stage3_drift_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
