#!/usr/bin/env python
"""Plan B, table_reach.py's regressed start (head's hypothesis 2), the representation half (results
phase1_logm/results/step2_plan_b.md): fitted directly to the table's coefficients by least squares, before any end-to-end
optimization, how close does WK's network get to them? It separates "cannot represent" from "cannot reach".

The regression is table_reach.py's, repeated here with the same settings (WK's plateau model for --seed, float64; 2,000 kappa
evenly spaced in log10 kappa from --lk_lo to --lk_hi at lambda_max = 0.5; each (step, coefficient) in units of its
spread over that grid; full-batch L-BFGS, --rounds rounds of --iters iterations). Then, at the report pool's kappa values
(numpy seed 34, as table_reach.py and coeff_table_eval.py) and per band:
  - the relative coefficient error ||C - C_table|| / ||C_table|| (Frobenius over the T x 13 coefficients), median and 90th
    percentile, for WK and for the regressed network, against the same seed's family table;
  - the error of log A on the report pool's spectra (float32 recurrence), regressed / table and WK / table, as
    table_reach.py's "after the regression" line.
For the scale: the oracle check found that 0.1% off in the coefficients costs 2 to 5 times in error.

    python phase1_logm/tools/step2/table_reach_coeffs.py --seed 8100 [--device cpu] [--rounds 20]
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=8100, choices=[8000, 8100])
ap.add_argument('--lk_lo', type=float, default=0.3)
ap.add_argument('--lk_hi', type=float, default=6.0)
ap.add_argument('--rounds', type=int, default=20)
ap.add_argument('--iters', type=int, default=50)
ap.add_argument('--device', default=None, help='cpu to run beside a GPU job')
ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
if a.device == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''              # every module then picks the CPU at import

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
import table_reach as R  # noqa: E402

F64 = torch.float64
BANDS = [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'),
         (1e5, 1e7, '1e5 to 1e6')]


def rel_coeff(net, tab, lam, kappa):
    with torch.no_grad():
        C = R.coeffs(net, lam).to(F64).cpu()
    Ct = tab(kappa.cpu())
    return ((C - Ct).flatten(1).norm(dim=1) / Ct.flatten(1).norm(dim=1)).numpy()


def main():
    if a.device == 'cpu':
        torch.set_num_threads(a.threads)
    device = R.device
    fam = 'WK s%d' % a.seed
    net, wk_frozen = O.load_models()[fam], O.load_models()[fam]
    for p in wk_frozen[0].parameters():
        p.requires_grad_(False)
    tab = T.Table(family=fam)
    _, _, report = T.pools()
    g = np.random.default_rng(34)
    lk_r = g.uniform(0.3, 6.0, report.shape[0])
    lam_r = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk_r)]).to(device) * 0.5
    kappa_r = torch.tensor(10 ** lk_r, device=device)

    m = net[0]
    params = list(m.parameters())
    for p in params:
        p.requires_grad_(True)
    m.double()
    net = (m, F64) + tuple(net[2:])
    rel_wk = rel_coeff(net, tab, lam_r, kappa_r)

    # table_reach.py's regression, unchanged
    lkg = np.linspace(a.lk_lo, a.lk_hi, 2000)
    lam_g = torch.cat([torch.full((len(lkg), 5), 0.5, dtype=F64), torch.tensor(0.5 / 10 ** lkg)[:, None].repeat(1, 5)], 1).to(device)
    target = tab(torch.tensor(10 ** lkg)).to(device)
    sigma = target.std(0) + 1e-3 * target.abs().mean(0) + 1e-12
    ropt = torch.optim.LBFGS(params, lr=1, max_iter=a.iters, history_size=50, line_search_fn='strong_wolfe',
                             tolerance_grad=1e-14, tolerance_change=1e-16)

    def rclosure():
        ropt.zero_grad()
        v = (((R.coeffs(net, lam_g) - target) / sigma) ** 2).mean()
        v.backward()
        return v
    hist = []
    for r in range(a.rounds):
        ropt.step(rclosure)
        with torch.no_grad():
            d = ((R.coeffs(net, lam_g) - target) / sigma) ** 2
        hist.append(d.mean().item())
        print('regression round %d: mean squared coefficient error %.3e (units of the spread), max %.3e' % (
            r, d.mean().item(), d.max().item()), flush=True)
    rel_reg = rel_coeff(net, tab, lam_r, kappa_r)
    err = R.band_table(net, wk_frozen, tab, lam_r, kappa_r)
    kr = kappa_r.cpu().numpy()
    out = {}
    print('%s, report pool (fresh kappa): relative coefficient error against the family table, median (90th percentile); '
          'error of log A / table' % fam)
    print('  %-11s %3s | %-19s | %-19s | %s' % ('band', 'n', 'WK', 'regressed', 'regressed / table, WK / table'))
    for lo, hi, name in BANDS:
        s = (kr >= lo) & (kr < hi)
        out[name] = dict(spectra=int(s.sum()),
                         rel_coeff_WK=[float(np.median(rel_wk[s])), float(np.percentile(rel_wk[s], 90))],
                         rel_coeff_regressed=[float(np.median(rel_reg[s])), float(np.percentile(rel_reg[s], 90))],
                         regressed_over_table=err[name]['optimized_over_table'], WK_over_table=err[name]['WK_over_table'])
        o = out[name]
        print('  %-11s %3d | %.2e (%.2e) | %.2e (%.2e) | %.2f, %.2f' % (
            name, o['spectra'], *o['rel_coeff_WK'], *o['rel_coeff_regressed'], o['regressed_over_table'], o['WK_over_table']))
    json.dump(dict(args=vars(a), regression_history=hist, bands=out),
              open(os.path.join(T.OUT, 'table_reach_coeffs_s%d.json' % a.seed), 'w'), indent=1)


if __name__ == '__main__':
    main()
