#!/usr/bin/env python
"""Plan B, a local check before stage 2 (results phase1_logm/results/step2_plan_b.md): can WK's own network, optimized
deterministically, reach the coefficient table?

For one WK seed (--seed), WK's network (its plateau model, interval input) is optimized with full-batch L-BFGS on a fixed
pool of training spectra at lambda_max = 0.5 (the exact scaling, as the table and stage 2's FTX arm): --n_kappa values of
kappa log-uniform in [10^--lk_lo, 10^--lk_hi] (numpy seed 35), --per_kappa spectra each, from the fit pool's shapes
(coeff_table.pools, seed 31). Objective: the table's, the mean over the spectra of the log squared relative error
(float64). Nothing here sees a test matrix.

Then on the report pool (seed 33, at kappa log-uniform in [10^0.3, 10^6], numpy seed 34, as coeff_table_eval's "in
distribution"), per band: the optimized network / the table with that seed's family throughout, and WK / that table.
  - optimized / table near 1: the network can carry the table's precision, and stage 2's optimizer is the lever;
  - well above 1 while the training objective has flattened: the network itself (one hidden layer of 64 per step) is the
    limit, and stage 2 needs a wider network or the table itself.

    python phase1_logm/tools/step2/table_reach.py --seed 8100 [--n_kappa 64 --per_kappa 32] [--rounds 10 --iters 50]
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
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402

device, F64, F32 = O.device, torch.float64, torch.float32


def coeffs(model, lam):
    """(B, T, 13) from the Called wrapper (interval input), in the model's dtype."""
    m, dt = model[0], model[1]
    return torch.stack(m(lam.to(device=device, dtype=dt), coeff_only=True)[1], dim=1)


def mean_obj(C, lam):
    logn = torch.log(lam / lam[:, :1]).norm(dim=1)
    return (O.objective(C, lam) - 2 * torch.log(logn)).mean()


def band_table(net, wk_frozen, tab, lam, kappa):
    with torch.no_grad():
        e = {}
        logn = torch.log(lam / lam[:, :1]).norm(dim=1)
        for name, C in (('optimized', coeffs(net, lam).to(F32)), ('WK', coeffs(wk_frozen, lam).to(F32)),
                        ('table', tab(kappa.cpu()).to(device=device, dtype=F32))):
            e[name] = torch.exp(0.5 * O.objective(C, lam.to(F32)).double()) / logn
    out = {}
    for lo, hi, name in [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'),
                         (1e5, 1e7, '1e5 to 1e6')]:
        s = (kappa >= lo) & (kappa < hi)
        out[name] = dict(spectra=int(s.sum()), optimized_over_table=(e['optimized'][s] / e['table'][s]).median().item(),
                         WK_over_table=(e['WK'][s] / e['table'][s]).median().item(),
                         optimized_over_WK=(e['optimized'][s] / e['WK'][s]).median().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=8100, choices=[8000, 8100])
    ap.add_argument('--n_kappa', type=int, default=64)
    ap.add_argument('--per_kappa', type=int, default=32)
    ap.add_argument('--lk_lo', type=float, default=0.3)
    ap.add_argument('--lk_hi', type=float, default=6.0)
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--start', default='wk', choices=['wk', 'regress'],
                    help="WK's weights, or WK's weights first regressed onto the table's coefficients (head's hypothesis 2)")
    ap.add_argument('--table', default=os.path.join(T.OUT, 'table.json'))
    ap.add_argument('--out', default=T.OUT)
    a = ap.parse_args()
    fam = 'WK s%d' % a.seed
    models = O.load_models()
    net, wk_frozen = models[fam], O.load_models()[fam]
    for p in wk_frozen[0].parameters():
        p.requires_grad_(False)
    tab = T.Table(a.table, family=fam)
    fit_pool, _, report = T.pools()
    g = np.random.default_rng(35)
    lk = g.uniform(a.lk_lo, a.lk_hi, a.n_kappa)
    idx = g.choice(fit_pool.shape[0], (a.n_kappa, a.per_kappa))
    lam = torch.cat([I.at_interval(fit_pool[idx[i]], 10 ** lk[i], 0.5) for i in range(a.n_kappa)]).to(device)
    g = np.random.default_rng(34)
    lk_r = g.uniform(0.3, 6.0, report.shape[0])
    lam_r = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk_r)]).to(device) * 0.5
    kappa_r = torch.tensor(10 ** lk_r, device=device)

    m = net[0]
    params = [p for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    m.double()                                            # optimized in float64; scored in float32 below
    net = (m, F64) + tuple(net[2:])
    regressed = None
    if a.start == 'regress':
        # distillation start (head's hypothesis 2): least squares onto the table's coefficients on a dense kappa grid,
        # each (step, coefficient) in units of its spread over the grid; the network reads only the interval
        lkg = np.linspace(a.lk_lo, a.lk_hi, 2000)
        lam_g = torch.cat([torch.full((len(lkg), 5), 0.5, dtype=F64), torch.tensor(0.5 / 10 ** lkg)[:, None].repeat(1, 5)], 1).to(device)
        target = tab(torch.tensor(10 ** lkg)).to(device)
        sigma = target.std(0) + 1e-3 * target.abs().mean(0) + 1e-12
        ropt = torch.optim.LBFGS(params, lr=1, max_iter=a.iters, history_size=50, line_search_fn='strong_wolfe',
                                 tolerance_grad=1e-14, tolerance_change=1e-16)

        def rclosure():
            ropt.zero_grad()
            v = (((coeffs(net, lam_g) - target) / sigma) ** 2).mean()
            v.backward()
            return v
        for r in range(a.rounds):
            ropt.step(rclosure)
            with torch.no_grad():
                d = ((coeffs(net, lam_g) - target) / sigma) ** 2
            print('regression round %d: mean squared coefficient error %.3e (units of the spread), max %.3e' % (
                r, d.mean().item(), d.max().item()), flush=True)
        regressed = band_table(net, wk_frozen, tab, lam_r, kappa_r)
        print('after the regression, per band: optimized / table: ' + ', '.join(
            '%s %.2f' % (b, v['optimized_over_table']) for b, v in regressed.items()), flush=True)
    before = band_table(net, wk_frozen, tab, lam_r, kappa_r)
    opt = torch.optim.LBFGS(params, lr=1, max_iter=a.iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = mean_obj(coeffs(net, lam), lam)
        if torch.isfinite(v):
            v.backward()
        return v

    with torch.no_grad():
        hist = [mean_obj(coeffs(net, lam), lam).item()]
        tab_obj = mean_obj(tab(torch.tensor(10 ** lk).repeat_interleave(a.per_kappa)).to(device), lam).item()
    print('%s: training objective (mean log squared relative error): WK %.4f, table (same family) %.4f' % (fam, hist[0], tab_obj), flush=True)
    t0 = time.time()
    for r in range(a.rounds):
        try:
            opt.step(closure)
        except RuntimeError as e:
            print('round %d stopped: %s' % (r, e))
            break
        with torch.no_grad():
            hist.append(mean_obj(coeffs(net, lam), lam).item())
        print('round %d: objective %.4f (table %.4f) | %.0f s' % (r, hist[-1], tab_obj, time.time() - t0), flush=True)
        if not math.isfinite(hist[-1]):
            break
    after = band_table(net, wk_frozen, tab, lam_r, kappa_r)
    print('report pool, per band: optimized / table, WK / table, optimized / WK')
    for b in after:
        print('  %-11s %3d | %.2f, %.2f, %.2f' % (b, after[b]['spectra'], after[b]['optimized_over_table'],
                                                  after[b]['WK_over_table'], after[b]['optimized_over_WK']))
    json.dump(dict(args=vars(a), history=hist, table_objective=tab_obj, regressed=regressed, before=before, after=after),
              open(os.path.join(a.out, 'table_reach_s%d_%s.json' % (a.seed, a.start)), 'w'), indent=1)


if __name__ == '__main__':
    main()
