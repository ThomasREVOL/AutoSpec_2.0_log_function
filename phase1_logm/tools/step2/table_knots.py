#!/usr/bin/env python
"""Plan B, capacity of WK's coefficient network (results phase1_logm/results/step2_plan_b.md, "table_reach"): what can a
one-hidden-layer ReLU network of a given width represent along kappa, and how many of its pieces does WK use?

At lambda_max = 0.5 the interval input is a function of log10 kappa alone, so each step's network (Linear, ReLU, Linear) is
a continuous piecewise-linear function of log10 kappa with at most one kink per hidden unit. Any such function with K
kinks is exactly a network with K units. So:
  1. WK's pieces: per step, the hidden units whose pre-activation changes sign inside log10 kappa in [0.3, 6] (kinks in
     range), and those active anywhere in the range, from WK's plateau models (seeds 8000 and 8100).
  2. What K kinks can carry: the same seed's family table resampled at K evenly spaced knots in log10 kappa (the table's
     range, 0.1 to 6.2), linear in between (a K-unit network exists that computes it exactly). Scored on the report pool
     (coeff_table.pools seed 33, kappa from numpy seed 34, lambda_max 0.5, float32 recurrence) against the full table,
     per band. The knot values are the table's, not refitted, so the ratio is an upper bound on what K units lose.

    python phase1_logm/tools/step2/table_knots.py [--knots 8 16 32 64 123] [--device cpu]
    python phase1_logm/tools/step2/table_knots.py --pieces_of job_summary/2026-11-17/s2k_W256 --device cpu [--seeds 8000 8100]
        (only part 1, for the plateau models in that copy folder, e.g. W256)
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--knots', type=int, nargs='+', default=[8, 16, 32, 64, 123])
ap.add_argument('--device', default=None)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--pieces_of', default=None, help='a copy folder (index.txt): count the pieces of its models only')
ap.add_argument('--seeds', type=int, nargs='+', default=[8000, 8100], help='with --pieces_of: the seeds to load')
a = ap.parse_args()
if a.device == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
import table_reach as R  # noqa: E402

F64, F32 = torch.float64, torch.float32
BANDS = [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'),
         (1e5, 1e7, '1e5 to 1e6')]


def pieces(net):
    m = net[0]
    m.double()
    inner = [mod for mod in m.modules() if hasattr(mod, 'iterative_mlps')][0]
    lk = np.linspace(0.0, 6.5, 20001)
    lam = torch.cat([torch.full((len(lk), 5), 0.5, dtype=F64), torch.tensor(0.5 / 10 ** lk)[:, None].repeat(1, 5)], 1)
    pre = {}
    hooks = [mlp.mlp[0].register_forward_hook(lambda mod, i, o, t=t: pre.__setitem__(t, o.detach().cpu()))
             for t, mlp in enumerate(inner.iterative_mlps)]
    with torch.no_grad():
        R.coeffs((m, F64) + tuple(net[2:]), lam)
    for h in hooks:
        h.remove()
    inr = (lk >= 0.3) & (lk <= 6.0)
    kinks, active, width = [], [], None
    for t in sorted(pre):
        s = (pre[t] > 0).numpy()
        width = s.shape[1]
        kinks.append(int(((s[1:] != s[:-1]) & inr[1:, None]).any(0).sum()))
        active.append(int(s[inr].any(0).sum()))
    return dict(width=width, kinks_in_range=kinks, active_in_range=active)


def main():
    if a.device == 'cpu':
        torch.set_num_threads(a.threads)
    if a.pieces_of:
        out = {}
        for tag, v in sorted(O.E.load([a.pieces_of], seeds=a.seeds).items()):
            p = pieces(v)
            out['%s seed %d' % (os.path.basename(a.pieces_of), v[3])] = p
            print('%s seed %d (width %d): kinks inside log10 kappa 0.3 to 6 per step %s; units active in that range %s' % (
                os.path.basename(a.pieces_of), v[3], p['width'], p['kinks_in_range'], p['active_in_range']))
        json.dump(out, open(os.path.join(T.OUT, 'table_knots_%s.json' % os.path.basename(a.pieces_of)), 'w'), indent=1)
        return
    dev = R.device
    _, _, report = T.pools()
    g = np.random.default_rng(34)
    lk_r = g.uniform(0.3, 6.0, report.shape[0])
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk_r)]).to(dev) * 0.5
    kappa = torch.tensor(10 ** lk_r)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1).cpu()
    out = {}
    for fam in T.FAMILIES:
        tab = T.Table(family=fam)
        lo, hi = tab.lk[0].item(), tab.lk[-1].item()

        def err(C):
            with torch.no_grad():
                return (torch.exp(0.5 * O.objective(C.to(device=dev, dtype=F32), lam.to(F32)).double()).cpu() / logn).numpy()
        e_tab = err(tab(kappa))
        res = dict(pieces=pieces(O.load_models()[fam]), knots={})
        for K in a.knots:
            lk_k = torch.linspace(lo, hi, K, dtype=F64)
            Ck = tab(10 ** lk_k)                                         # (K, T, 13), the table's values at the knots
            x = torch.log10(kappa)
            i = (torch.searchsorted(lk_k, x) - 1).clamp(0, K - 2)
            w = ((x - lk_k[i]) / (lk_k[i + 1] - lk_k[i])).clamp(0, 1)[:, None, None]
            q = err((1 - w) * Ck[i] + w * Ck[i + 1]) / e_tab
            res['knots'][K] = {name: float(np.median(q[(kappa.numpy() >= b0) & (kappa.numpy() < b1)])) for b0, b1, name in BANDS}
        out[fam] = res
        p = res['pieces']
        print('%s (width %d): kinks inside log10 kappa 0.3 to 6 per step %s; units active in that range %s' % (
            fam, p['width'], p['kinks_in_range'], p['active_in_range']))
        print('  table resampled at K knots / full table, median per band (%s):' % ', '.join(b[2] for b in BANDS))
        for K, r in res['knots'].items():
            print('  K = %3d (%.1f per decade): %s' % (K, (K - 1) / (hi - lo), ', '.join('%.2f' % v for v in r.values())))
    json.dump(out, open(os.path.join(T.OUT, 'table_knots.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
