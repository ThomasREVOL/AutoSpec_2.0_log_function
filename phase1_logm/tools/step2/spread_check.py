#!/usr/bin/env python
"""Arm S-table's start, checked before any run (results phase1_logm/results/step2_plan_b.md, "Network arms"):
  1. The family. The chosen table switches family at kappa = 28 and a network is continuous, so arm S-table uses one
     family throughout. Chosen here on the choice pool (coeff_table.pools seed 32, 128 spectra of WK's mix, each at 8
     kappa from numpy seed 35, log10 kappa uniform in [0.3, 6]): the error of each family's table (full and at 64 knots)
     over the chosen table's, median per band, and below kappa = 28. Training spectra only.
  2. The reproduction. src/build_logm_spread_init.py's network, run in float32 as the trainer runs it (interval input,
     lambda_max 0.5), against the same family's table at 64 knots (float64 coefficients, the float32 recurrence), on the
     report pool (seed 33, kappa from numpy seed 34, as table_knots.py): the median and the extremes of the ratio, and the
     largest relative coefficient difference. Also model/logm_planb.CoeffTable against coeff_table.Table.

    python phase1_logm/tools/step2/spread_check.py [--family "WK s8100"]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
sys.path.insert(0, os.path.join(O.E.ROOT, 'src'))
from build_logm_spread_init import build  # noqa: E402
from model.logm_planb import CoeffTable, interval_input, spread_knots  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = O.device
BANDS = [(0, 28, 'below 28'), (0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'),
         (1e4, 1e5, '1e4 to 1e5'), (1e5, 1e7, '1e5 to 1e6')]


def errs(C, lam, logn):
    with torch.no_grad():
        return (torch.exp(0.5 * O.objective(C.to(device=dev, dtype=F32), lam.to(F32)).double()).cpu() / logn).numpy()


def greedy_knots(tab, lam, kappa, K=64):
    """Backward elimination over the table's rows (one family throughout): start from every row (the full table) and
    remove, one at a time, the interior row whose removal raises the summed log squared error of the spectra least
    (only the spectra between the row's two kept neighbours change); keep the two end rows. Returns the K kept
    rows' indices. lam (M, n) on the device at lambda_max 0.5, kappa (M,)."""
    lk, C = tab.lk, tab.C[tab.fam[0]]                                   # (N,), (N, T, 13)
    N = len(lk)
    x = torch.log10(torch.as_tensor(kappa, dtype=F64))
    lam32 = lam.to(F32)

    def obj(idx, a, b):                       # spectra idx interpolated between rows a and b (tensors of the same length)
        w = ((x[idx] - lk[a]) / (lk[b] - lk[a])).clamp(0, 1)[:, None, None]
        Cc = (1 - w) * C[a] + w * C[b]
        with torch.no_grad():
            return O.objective(Cc.to(device=dev, dtype=F32), lam32[idx.to(dev)]).double().cpu()

    i = (torch.searchsorted(lk, x) - 1).clamp(0, N - 2)
    cur = obj(torch.arange(len(x)), i, i + 1)
    kept = list(range(N))
    while len(kept) > K:
        idx, a, b, cand = [], [], [], []
        for p in range(1, len(kept) - 1):
            lo, hi = kept[p - 1], kept[p + 1]
            s = torch.nonzero((x > lk[lo]) & (x < lk[hi])).flatten()
            idx.append(s)
            a.append(torch.full_like(s, lo))
            b.append(torch.full_like(s, hi))
            cand.append(torch.full_like(s, p))
        idx, a, b, cand = torch.cat(idx), torch.cat(a), torch.cat(b), torch.cat(cand)
        new = obj(idx, a, b)
        delta = torch.zeros(len(kept), dtype=F64).index_add_(0, cand, new - cur[idx])
        delta[0] = delta[-1] = float('inf')
        p = int(torch.argmin(delta[:len(kept)]))
        s = idx[cand == p]
        cur[s] = new[cand == p]
        del kept[p]
    return kept


def knot_table(tab, kappa, K=64, knots=None):
    lk_k = spread_knots(K) if knots is None else knots
    K = len(lk_k)
    Ck = tab(10 ** lk_k)
    x = torch.log10(torch.as_tensor(kappa, dtype=F64))
    i = (torch.searchsorted(lk_k, x) - 1).clamp(0, K - 2)
    w = ((x - lk_k[i]) / (lk_k[i + 1] - lk_k[i])).clamp(0, 1)[:, None, None]
    return (1 - w) * Ck[i] + w * Ck[i + 1]


def by_band(e, ref, k):
    return {b: float(np.median(e[(k >= lo) & (k < hi)] / ref[(k >= lo) & (k < hi)])) for lo, hi, b in BANDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', default='WK s8100')
    ap.add_argument('--K', type=int, default=64)
    a = ap.parse_args()
    _, choice, report = T.pools()                       # first draws of the process (the pools depend on the order)
    out = {}

    # 1. the family, on the choice pool
    g = np.random.default_rng(35)
    lk = g.uniform(0.3, 6.0, (choice.shape[0], 8)).ravel()
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(choice.repeat_interleave(8, 0), lk)]) * 0.5
    kappa = torch.tensor(10 ** lk)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1)
    lam = lam.to(dev)
    e = {'chosen': errs(T.Table()(kappa), lam, logn)}
    for f in T.FAMILIES:
        e[f] = errs(T.Table(family=f)(kappa), lam, logn)
        e[f + ' at 64 even knots'] = errs(knot_table(T.Table(family=f), kappa), lam, logn)
    k = kappa.numpy()

    # 0. the knots: greedy over the family's rows, on the choice pool's shapes at 16 kappa each, log10 kappa uniform in
    # the table's range [0.1, 6.2] (numpy seed 36)
    g = np.random.default_rng(36)
    lk0 = g.uniform(0.1, 6.2, (choice.shape[0], 16)).ravel()
    lam0 = (torch.stack([I.set_kappa(p, 10 ** v) for p, v in zip(choice.repeat_interleave(16, 0), lk0)]) * 0.5).to(dev)
    tab = T.Table(family=a.family)
    kept = greedy_knots(tab, lam0, torch.tensor(10 ** lk0), a.K)
    knots = tab.lk[kept]
    spacing = np.diff(knots.numpy())
    print('0. Knots (%s, greedy on the choice pool, %d spectra): %d rows kept of %d; spacing %.2f to %.2f decades; per decade '
          'from log10 kappa 0.1: %s' % (a.family, len(lk0), len(kept), len(tab.lk), spacing.min(), spacing.max(), ', '.join(
              '%d' % ((knots >= d + 0.1 - 1e-9) & (knots < d + 1.1 - 1e-9)).sum().item() for d in range(7))))
    json.dump(dict(family=a.family, rows=kept, knots=knots.tolist(), rule='greedy backward elimination over the table rows, '
                   'summed log squared error on the choice pool (coeff_table.pools seed 32) at 16 kappa per shape, '
                   'log10 kappa uniform in [0.1, 6.2] (numpy seed 36); end rows kept'),
              open(os.path.join(O.E.ROOT, 'phase1_logm', 'plan_b', 'spread_knots.json'), 'w'), indent=1)
    e[a.family + ' at %d greedy knots' % a.K] = errs(knot_table(tab, kappa, knots=knots), lam, logn)

    print('1. Family, choice pool (%d spectra): median ratio to the chosen table per band (%s)' % (len(k), ', '.join(b[2] for b in BANDS)))
    out['family'] = {}
    for name, v in e.items():
        out['family'][name] = by_band(v, e['chosen'], k)
        print('  %-30s %s' % (name, ', '.join('%.2f' % x for x in out['family'][name].values())))
    print('  spectra per band: %s' % ', '.join('%d' % ((k >= lo) & (k < hi)).sum() for lo, hi, _ in BANDS))

    # 2. the reproduction, on the report pool
    g = np.random.default_rng(34)
    lk_r = g.uniform(0.3, 6.0, report.shape[0])
    lam_r = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk_r)]) * 0.5
    kap_r = torch.tensor(10 ** lk_r)
    logn_r = torch.log(lam_r / lam_r[:, :1]).norm(dim=1)
    e_ch = errs(T.Table()(kap_r), lam_r.to(dev), logn_r)
    print('   report pool (fresh, %d spectra), / chosen table: even knots %s; greedy knots %s' % (len(lk_r), ', '.join(
        '%.2f' % v for v in by_band(errs(knot_table(tab, kap_r), lam_r.to(dev), logn_r), e_ch, kap_r.numpy()).values()), ', '.join(
        '%.2f' % v for v in by_band(errs(knot_table(tab, kap_r, knots=knots), lam_r.to(dev), logn_r), e_ch, kap_r.numpy()).values())))
    model, knots, values = build(a.family, knots=knots)
    model = model.to(device=dev, dtype=F32)
    lam32 = lam_r.to(device=dev, dtype=F32)
    with torch.no_grad():
        Cn = torch.stack(model(lam32, model_input=interval_input(lam32), coeff_only=True)[1], 1).double().cpu()
    Ck = knot_table(T.Table(family=a.family), kap_r, knots=knots)
    rel = ((Cn - Ck).abs() / Ck.abs().clamp_min(1e-12)).max().item()
    rf = (Cn - Ck).flatten(1).norm(dim=1) / Ck.flatten(1).norm(dim=1)
    q = errs(Cn, lam_r.to(dev), logn_r) / errs(Ck, lam_r.to(dev), logn_r)
    mine = CoeffTable(family=None)(kap_r)
    print('2. Reproduction, report pool (%d spectra): float32 network / %s table at the greedy knots: median %.4f, range %.4f to %.4f; '
          'coefficients: relative (Frobenius) difference median %.1e, max %.1e; largest entrywise relative %.1e' % (
              len(q), a.family, np.median(q), q.min(), q.max(), rf.median().item(), rf.max().item(), rel))
    print('   CoeffTable (model/logm_planb.py) against coeff_table.Table, chosen assignment: max |difference| %.1e' % (
        (mine - T.Table()(kap_r)).abs().max().item()))
    out['reproduction'] = dict(median=float(np.median(q)), lo=float(q.min()), hi=float(q.max()),
                               rel_frobenius_max=rf.max().item(), table_code_diff=(mine - T.Table()(kap_r)).abs().max().item())
    json.dump(out, open(os.path.join(T.OUT, 'spread_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
