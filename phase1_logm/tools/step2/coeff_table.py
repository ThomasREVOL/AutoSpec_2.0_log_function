#!/usr/bin/env python
"""Plan B, stage 1 (task sessions/tasks/2026-11-16_plan_b.md; results phase1_logm/results/step2_plan_b.md): a table of
step 2 coefficient sets indexed by log kappa, which uses only lambda_min and lambda_max (the interval WK reads).

Stage fit: one row per kappa, --per_decade rows per decade from 10^lk_min to 10^lk_max, at lambda_max = 0.5.
  - Every row is fitted twice, once per WK seed family: from WK seed 8000's coefficients for that interval, and from
    seed 8100's. Coefficients interpolated across families diverge (step2_oracle.md, Part 3b), so the families are kept
    apart.
  - Budget as Part 3 (oracle_interval.fit): --n_fit spectra of WK's mix (oracle_interval.shape_pool, seed 31) set to
    that interval; Adam --adam_steps from the start, then L-BFGS --lbfgs_rounds x --lbfgs_iters.
  - Each family's row is also scored on --n_choice fresh spectra of the mix (seed 32), the choice pool.
  - Resumable: rows already in the output file are kept.
Stage choose: the family of each interval between neighbouring rows, with at most two switches (so at most one island),
  chosen to minimise the summed mean log squared error on the choice pool at the rows. Training spectra only; nothing
  here sees a test matrix.

The table is used by coeff_table_eval.py: A is rescaled to lambda_max = 0.5 with its true lambda_max (log(cA) = log A +
(log c) I), and the coefficients are interpolated linearly in log kappa between the two rows of kappa's interval, both
from that interval's family; clamped to the end rows outside the table.

    python phase1_logm/tools/step2/coeff_table.py --stage fit [--lk_min 0.1] [--lk_max 6.2] [--per_decade 20]
    python phase1_logm/tools/step2/coeff_table.py --stage choose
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
F64 = torch.float64
LAM_MAX = 0.5
FAMILIES = ['WK s8000', 'WK s8100']
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-16', 'plan_b')


def pools(n_fit=128, n_choice=128, n_report=256):
    """The three spectrum pools, always drawn in this order (the generator half uses a module-level generator, so the
    order fixes the draws): fit (seed 31), choice (seed 32), report (seed 33). lambda_max 1, unset kappa."""
    return I.shape_pool(n_fit, 31), I.shape_pool(n_choice, 32), I.shape_pool(n_report, 33)


def rel_errors(C, lam):
    """Relative errors of log A per spectrum for one set C (1, T, 13) or one per row (B, T, 13); lam (B, n) float64."""
    with torch.no_grad():
        CC = C.to(device=device, dtype=lam.dtype)
        CC = CC.expand(lam.shape[0], -1, -1) if CC.shape[0] == 1 else CC
        logn = torch.log(lam / lam[:, :1]).norm(dim=1)
        return torch.exp(0.5 * O.objective(CC, lam)) / logn


def adam_groups(C0, lam, logn, steps, lr):
    """oracle_interval.fit's Adam phase for G independent problems at once: C0 (G, T, 13); lam (G m, n), group g's m
    spectra in rows g m to (g + 1) m; each group's objective is oracle_interval.mean_obj on its spectra. Adam is
    elementwise and the groups' losses are independent, so this is G separate Adam runs (a group whose value is not
    finite is put back to its best, as there). Returns each group's best (G, T, 13) and value (G,)."""
    G = C0.shape[0]
    m = lam.shape[0] // G
    vals = lambda C: (O.objective(C.repeat_interleave(m, 0), lam) - 2 * torch.log(logn)).view(G, m).mean(1)  # noqa: E731
    c = C0.clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    with torch.no_grad():
        bv = vals(C0)
    bv = torch.where(torch.isfinite(bv), bv, torch.full_like(bv, float('inf')))
    bc = C0.clone()
    for _ in range(steps):
        opt.zero_grad()
        v = vals(c)
        ok = torch.isfinite(v)
        if ok.any():
            v[ok].sum().backward()
        with torch.no_grad():
            if c.grad is not None:
                c.grad[~ok] = 0
            better = ok & (v < bv)
            bv = torch.where(better, v.detach(), bv)
            bc[better] = c.detach()[better]
        opt.step()
        sched.step()
        with torch.no_grad():
            if (~ok).any():
                c[~ok] = bc[~ok]
    return bc, bv


def lbfgs_one(c0, v0, lam, logn, rounds, iters):
    """oracle_interval.fit's L-BFGS phase, on one problem from c0 (1, T, 13) with value v0. Returns (best c, history)."""
    c = c0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = I.mean_obj(c, lam, logn)
        if torch.isfinite(v):
            v.backward()
        return v

    bv, bc, hist = v0, c0, [v0]
    for _ in range(rounds):
        try:
            opt.step(closure)
        except RuntimeError:
            break
        with torch.no_grad():
            v = I.mean_obj(c, lam, logn).item()
        if not math.isfinite(v):
            break
        hist.append(v)
        if v < bv:
            bv, bc = v, c.detach().clone()
    return bc, hist


def lbfgs_groups(C0, v0, lam, logn, rounds, iters):
    """L-BFGS on the summed objective of G independent problems at once (separable, so a valid descent on each; as
    oracle_coeffs.lbfgs_joint for Part 1's built sample). Each problem keeps its own best. C0 (G, T, 13), v0 (G,).
    Returns (best C, per-problem history)."""
    G = C0.shape[0]
    m = lam.shape[0] // G
    vals = lambda C: (O.objective(C.repeat_interleave(m, 0), lam) - 2 * torch.log(logn)).view(G, m).mean(1)  # noqa: E731
    c = C0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = vals(c).sum()
        if torch.isfinite(v):
            v.backward()
        return v

    bv, bc, hist = v0.clone(), C0.clone(), [[x] for x in v0.tolist()]
    for _ in range(rounds):
        try:
            opt.step(closure)
        except RuntimeError:
            break
        with torch.no_grad():
            v = vals(c)
        if not torch.isfinite(v).all():
            break
        better = v < bv
        bv = torch.where(better, v, bv)
        bc[better] = c.detach()[better]
        for g in range(G):
            hist[g].append(bv[g].item())
    return bc, hist


def lbfgs_batched(C0, v0, lam, logn, iterations, history=50, c1=1e-4, max_trials=25):
    """L-BFGS run separately on G independent problems, evaluated together (one batched objective per trial) so that the
    GPU's fixed cost per evaluation is shared. Unlike lbfgs_groups, each problem has its own history (two-loop recursion
    per problem, vectorised) and its own step: backtracking from 1 (first iteration: min(1, 1 / |g|_1), as torch's
    L-BFGS) until the Armijo condition holds, halving per trial; a problem with no acceptable step keeps its point and
    drops its history. The curvature pair is kept only when s.y > 0. Returns (best C (G, T, 13), per-problem history of
    the value every 50 iterations)."""
    G, shape = C0.shape[0], C0.shape[1:]
    m = lam.shape[0] // G
    D = C0[0].numel()

    def fg(X):
        X = X.detach().requires_grad_(True)
        v = (O.objective(X.view(G, *shape).repeat_interleave(m, 0), lam) - 2 * torch.log(logn)).view(G, m).mean(1)
        ok = torch.isfinite(v)
        g, = torch.autograd.grad(torch.where(ok, v, torch.zeros_like(v)).sum(), X)
        return v.detach(), g.detach(), ok

    x = C0.reshape(G, D).clone()
    f, g, ok = fg(x)
    f = torch.where(ok, f, torch.full_like(f, float('inf')))
    S, Y = torch.zeros(history, G, D, dtype=x.dtype, device=x.device), torch.zeros(history, G, D, dtype=x.dtype, device=x.device)
    rho, valid = torch.zeros(history, G, dtype=x.dtype, device=x.device), torch.zeros(history, G, dtype=torch.bool, device=x.device)
    head = 0                                   # next slot (circular)
    first = torch.ones(G, dtype=torch.bool, device=x.device)
    bx, bf = x.clone(), f.clone()
    hist = [[v] for v in v0.tolist()]
    for it in range(iterations):
        # two-loop recursion, per problem (masked by each problem's valid pairs)
        q = g.clone()
        alpha = torch.zeros(history, G, dtype=x.dtype, device=x.device)
        order = [(head - 1 - i) % history for i in range(history)]          # newest first
        for k in order:
            a_k = torch.where(valid[k], rho[k] * (S[k] * q).sum(1), torch.zeros_like(rho[k]))
            alpha[k] = a_k
            q = q - a_k[:, None] * Y[k]
        newest = order[0]
        yy = (Y[newest] * Y[newest]).sum(1)
        gamma = torch.where(valid[newest] & (yy > 0), (S[newest] * Y[newest]).sum(1) / yy.clamp_min(1e-300), torch.ones_like(yy))
        r = gamma[:, None] * q
        for k in reversed(order):
            b_k = torch.where(valid[k], rho[k] * (Y[k] * r).sum(1), torch.zeros_like(rho[k]))
            r = r + S[k] * (alpha[k] - b_k)[:, None]
        d = -r
        gd = (g * d).sum(1)
        bad = ~(gd < 0)                         # not a descent direction: steepest descent, history dropped
        d = torch.where(bad[:, None], -g, d)
        gd = torch.where(bad, -(g * g).sum(1), gd)
        valid[:, bad] = False
        t = torch.where(first, torch.clamp(1.0 / g.abs().sum(1).clamp_min(1e-300), max=1.0), torch.ones_like(f))
        done = ~torch.isfinite(f)               # problems without a finite value do not move
        xn, fn, gn = x.clone(), f.clone(), g.clone()
        for _ in range(max_trials):
            if done.all():
                break
            xt = x + t[:, None] * d
            ft, gt, okt = fg(xt)
            acc = ~done & okt & (ft <= f + c1 * t * gd)
            xn[acc], fn[acc], gn[acc] = xt[acc], ft[acc], gt[acc]
            done = done | acc
            t = torch.where(done, t, t * 0.5)
        moved = (fn < f)
        s, y = xn - x, gn - g
        sy = (s * y).sum(1)
        keep = moved & (sy > 1e-300)
        S[head][keep], Y[head][keep] = s[keep], y[keep]
        rho[head][keep] = 1.0 / sy[keep]
        valid[head] = keep
        valid[:, ~moved] = False                # no acceptable step: start the history again
        head = (head + 1) % history
        first = first & ~moved
        x, f, g = xn, fn, gn
        better = f < bf
        bx[better], bf[better] = x[better], f[better]
        if (it + 1) % 50 == 0:
            for i in range(G):
                hist[i].append(bf[i].item())
    return bx.view(G, *shape), hist


def fit(a):
    """Rows in chunks of --rows_at_once: Adam on every (row, family) of the chunk at once (adam_groups), then L-BFGS per
    (row, family) as oracle_interval.fit; the same procedure as running oracle_interval.fit once per family and row."""
    os.makedirs(a.out, exist_ok=True)
    ROWS = os.path.join(a.out, 'table_rows.json')
    models = O.load_models()
    fit_pool, choice_pool, _ = pools(a.n_fit, a.n_choice)
    lks = [round(x, 6) for x in np.arange(a.lk_min, a.lk_max + 1e-9, 1.0 / a.per_decade)]
    rows = json.load(open(ROWS))['rows'] if os.path.exists(ROWS) else []
    done = {r['lk'] for r in rows}
    todo = sorted([lk for lk in lks if lk not in done], key=lambda x: (x < a.first_from, x))   # from --first_from up, then below
    print('%d rows from kappa %.3g to %.3g; %d already fitted' % (len(lks), 10 ** lks[0], 10 ** lks[-1], len(done)), flush=True)
    for i0 in range(0, len(todo), a.rows_at_once):
        t0, chunk = time.time(), todo[i0:i0 + a.rows_at_once]
        lam_fit = [I.at_interval(fit_pool, 10 ** lk, LAM_MAX).to(device) for lk in chunk]
        logn_fit = [torch.log(l / l[:, :1]).norm(dim=1) for l in lam_fit]
        st = [O.starts({f: models[f] for f in FAMILIES}, l[:1].cpu()) for l in lam_fit]   # WK's coefficients
        C0 = torch.cat([st[j][f].to(device) for j in range(len(chunk)) for f in FAMILIES])   # (2 K, T, 13), row-major
        lam_all = torch.cat([lam_fit[j] for j in range(len(chunk)) for _ in FAMILIES])
        logn_all = torch.cat([logn_fit[j] for j in range(len(chunk)) for _ in FAMILIES])
        Ca, va = adam_groups(C0, lam_all, logn_all, a.adam_steps, a.adam_lr)
        t_adam = time.time() - t0
        if a.lbfgs == 'joint':
            Cj, hj = lbfgs_groups(Ca, va, lam_all, logn_all, a.lbfgs_rounds, a.lbfgs_iters)
        elif a.lbfgs == 'batched':
            Cj, hj = lbfgs_batched(Ca, va, lam_all, logn_all, a.lbfgs_rounds * a.lbfgs_iters)
        for j, lk in enumerate(chunk):
            k = 10 ** lk
            lam_ch = I.at_interval(choice_pool, k, LAM_MAX).to(device)
            row = dict(lk=lk, kappa=k)
            for fi, f in enumerate(FAMILIES):
                g = 2 * j + fi
                if a.lbfgs in ('joint', 'batched'):
                    c, hist = Cj[g:g + 1], hj[g]
                else:
                    c, hist = lbfgs_one(Ca[g:g + 1], va[g].item(), lam_fit[j], logn_fit[j], a.lbfgs_rounds, a.lbfgs_iters)
                e, e_wk = rel_errors(c, lam_ch), rel_errors(st[j][f], lam_ch)
                row[f] = dict(C=c[0].cpu().tolist(), fit_hist=hist, choice_median=e.median().item(),
                              choice_meanlog=torch.log(e).mean().item(), wk_choice_median=e_wk.median().item())
            rows.append(row)
            print('kappa %9.4g | ' % k + ' | '.join('%s: %.2e (WK %.2e, %.2f)' % (
                f, row[f]['choice_median'], row[f]['wk_choice_median'], row[f]['wk_choice_median'] / row[f]['choice_median'])
                for f in FAMILIES), flush=True)
        rows.sort(key=lambda r: r['lk'])
        json.dump(dict(args=vars(a), coeff_names=COEFF_NAMES, families=FAMILIES, rows=rows), open(ROWS, 'w'))
        print('chunk of %d rows: Adam %.0f s, total %.0f s' % (len(chunk), t_adam, time.time() - t0), flush=True)


def choose(a):
    """Family per interval, at most two switches, minimising the summed mean log error at the rows (choice pool)."""
    rows = json.load(open(os.path.join(a.out, 'table_rows.json')))['rows']
    N = len(rows)
    cost = np.array([[r[f]['choice_meanlog'] for f in FAMILIES] for r in rows])     # (N rows, 2 families)
    # an interval i (rows i, i+1) in family f costs the two rows' scores in f; summing over intervals counts the inner
    # rows twice, which is the same for every assignment, so the comparison is fair
    icost = cost[:-1] + cost[1:]                                                    # (N-1 intervals, 2)
    best = None
    for f0 in range(2):
        for s1 in range(N):                     # first switch before interval s1 (N - 1 = none)
            for s2 in range(s1, N):             # second switch before interval s2 (s2 = s1 or >= N - 1: none)
                fam = np.full(N - 1, f0)
                fam[s1:] = 1 - f0
                fam[s2:] = f0 if s2 > s1 else fam[s2:]
                c = icost[np.arange(N - 1), fam].sum()
                if best is None or c < best[0] - 1e-12:
                    best = (c, fam.copy())
    fam = best[1]
    single = {f: icost[:, i].sum() for i, f in enumerate(FAMILIES)}
    switches = [rows[i + 1]['kappa'] for i in range(len(fam) - 1) if fam[i + 1] != fam[i]]
    out = dict(lk=[r['lk'] for r in rows], families=FAMILIES, interval_family=fam.tolist(),
               C={f: [r[f]['C'] for r in rows] for f in FAMILIES}, switches=switches,
               cost=dict(chosen=float(best[0]), **{f: float(v) for f, v in single.items()}))
    json.dump(out, open(os.path.join(a.out, 'table.json'), 'w'))
    print('switches at kappa %s; summed mean log error: chosen %.2f, %s' % (
        ', '.join('%.4g' % s for s in switches) or 'none', best[0], ', '.join('%s alone %.2f' % kv for kv in single.items())))
    for i in range(0, N - 1, 10):
        print('kappa %8.3g: family %s | choice-pool median %s' % (rows[i]['kappa'], FAMILIES[fam[i]], ' '.join(
            '%.2e' % rows[i][f]['choice_median'] for f in FAMILIES)))


class Table:
    """Coefficients for scaled eigenvalues at lambda_max = 0.5, from kappa: linear in log kappa within the family of
    kappa's interval; clamped outside."""

    def __init__(self, path=os.path.join(OUT, 'table.json'), family=None):
        """family: None for the chosen assignment, or one of FAMILIES for that family throughout (the yardstick of a
        network fine-tuned from that WK seed, which stays in its family)."""
        t = json.load(open(path))
        self.lk = torch.tensor(t['lk'], dtype=F64)
        self.fam = torch.tensor(t['interval_family']) if family is None else \
            torch.full((len(t['lk']) - 1,), t['families'].index(family), dtype=torch.long)
        self.C = torch.stack([torch.tensor(t['C'][f], dtype=F64) for f in t['families']])   # (2, N, T, 13)
        self.switches = t['switches']

    def __call__(self, kappa):
        """kappa (B,) -> (B, T, 13) float64."""
        lk = torch.log10(torch.as_tensor(kappa, dtype=F64).cpu())
        i = (torch.searchsorted(self.lk, lk) - 1).clamp(0, len(self.lk) - 2)
        w = ((lk - self.lk[i]) / (self.lk[i + 1] - self.lk[i])).clamp(0, 1)[:, None, None]
        f = self.fam[i]
        return (1 - w) * self.C[f, i] + w * self.C[f, i + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['fit', 'choose'])
    ap.add_argument('--lk_min', type=float, default=0.1)
    ap.add_argument('--lk_max', type=float, default=6.2)
    ap.add_argument('--per_decade', type=int, default=20)
    ap.add_argument('--n_fit', type=int, default=128)
    ap.add_argument('--n_choice', type=int, default=128)
    ap.add_argument('--adam_steps', type=int, default=600)
    ap.add_argument('--adam_lr', type=float, default=3e-3)
    ap.add_argument('--lbfgs_rounds', type=int, default=5)
    ap.add_argument('--lbfgs_iters', type=int, default=50)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--rows_at_once', type=int, default=8, help='rows whose Adam phases run together (fit stage)')
    ap.add_argument('--first_from', type=float, default=1.9, help='fit the rows from this log10 kappa up first (realistic range)')
    ap.add_argument('--lbfgs', default='each', choices=['each', 'joint', 'batched'],
                    help='L-BFGS per (row, family) as Part 3, or on the chunk\'s problems together (Part 1\'s built sample)')
    a = ap.parse_args()
    fit(a) if a.stage == 'fit' else choose(a)


if __name__ == '__main__':
    main()
