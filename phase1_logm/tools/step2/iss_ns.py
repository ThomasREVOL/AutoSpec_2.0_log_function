#!/usr/bin/env python
"""Inverse scaling and squaring with Newton-Schulz square roots (ISS-NS), decision 5's baseline at matched matrix
products (T62; phase1_logm/results/step2_baselines.md, part A, for the method, the product counts and the hypotheses).

A scaled as in training (divided by 2 est); k square roots by coupled Newton-Schulz with j_1 >= ... >= j_k iterations;
log A ~ 2^k (-sum_{i<=m} B^i / i), B = I - A^{1/2^k}, the series by Horner or Paterson-Stockmeyer, whichever is cheaper.
Everything is a polynomial in A, so it is computed at the eigenvalues.

Selection (never on the test sets): spectra drawn with seed 20261120 (4096 of dimension 1000, 512 per training size),
their scale with Generator seed 54321. For speed the selection scores every candidate on a geometric grid of GRID points
of lambda in [1e-7.5, 1] (bin centres), each matrix's error being its eigenvalue histogram times the squared error at the
bin centres, in float64; the chosen configurations are then scored exactly at the eigenvalues (the histogram's
agreement is printed). Score: the mean digits over s_1024, as the models' objective.
  (i)  one configuration per budget for all matrices;
  (ii) one per cell of (lambda_min, lambda_max): 0.25 decades of lambda_min times lambda_max below / above 0.6; a cell
       with fewer than 8 selection spectra takes (i)'s configuration.
Test: kappa_bands.py's sets (seed 20261110), scaled as the models' evaluation (Generator seed 12345), in float64 and float32,
next to the learned models and the references, by kappa band.

    python phase1_logm/tools/step2/iss_ns.py [--models DIR] [--out MD]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
from utils.logm_loss import DELTA_F, log_reference_error, scale_factor  # noqa: E402
from condition_number import draw  # noqa: E402
import kappa_bands as KB  # noqa: E402

device = KB.device
LN10 = math.log(10)
BUDGETS = [10, 15, 20, 30, 40, 60, 80, 100, 120, 160]
M_CAP = 1024
GRID = 1500
LO_LOG10 = -7.5
SIZES = KB.SIZES


# ------------------------------------------------------------------------------------------- product counts

def root_cost(j):
    return 1 if j == 1 else 3 * j - 3


def ps_cost(m, s):
    return s + m // s - 1 - (1 if m % s == 0 else 0)


def series_plan(m):
    """(products, s) for the series of m terms: s = 1 means Horner (m - 1 products)."""
    if m <= 1:
        return 0, 1
    best = (m - 1, 1)
    for s in range(2, m + 1):
        c = ps_cost(m, s)
        if c < best[0]:
            best = (c, s)
    return best


SERIES_COST = [0] + [series_plan(m)[0] for m in range(1, M_CAP + 1)]


def m_max(p):
    """The longest series affordable with p products (at most M_CAP); 0 if none (p < 0)."""
    if p < 0:
        return -1
    best = 1
    for m in range(1, M_CAP + 1):
        if SERIES_COST[m] <= p:
            best = m
    return best


M_MAX = {p: m_max(p) for p in range(0, max(BUDGETS) + 1)}


def sequences():
    """Root sequences (tuples of iterations), non-increasing: the full family up to 80 products of roots (j <= 20,
    k <= 12), plus a long first root and short later ones (j_1 <= 30, j <= 6, k <= 12) up to 160."""
    out = set()

    def rec(seq, prev, cost, cap, jmax_rest, kmax):
        out.add(tuple(seq))
        if len(seq) == kmax:
            return
        top = prev if seq else prev
        for j in range(1, top + 1):
            c = cost + root_cost(j)
            if c <= cap:
                rec(seq + [j], min(j, jmax_rest), c, cap, jmax_rest, kmax)

    rec([], 20, 0, 80, 20, 12)
    for j1 in range(1, 31):
        c1 = root_cost(j1)
        if c1 <= 160:
            rec([j1], min(j1, 6), c1, 160, 6, 12)
    return sorted(out)


# ------------------------------------------------------------------------------------------- evaluation (generic)

def ns_root(Y0, j, mul, eye):
    """j iterations of coupled Newton-Schulz from (Y0, I), with root_cost(j) products: the first Z Y = Y0 is free and
    the last Z is not formed."""
    T = 3 * eye - Y0
    Y = 0.5 * mul(Y0, T)
    if j == 1:
        return Y
    Z = 0.5 * T
    for it in range(1, j):
        T = 3 * eye - mul(Z, Y)
        Y_next = 0.5 * mul(Y, T)
        if it < j - 1:
            Z = 0.5 * mul(T, Z)
        Y = Y_next
    return Y


def series(B, m, mul, eye):
    """-sum_{i<=m} B^i / i by Horner or Paterson-Stockmeyer (series_plan), with the matrix operations' order."""
    c = [0.0] + [-1.0 / i for i in range(1, m + 1)]
    if m <= 0:
        return 0 * B
    _, s = series_plan(m)
    if s == 1:                                       # Horner: acc = c_m; acc = acc B + c_i
        acc = c[m] * B
        for i in range(m - 1, 0, -1):
            acc = mul(acc + c[i] * eye, B)
        return acc
    P = [eye, B]
    for _ in range(2, s + 1):
        P.append(mul(P[-1], B))
    r = m // s

    def block(jb):                                   # built when needed, so that a dense run holds only the powers
        q = 0 * eye
        for l in range(s):
            i = jb * s + l
            if 1 <= i <= m:
                q = q + c[i] * P[l]
        return q
    if m % s == 0:                                   # q_r is the constant c_m: the first Horner step is free
        acc = c[m] * P[s] + block(r - 1)
        start = r - 2
    else:
        acc = block(r)
        start = r - 1
    for jb in range(start, -1, -1):
        acc = mul(acc, P[s]) + block(jb)
    return acc


def iss_apply(A, seq, m, mul, eye):
    Y = A
    for j in seq:
        Y = ns_root(Y, j, mul, eye)
    return (2 ** len(seq)) * series(eye - Y, m, mul, eye)


def iss_eig(lam, seq, m, dtype):
    """X at the eigenvalues (elementwise), in dtype; lam (batch, n)."""
    x = lam.to(device=device, dtype=dtype)
    return iss_apply(x, seq, m, lambda a, b: a * b, torch.ones_like(x))


def count_products(A, seq, m):
    n = [0]

    def mul(a, b):
        n[0] += 1
        return a @ b
    iss_apply(A, seq, m, mul, torch.eye(A.shape[0], dtype=A.dtype))
    return n[0]


def cost(seq, m):
    return sum(root_cost(j) for j in seq) + SERIES_COST[m]


# ------------------------------------------------------------------------------------------- selection

def selection_set():
    parts = [draw(20261120, 4096, 1000)] + [draw(20261120 + d, 512, d) for d in SIZES]
    return [p / scale_factor(p[:, :1].cpu(), 0.5, torch.Generator().manual_seed(54321)) for p in parts]


def histogram(parts):
    """H (matrices, GRID): eigenvalue counts per geometric bin; lam_min, lam_max, n and log e_ser per matrix."""
    rows, info = [], []
    for lam in parts:
        idx = ((torch.log10(lam) - LO_LOG10) / (-LO_LOG10) * GRID).floor().clamp(0, GRID - 1).long()
        H = torch.zeros(lam.shape[0], GRID, dtype=torch.float64)
        H.scatter_add_(1, idx, torch.ones_like(lam))
        rows.append(H)
        info.append(torch.stack([lam[:, -1], lam[:, 0], torch.full((lam.shape[0],), float(lam.shape[1])),
                                 log_reference_error(lam, torch.ones_like(lam), 1024)], dim=1))
    return torch.cat(rows), torch.cat(info)


def cells_of(lmin, lmax):
    return (torch.floor(torch.log10(lmin) / 0.25).long() + 40) * 2 + (lmax >= 0.6).long()


def select(seqs, H, info, chunk=500):
    """Totals of digits per budget and configuration, over all selection matrices and per cell."""
    centres = 10 ** (LO_LOG10 + (torch.arange(GRID, dtype=torch.float64) + 0.5) * (-LO_LOG10) / GRID)
    xg = centres.to(device)
    logx = torch.log(xg)
    Hd = H.to(device)
    floor = torch.log(info[:, 2] * DELTA_F ** 2).to(device)
    ser = info[:, 3].to(device)
    cell = cells_of(info[:, 0], info[:, 1])
    ucell, cidx = torch.unique(cell, return_inverse=True)
    onehot = torch.zeros(len(ucell), H.shape[0], dtype=torch.float64)
    onehot[cidx, torch.arange(H.shape[0])] = 1
    onehot = onehot.to(device)
    nb = len(BUDGETS)
    tot = torch.full((nb, len(seqs)), -float('inf'), dtype=torch.float64)
    tot_cell = torch.full((nb, len(ucell), len(seqs)), -float('inf'), dtype=torch.float32)      # 289k sequences: memory
    # prefix cache along the sorted order
    stack = [((), xg)]
    t0 = time.time()
    for c0 in range(0, len(seqs), chunk):
        batch = seqs[c0:c0 + chunk]
        Ys = []
        for seq in batch:
            while not (len(stack[-1][0]) <= len(seq) and seq[:len(stack[-1][0])] == stack[-1][0]):
                stack.pop()
            while len(stack[-1][0]) < len(seq):
                pre, y = stack[-1]
                j = seq[len(pre)]
                stack.append((pre + (j,), ns_root(y, j, lambda a, b: a * b, torch.ones_like(y))))
            Ys.append(stack[-1][1])
        Y = torch.stack(Ys)                                            # (C, GRID)
        B = 1 - Y
        rc = torch.tensor([sum(root_cost(j) for j in s) for s in batch])
        need = torch.tensor([[M_MAX[b - int(r)] if b >= r else -1 for b in BUDGETS] for r in rc])   # (C, nb)
        S = torch.zeros(len(batch), nb, GRID, dtype=torch.float64, device=device)
        part = torch.zeros_like(B)
        term = torch.ones_like(B)
        mtop = int(need.max())
        needd = need.to(device)
        hits = {}
        for (ci, bi_) in (need >= 1).nonzero().tolist():
            hits.setdefault(int(need[ci, bi_]), []).append((ci, bi_))
        hits = {i: torch.tensor(v, device=device) for i, v in hits.items()}
        for i in range(1, mtop + 1):
            term = term * B
            part = part - term / i
            if i in hits:
                hit = hits[i]
                S[hit[:, 0], hit[:, 1]] = part[hit[:, 0]]
        pow2 = torch.tensor([2.0 ** len(s) for s in batch], dtype=torch.float64, device=device)
        F = (pow2[:, None, None] * S - logx) ** 2                      # (C, nb, GRID)
        for b in range(nb):
            E = Hd @ F[:, b, :].T                                      # (matrices, C)
            dig = -(torch.maximum(torch.log(E.clamp_min(1e-300)), floor[:, None]) - ser[:, None]) / LN10
            valid = (needd[:, b] >= 0)
            sm = dig.sum(0)
            sc = onehot @ dig
            sm[~valid] = -float('inf')
            sc[:, ~valid] = -float('inf')
            tot[b, c0:c0 + len(batch)] = sm.cpu()
            tot_cell[b, :, c0:c0 + len(batch)] = sc.cpu()
        print('  selection: %d / %d sequences, %.0f s' % (c0 + len(batch), len(seqs), time.time() - t0), flush=True)
    counts = onehot.sum(1).cpu()
    return tot, tot_cell, ucell, counts


# ------------------------------------------------------------------------------------------- main

def log_e_of(X, lam):
    e = ((X.double() - torch.log(lam.to(X.device).double())) ** 2).sum(1)
    floor = lam.shape[1] * DELTA_F ** 2
    return torch.log(torch.maximum(e, torch.full_like(e, floor))).cpu()


def iss_test(lam, cfg_i, cfg_cell, dtype, chunk=256):
    """log e for (i) and (ii) on a set lam (batch, n), per budget: dict b -> (log e (i), log e (ii))."""
    cell = cells_of(lam[:, -1], lam[:, 0])
    out = {}
    for b in BUDGETS:
        seq, m = cfg_i[b]
        le_i = torch.cat([log_e_of(iss_eig(c, seq, m, dtype), c) for c in lam.split(chunk)])
        le_ii = le_i.clone()
        for cv in torch.unique(cell).tolist():
            cfg = cfg_cell[b].get(cv)
            if cfg is None or cfg == cfg_i[b]:
                continue
            sel = cell == cv
            le_ii[sel] = torch.cat([log_e_of(iss_eig(c, cfg[0], cfg[1], dtype), c) for c in lam[sel].split(chunk)])
        out[b] = (le_i, le_ii)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns.md'))
    ap.add_argument('--large', type=int, default=KB.LARGE)
    ap.add_argument('--per_size', type=int, default=KB.PER_SIZE)
    ap.add_argument('--budgets', type=int, nargs='+', default=None, help='at most 160')
    a = ap.parse_args()
    global BUDGETS
    if a.budgets:
        BUDGETS = sorted(a.budgets)

    # the product counts, checked on a small dense matrix against the formula
    A = torch.rand(6, 6, dtype=torch.float64)
    A = A @ A.T / 20 + 0.1 * torch.eye(6, dtype=torch.float64)
    for seq, m in [((), 11), ((), 36), ((), 1024), ((1,), 7), ((4, 2), 20), ((6, 3, 1), 64)]:
        assert count_products(A, seq, m) == cost(seq, m), (seq, m, count_products(A, seq, m), cost(seq, m))
    print('product counts checked; s_11 %d, s_36 %d, s_1024 %d' % (cost((), 11), cost((), 36), cost((), 1024)))

    seqs = sequences()
    print('%d root sequences' % len(seqs), flush=True)
    sel = selection_set()
    H, info = histogram(sel)
    tot, tot_cell, ucell, counts = select(seqs, H, info)
    nsel = H.shape[0]
    cfg_i, cfg_cell, sel_mean = {}, {}, {}
    for bi, b in enumerate(BUDGETS):
        k = int(torch.argmax(tot[bi]))
        rc = sum(root_cost(j) for j in seqs[k])
        cfg_i[b] = (seqs[k], M_MAX[b - rc])
        sel_mean[b] = tot[bi, k].item() / nsel
        cfg_cell[b] = {}
        for ci, cv in enumerate(ucell.tolist()):
            if counts[ci] >= 8:
                kc = int(torch.argmax(tot_cell[bi, ci]))
                cfg_cell[b][cv] = (seqs[kc], M_MAX[b - sum(root_cost(j) for j in seqs[kc])])

    # the histogram's agreement with the exact score, for (i) on the selection set
    agree = []
    for b in BUDGETS:
        seq, m = cfg_i[b]
        dig = []
        for lam in sel:
            le = torch.cat([log_e_of(iss_eig(c, seq, m, torch.float64), c) for c in lam.split(1024)])
            dig.append(-(le - log_reference_error(lam, torch.ones_like(lam), 1024)) / LN10)
        agree.append(abs(torch.cat(dig).mean().item() - sel_mean[b]))

    # the dense route on a few matrices (random eigenvectors, n = 300), for (i)'s configurations
    dense_gap = 0.0
    gen = torch.Generator().manual_seed(3)
    lam_d = draw(20261121, 3, 300)
    lam_d = lam_d / scale_factor(lam_d[:, :1].cpu(), 0.5, torch.Generator().manual_seed(1))
    for row in lam_d:
        Q, _ = torch.linalg.qr(torch.randn(300, 300, generator=gen, dtype=torch.float64))
        Ad = ((Q * row) @ Q.T).to(device)
        Ld = (Q * torch.log(row)) @ Q.T
        for b in BUDGETS:
            seq, m = cfg_i[b]
            Xd = iss_apply(Ad, seq, m, lambda x, y: x @ y, torch.eye(300, dtype=torch.float64, device=device)).cpu()
            le_dense = math.log(max(((Xd - Ld) ** 2).sum().item(), 300 * DELTA_F ** 2))
            le_eig = log_e_of(iss_eig(row[None], seq, m, torch.float64), row[None]).item()
            dense_gap = max(dense_gap, abs(le_dense - le_eig) / LN10)

    models = KB.load_models(a.models)
    names = list(models)
    sets = {'dimension 1000, %d spectra (seed %d)' % (a.large, KB.SEED): [draw(KB.SEED, a.large, 1000)],
            'training sizes, %d each (seeds %d + size)' % (a.per_size, KB.SEED): [draw(KB.SEED + d, a.per_size, d) for d in SIZES]}
    lines = ['# Step 2 baselines: inverse scaling and squaring with Newton-Schulz roots', '',
             'Tool: `phase1_logm/tools/step2/iss_ns.py`. %d root sequences searched; selection on %d separate spectra; '
             'test on `kappa_bands.py`\'s sets. Digits over s_1024 (both errors floored at n delta_f^2).' % (len(seqs), nsel), '',
             '## Configurations chosen for (i) (k roots with their iterations, m series terms)', '',
             '| budget | roots (iterations each) | m | products | selection mean digits | histogram vs exact |',
             '|---|---|---|---|---|---|']
    for bi, b in enumerate(BUDGETS):
        seq, m = cfg_i[b]
        lines.append('| %d | %s | %d | %d | %.3f | %.1e |' % (b, ', '.join(map(str, seq)) or '(none)', m, cost(seq, m),
                                                           sel_mean[b], agree[bi]))
    lines += ['', 'Dense route (3 matrices of size 300, random eigenvectors, float64) against the eigenvalue route, '
              'every budget: largest difference %.2g digits.' % dense_gap]
    lines += ['', '(ii): number of distinct configurations per budget: ' +
              ', '.join('%d: %d' % (b, len(set(cfg_cell[b].values()))) for b in BUDGETS), '']

    for set_name, parts in sets.items():
        print('test set:', set_name, flush=True)
        R = {}
        res = {dt: {} for dt in ('float64', 'float32')}
        for lam_raw in parts:
            lam, rows = KB.evaluate(lam_raw, models)
            for k, v in rows.items():
                R.setdefault(k, []).append(v)
            for dt, tdt in (('float64', torch.float64), ('float32', torch.float32)):
                o = iss_test(lam, cfg_i, cfg_cell, tdt)
                for b in BUDGETS:
                    res[dt].setdefault(b, ([], []))
                    res[dt][b][0].append(o[b][0])
                    res[dt][b][1].append(o[b][1])
        R = {k: torch.cat(v) for k, v in R.items()}
        kappa, ser = R['kappa'], R['ser']
        dig = {k: -(R[k] - ser) / LN10 for k in ['s_11', 'Chebyshev 11', 'Chebyshev 36'] + names}
        iss = {dt: {b: (-(torch.cat(res[dt][b][0]) - ser) / LN10, -(torch.cat(res[dt][b][1]) - ser) / LN10) for b in BUDGETS}
               for dt in res}
        s11 = R['s_11']
        groups = [(KB.band_name(lo, hi), (kappa >= lo) & (kappa < hi)) for lo, hi in KB.BANDS] + [('all', torch.ones_like(kappa, dtype=torch.bool))]
        lines += ['## %s' % set_name, '']
        model_med = {}
        for g, s in groups:
            if int(s.sum()):
                model_med[g] = float(np.median([dig[k][s].median().item() for k in names]))
        for dt in ('float64', 'float32'):
            lines += ['### Digits over s_1024, median, ISS (i) / (ii), %s arithmetic' % dt, '',
                      '| kappa band | matrices | models (median of the seeds\' medians) | Chebyshev 11 | Chebyshev 36 | ' +
                      ' | '.join('%d products' % b for b in BUDGETS) + ' |', '|---|---|---|---|---|' + '---|' * len(BUDGETS)]
            for g, s in groups:
                n = int(s.sum())
                if n == 0:
                    continue
                cells = ['%.2f / %.2f' % (iss[dt][b][0][s].median().item(), iss[dt][b][1][s].median().item()) for b in BUDGETS]
                lines.append('| %s | %d | %.2f | %.2f | %.2f | %s |' % (g, n, model_med[g], dig['Chebyshev 11'][s].median().item(),
                                                                        dig['Chebyshev 36'][s].median().item(), ' | '.join(cells)))
            lines.append('')
        lines += ['### Worse than s_1024 and worse than s_11, ISS (i) / (ii), float64, all bands', '',
                  '| budget | worse than s_1024 | worse than s_11 |', '|---|---|---|']
        n = kappa.numel()
        for b in BUDGETS:
            wi, wii = iss['float64'][b]
            ei = ser - LN10 * wi
            eii = ser - LN10 * wii
            lines.append('| %d | %.1f%% / %.1f%% | %.1f%% / %.1f%% |' % (b, 100 * (wi < 0).float().mean().item(), 100 * (wii < 0).float().mean().item(),
                                                                       100 * (ei > s11).float().mean().item(), 100 * (eii > s11).float().mean().item()))
        lines += ['', '### Products ISS needs to reach the models\' median (float64; "> 160": not within the budgets)', '',
                  '| kappa band | models\' median | (i) | (ii) |', '|---|---|---|---|']
        for g, s in groups:
            if int(s.sum()) == 0:
                continue
            need = []
            for v in (0, 1):
                hit = [b for b in BUDGETS if iss['float64'][b][v][s].median().item() >= model_med[g]]
                need.append(str(hit[0]) if hit else '> 160')
            lines.append('| %s | %.2f | %s | %s |' % (g, model_med[g], need[0], need[1]))
        lines.append('')
        print('\n'.join(lines[-40:]), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    torch.save({'cfg_i': cfg_i, 'cfg_cell': cfg_cell}, a.out.replace('.md', '_configs.pt'))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
