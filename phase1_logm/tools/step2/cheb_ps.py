#!/usr/bin/env python
"""Chebyshev interpolation of log evaluated by Paterson-Stockmeyer in the Chebyshev basis, on matrices or elementwise,
with its products counted; and the float32 test asked by the head (10 November; results in
phase1_logm/results/step2_fixed_accuracy.md, "Chebyshev by Paterson-Stockmeyer in float32").

The form. With p(x) = sum_{k<=d} c_k T_k(x) and a block size s, the identity 2 T_l T_m = T_{m+l} + T_{m-l} gives
T_{js+l} = 2 T_l T_j(T_s) - T_{js-l}, so p = sum_{j<=r} a_j(x) T_j(T_s(x)), r = floor(d / s), with deg a_j < s
(decompose). Evaluation:
  - T_2(X), ..., T_s(X) by T_{k+1} = 2 X T_k - T_{k-1}: s - 1 products;
  - Clenshaw in y = T_s(X) with the matrix coefficients A_j = sum_l a_{j,l} T_l(X):
    b_j = A_j + 2 Y b_{j+1} - b_{j+2}, p = A_0 + Y b_1 - b_2: r products, one fewer when A_r is a multiple of I
    (s divides d).
Total s - 1 + floor(d/s) - [s | d], the Paterson-Stockmeyer count. X = (2A - (lo + hi) I) / (hi - lo) maps the interval
[lo, hi] (the true extremes, the network's information) to [-1, 1]. Both recurrences are Chebyshev-basis recurrences on
[-1, 1], where |T_k| <= 1, so no coefficient grows geometrically (unlike a monomial Paterson-Stockmeyer).

The test (main): the dense_check matrices (2 per kappa band, n = 1000, random eigenvectors), Chebyshev of log on the
exact interval at every product count from 4 to 60, evaluated densely in float32 and in float64, against scipy logm;
then, per matrix, the products needed in each precision to reach the learned model's error on that matrix (q 8200, the
timing model) and 1e-3, 1e-4, 1e-5.

    python phase1_logm/tools/step2/cheb_ps.py [--n 1000] [--per_band 2] [--out MD]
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
import kappa_bands as KB  # noqa: E402
import fixed_accuracy as FA  # noqa: E402

device = KB.device


def plan(p):
    """(degree, s) of the largest Paterson-Stockmeyer polynomial affordable with p products."""
    best = (0, 1)
    for s in range(1, p + 2):
        d = s * (p - s + 2)
        if d > best[0]:
            best = (d, s)
    return best


def ps_count(d, s):
    return s - 1 + d // s - (1 if d % s == 0 else 0)


def decompose(c, s):
    """a (r + 1, s): p = sum_j (sum_l a[j, l] T_l) T_j(T_s), from the Chebyshev coefficients c (d + 1,), float64."""
    c = c.clone().double().cpu()
    d = c.numel() - 1
    r = d // s
    a = torch.zeros(r + 1, s, dtype=torch.float64)
    for k in range(d, s - 1, -1):
        j, l = divmod(k, s)
        if l == 0:
            a[j, 0] += c[k]
        else:
            a[j, l] += 2 * c[k]
            c[j * s - l] -= c[k]
    a[0, :s] += c[:s]
    return a


def evaluate(Xm, a, mul, eye):
    """p(X) from decompose's a; mul is the product (matrix or elementwise). Coefficients cast to X's dtype."""
    r, s = a.shape[0] - 1, a.shape[1]
    a = a.to(device=Xm.device, dtype=Xm.dtype)
    T = [eye, Xm]
    for _ in range(2, s + 1):
        T.append(2 * mul(Xm, T[-1]) - T[-2])
    Y = T[s]

    def coef(j):
        out = a[j, 0] * eye
        for l in range(1, s):
            if a[j, l] != 0:
                out = out + a[j, l] * T[l]
        return out
    if r == 0:
        return coef(0)
    # Clenshaw in y = T_s: b_{r+1} = b_{r+2} = 0
    scalar_top = bool((a[r, 1:] == 0).all())               # A_r = a_{r,0} I: Y A_r needs no product
    b2 = torch.zeros_like(eye)
    b1 = coef(r)
    for j in range(r - 1, 0, -1):
        Yb = (a[r, 0] * Y) if (j == r - 1 and scalar_top) else mul(Y, b1)
        b1, b2 = coef(j) + 2 * Yb - b2, b1
    Yb = (a[r, 0] * Y) if (r == 1 and scalar_top) else mul(Y, b1)
    return coef(0) + Yb - b2


def log_cheb_matrix(A, lo, hi, p):
    """log A by Chebyshev of degree plan(p) on [lo, hi], evaluated densely in A's dtype; coefficients in float64."""
    d, s = plan(p)
    c = FA.cheb_coeffs(torch.tensor([[lo]], dtype=torch.float64, device=A.device),
                       torch.tensor([[hi]], dtype=torch.float64, device=A.device), d)[0]
    a = decompose(c, s)
    n = A.shape[0]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    Xm = (2 * A - (lo + hi) * eye) / (hi - lo)
    return evaluate(Xm, a, lambda x, y: x @ y, eye)


def self_check():
    """decompose + evaluate against Clenshaw (elementwise, float64), and the product count on a small dense matrix."""
    worst, counts = 0.0, []
    lam = KB.scaled(FA.draw(KB.SEED + 9, 4, 200)).to(device)
    for p in (4, 10, 17, 30, 60):
        d, s = plan(p)
        for i in range(lam.shape[0]):
            x = lam[i:i + 1]
            lo, hi = x[:, -1:], x[:, :1]
            c = FA.cheb_coeffs(lo, hi, d)
            ref = FA.clenshaw(x, lo, hi, c)
            Xe = (2 * x - lo - hi) / (hi - lo)
            got = evaluate(Xe, decompose(c[0], s), lambda u, v: u * v, torch.ones_like(Xe))
            worst = max(worst, (got - ref).abs().max().item())
        A = torch.rand(8, 8, dtype=torch.float64)
        A = A @ A.T / 8 + 0.1 * torch.eye(8, dtype=torch.float64)
        w = torch.linalg.eigvalsh(A)
        k = [0]

        def mul(u, v):
            k[0] += 1
            return u @ v
        cc = FA.cheb_coeffs(torch.tensor([[w[0].item()]], dtype=torch.float64), torch.tensor([[w[-1].item()]], dtype=torch.float64), d)[0]
        eye = torch.eye(8, dtype=torch.float64)
        evaluate((2 * A - (w[0] + w[-1]) * eye) / (w[-1] - w[0]), decompose(cc, s), mul, eye)
        counts.append((p, d, s, k[0], ps_count(d, s)))
    return worst, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--model', default='q 8200')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--per_band', type=int, default=2)
    ap.add_argument('--pmax', type=int, default=60)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_cheb_ps_float32.md'))
    a = ap.parse_args()
    worst, counts = self_check()
    print('decomposition vs Clenshaw: %.1e; products counted / formula: %s' % (worst, counts), flush=True)
    import dense_check as DC
    from model.logm_model import run_exact  # noqa: F401
    from utils.logm_utils import apply_quadratic_dense
    models = KB.load_models(a.models)
    model, mdt = models[a.model]
    gen = torch.Generator().manual_seed(7)
    targets_fixed = [1e-3, 1e-4, 1e-5]
    rows = []
    for k, (band, lam_raw) in enumerate(DC.pick(a.n, a.per_band)):
        n = lam_raw.numel()
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        A = (Q * lam_raw) @ Q.T
        A = (A + A.T) / 2
        L_ref = np.real(scipy.linalg.logm(A.numpy()))
        nref = np.linalg.norm(L_ref)
        lo, hi = lam_raw[-1].item(), lam_raw[0].item()
        kappa = hi / lo
        # the learned model's error on this matrix (float32, as dense_check)
        scale = KB.scale_factor(lam_raw[:1].unsqueeze(0), 0.5, torch.Generator().manual_seed(12345 + k)).item()
        lam = (lam_raw / scale).unsqueeze(0)
        with torch.no_grad():
            _, coeffs, _ = model(lam.to(device=device, dtype=mdt), coeff_only=True)
            X, l1, _ = apply_quadratic_dense((A / scale).to(device=device, dtype=torch.float32), [c[0] for c in coeffs],
                                             state_norm='exact', return_scale=True)
        L_learn = (X.double() * math.exp(l1.double().item())).cpu().numpy() + math.log(scale) * np.eye(n)
        e_learn = np.linalg.norm(L_learn - L_ref) / nref
        errs = {}
        for dt in (torch.float32, torch.float64):
            Ad = A.to(device=device, dtype=dt)
            e = []
            for p in range(4, a.pmax + 1):
                with torch.no_grad():
                    L = log_cheb_matrix(Ad, lo, hi, p).double().cpu().numpy()
                e.append(np.linalg.norm(L - L_ref) / nref)
            errs[str(dt).split('.')[-1]] = e
        def need(e, t):
            for i, v in enumerate(e):
                if v <= t:
                    return 4 + i
            return None
        row = dict(band=band, kappa=kappa, e_learn=e_learn)
        for dn, e in errs.items():
            row[dn] = [need(e, t) for t in [e_learn] + targets_fixed]
            row[dn + '_floor'] = min(e)
        rows.append(row)
        print(band, '%.3g' % kappa, 'learned %.1e' % e_learn, 'f32', row['float32'], 'f64', row['float64'],
              'floors %.1e / %.1e' % (row['float32_floor'], row['float64_floor']), flush=True)
    fmt = lambda v: '> %d' % a.pmax if v is None else str(v)  # noqa: E731
    lines = ['# Chebyshev by Paterson-Stockmeyer (Chebyshev basis), dense, float32 against float64', '',
             'Tool: `phase1_logm/tools/step2/cheb_ps.py`. Decomposition against Clenshaw: %.1e; products counted equal the '
             'formula: %s. Matrices: dense_check\'s (n = %d, random eigenvectors). Products searched from 4 to %d. '
             'Relative error against scipy logm (float64).' % (worst, all(c[3] == c[4] for c in counts), a.n, a.pmax), '',
             '| band | kappa | learned error (%s) | products to reach it, float32 / float64 | 1e-3 | 1e-4 | 1e-5 | best error, float32 / float64 |' % a.model,
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        cells = ['%s / %s' % (fmt(r['float32'][i]), fmt(r['float64'][i])) for i in range(4)]
        lines.append('| %s | %.3g | %.1e | %s | %.1e / %.1e |' % (r['band'], r['kappa'], r['e_learn'], ' | '.join(cells),
                                                                 r['float32_floor'], r['float64_floor']))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
