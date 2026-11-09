#!/usr/bin/env python
"""Step 1 against matrix-product methods for the inverse (meeting of 3 November, point 1; Part A of
sessions/tasks/2026-11-03_step1_baselines.md).

Every method gives a polynomial P with lambda P(lambda) close to 1 on the spectrum. The two measures are
the trainer's (src/train_logm_backbone.py, lines 597-613), at the eigenvalue level, in float64:
  - residual: max |1 - lambda P / max(lambda P)| over the spectrum, that is 1 - min(lambda P) / max(lambda P);
    floored at 2^-52 (rounding), and the matrices at the floor are counted;
  - score: log(residual) / (T log(1 - lambda_min / lambda_max)), T = 10: the residual's log against the
    series' (1 - lambda / lambda_max)^T.

Cost: the number of n x n matrix products. A product by a multiple of I is free, as are sums and scalings.
Every count below comes from a dense implementation run with a counter (the checks at the top of the
report), which also checks that the method's dense result equals its eigenvalue version.

Methods (all given the exact [lambda_min, lambda_max], which the network also sees through its 5 smallest
and 5 largest eigenvalues; Newton-Schulz uses lambda_max only):
  - Chebyshev by the three-term recurrence (chebyshev_iteration, src/utils/cheb_utils.py): degree m costs
    m - 1 products, since the first step multiplies by mu I. The trainer's reference is degree 10, which it
    counts as 10 products.
  - Chebyshev by Paterson-Stockmeyer (phase1_logm/tools/step1/chebyshev_ps.py): degree 36 for 10 products;
    the values are the three-term recurrence's, only the cost differs.
  - Newton-Schulz for the inverse, X <- X (2I - A X), X_0 = I / lambda_max: residual (1 - lambda/lambda_max)^(2^k)
    after k steps, the Neumann series with 2^k terms. The first step multiplies by multiples of I, so k
    steps cost 2(k - 1) products.
  - A Polar Express-style composition: X <- X h(A X), with h of degree d - 1 chosen at each step by
    minimax on the current interval [l, u] of lambda P, that is 1 - t h(t) = T_d(y(t)) / T_d(y(0)),
    y(t) = (u + l - 2t) / (u - l). Its image is [1 - r, 1 + r], r = 1 / T_d(y(0)), the next step's interval.
    Since T_a(T_b) = T_ab, the k steps give exactly Chebyshev of degree d_1 ... d_k - 1 on the first
    interval (checked below). Cost: h(A) on the first step (Paterson-Stockmeyer, degree d - 1), then
    A X, h(I - A X) and the product by X at each later step: 0 then 2 per step for d = 2, 1 then 3 for
    d = 3, 2 then 4 for d = 5.
  - The trained models (.pth files in --models, loaded as in phase1_logm/tools/inference/dense_precision.py),
    on the spectra divided by the trainer's sketched norm estimate (the evaluation sketches, seed 12345,
    generated here on the CPU), in float64; their held-out mean in float32 is reported too.

Per method and matrix: the Chebyshev-equivalent degree (the smallest Chebyshev degree whose residual is no
larger) and the products to reach a residual of 1e-16 when the method is finished by Newton-Schulz (X
divided by max(lambda P), then each step squares the residual at 2 products).

Test spectra: a fresh draw of the trainer's test set (dimension 1000, 1280 spectra; the first half is the
trainer's selection half, the second the held-out half), as chebyshev_ps.py draws them. Tables are on the
held-out half, with the selection half's mean beside it.

    python phase1_logm/tools/step1/matrix_product_baselines.py [--models DIR ...] [--seed 0] [--out MD]

Writes phase1_logm/results/step1_matrix_product_baselines.md, and every matrix's numbers to the same name
with .csv.
"""
import argparse
import csv
import datetime
import glob
import math
import os
import re
import sys

import numpy as np
import torch
from numpy.polynomial import chebyshev as npcheb
from numpy.polynomial import polynomial as nppoly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'phase1_logm', 'tools', 'inference'))
from model.model import aq_norm  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
from chebyshev_ps import ps_products  # noqa: E402
from dense_precision import load_model  # noqa: E402

T = 10
EPS = 2.0 ** -52
TOL = 1e-16
SKETCH_DIM = 10
MAX_CHEB = 1100
BANDS = [(0, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, math.inf)]

HYPOTHESIS = [
    "## Hypotheses, stated before the run",
    "",
    "The brief's: at 10 products the quadratic arm beats Newton-Schulz (score 3.2), Chebyshev degree 10 (12) "
    "and the Neumann series of degree 1024 (102, at 20 products), and is about 1.2 times Chebyshev by "
    "Paterson-Stockmeyer (127); the Polar Express-style baseline at 10 products is unknown; Chebyshev of "
    "degree 1024 is far above every composition.",
    "",
    "Revised by Code before the run, for two reasons found while writing the tool:",
    "",
    "1. Counting. From X_0 = I / lambda_max, Newton-Schulz's first step multiplies only by multiples of I, so "
    "10 products give 6 steps, not 5: score exactly 6.4 (5 steps cost 8 products). The Neumann series with "
    "1024 terms (10 steps) costs 18 products. Likewise the trainer's Chebyshev of degree 10 costs 9 products, "
    "not 10.",
    "2. Composition. For the inverse, the greedy minimax step of degree d on [l, u] is the shifted Chebyshev "
    "polynomial T_d, and Chebyshev polynomials compose (T_a(T_b) = T_ab). So the Polar Express-style "
    "composition is not an approximation of the optimum: it is Chebyshev of degree d^k - 1 exactly, at 2 "
    "products per doubling. At 10 products this is degree 63 (d = 2), 80 (d = 3) or 124 (d = 5), against 36 "
    "for Paterson-Stockmeyer; Chebyshev of degree 1023 costs 18 products, not out of reach.",
    "",
    "Expected therefore: the Polar Express-style rows at 10 products above Paterson-Stockmeyer's 127, and so "
    "above the quadratic arm (about 150), by a factor of about 2 to 4 for d = 2 to 5; the quadratic arm "
    "between Paterson-Stockmeyer's degree 36 and the composition's degree 63; Newton-Schulz at 10 products "
    "6.4; the Neumann series with 1024 terms 102.4, below the quadratic arm; Chebyshev of degree 1023 far "
    "above every 10-product method.",
    "",
    "Rerun of 4 November with the models trained without the cond penalty (loss log_ratio_exp, listed first): no "
    "new hypothesis for this file; the head's scratch check on this draw gave them held-out means of 720 to 952.",
    "",
    "Rerun of 4 November with the models trained with state_norm exact (\"exact\" in their names, listed first; "
    "their hypotheses are in step1_exact_checks.md): the head's scratch check on this draw gave them held-out means "
    "of 825 to 1153 and medians of 336 to 851.",
    "",
]


# ---------------------------------------------------------------------------------------------- costs

def ps_count(m):
    """Products for a polynomial of degree m in a matrix X that is given (Paterson-Stockmeyer with the best
    block size, Horner when s = 1); the count of chebyshev_ps.paterson_stockmeyer."""
    if m <= 1:
        return 0
    return min((s - 1) + (m // s - 1 if m % s == 0 else m // s) for s in range(1, m + 1))


def pe_products(degrees):
    return ps_count(degrees[0] - 1) + sum(2 + ps_count(d - 1) for d in degrees[1:])

def pe_sequences(budget, first=True):
    """Every degree sequence of the composition (each degree at least 2) that costs at most budget products."""
    out = []
    for d in range(2, (budget // 2 + 2) ** 2 + 2):   # ps_count(m) >= 2 sqrt(m) - 2 bounds the degree
        cost = ps_count(d - 1) + (0 if first else 2)
        if cost <= budget:
            out += [(d,)] + [(d,) + rest for rest in pe_sequences(budget - cost, False)]
    return out


def ns_products(k):
    return max(2 * (k - 1), 0)


# ------------------------------------------------------------------------------ eigenvalue-level methods

def cheb_T(d, x):
    """T_d(x) by the three-term recurrence (elementwise)."""
    t0, t1 = torch.ones_like(x), x
    if d == 0:
        return t0
    for _ in range(d - 1):
        t0, t1 = t1, 2 * x * t1 - t0
    return t1


def residual_from_e(e):
    """The trainer's residual from lambda P, shape (B, n)."""
    e = e / e.abs().max(dim=1, keepdim=True).values
    return (1 - e).abs().max(dim=1).values


def residual_from_delta(delta):
    """The same from delta = 1 - lambda P, without the cancellation: (max delta - min delta) / (1 - min delta)."""
    lo, hi = delta.min(dim=1).values, delta.max(dim=1).values
    return (hi - lo) / (1 - lo)


def score(res, lam):
    """The score, with the residual floored at 2^-52."""
    t = lam.min(dim=1).values / lam.max(dim=1).values
    return torch.log(res.clamp_min(EPS)) / (T * torch.log1p(-t))


def chebyshev_residuals(lam, max_deg):
    """The trainer's residual of Chebyshev at every degree 0..max_deg, shape (max_deg + 1, B): the
    recurrence of chebyshev_iteration (src/utils/cheb_utils.py), on the exact interval."""
    lo, hi = lam.min(dim=1, keepdim=True).values, lam.max(dim=1, keepdim=True).values
    rho, mu = (hi - lo) / (hi + lo), 2 / (hi + lo)
    p_prev, p_curr = torch.zeros_like(lam), mu.expand_as(lam).clone()
    out = [residual_from_e(lam * p_curr)]
    omega = None
    for k in range(1, max_deg + 1):
        omega = 2.0 / (2.0 - rho ** 2) if k == 1 else 1.0 / (1.0 - (rho ** 2 / 4.0) * omega)
        p_prev, p_curr = p_curr, omega * ((1.0 - lam * mu) * p_curr + mu) + (1.0 - omega) * p_prev
        out.append(residual_from_e(lam * p_curr))
    return torch.stack(out)


def ns_delta(lam, k):
    """1 - lambda P after k Newton-Schulz steps from I / lambda_max."""
    return torch.exp((2 ** k) * torch.log1p(-lam / lam.max(dim=1, keepdim=True).values))


def pe_delta(lam, degrees):
    """1 - lambda P after the greedy minimax steps of the given degrees, from X_0 = I. The first step is
    computed from lambda, the later ones from delta (which is then of the order of r): delta <- T_d(delta / r)
    / T_d(1 / r), r <- 1 / T_d(1 / r). A matrix whose r is below 1e-30 is left as it is (far below the floor)."""
    lo, hi = lam.min(dim=1, keepdim=True).values, lam.max(dim=1, keepdim=True).values
    d = degrees[0]
    top = cheb_T(d, (hi + lo) / (hi - lo))
    delta, r = cheb_T(d, (hi + lo - 2 * lam) / (hi - lo)) / top, 1 / top
    for d in degrees[1:]:
        live = r > 1e-30
        rs = torch.where(live, r, torch.ones_like(r))
        top = cheb_T(d, 1 / rs)
        delta = torch.where(live, cheb_T(d, delta / rs) / top, delta)
        r = torch.where(live, 1 / top, r)
    return delta


def pe_steps_to_tol(lam, d, max_steps=60):
    """Products for the Polar Express-style composition of degree d alone to reach TOL, per matrix."""
    out = torch.full((lam.shape[0],), float('nan'), dtype=lam.dtype)
    for k in range(1, max_steps + 1):
        res = residual_from_delta(pe_delta(lam, [d] * k))
        hit = torch.isnan(out) & (res <= TOL)
        out[hit] = pe_products([d] * k)
        if not torch.isnan(out).any():
            break
    return out


def ns_alone_to_tol(lam):
    t = lam.min(dim=1).values / lam.max(dim=1).values
    k = torch.ceil(torch.log2(math.log(TOL) / torch.log1p(-t))).clamp_min(1)
    return 2 * (k - 1)


def ns_finish(res, products):
    """Products to reach TOL when Newton-Schulz finishes: X / max(lambda P), then delta squares each step."""
    steps = torch.where(res > TOL, torch.ceil(torch.log2(math.log(TOL) / torch.log(res))), torch.zeros_like(res))
    out = products + 2 * steps
    return torch.where(res < 1, out, torch.full_like(out, float('nan')))


def cheb_equivalent(res, table):
    """Smallest Chebyshev degree whose residual is no larger than res, per matrix (nan beyond the table)."""
    ok = table <= res.unsqueeze(0)
    first = ok.to(torch.int64).argmax(dim=0).to(res.dtype)
    return torch.where(ok.any(dim=0), first, torch.full_like(first, float('nan')))


# ------------------------------------------------------------------------------------------ dense checks

class Counter:
    def __init__(self):
        self.n = 0

    def mm(self, X, Y):
        self.n += 1
        return X @ Y


def cheb_dense(A, lo, hi, m, c):
    """chebyshev_iteration's recurrence on a dense matrix; the first step multiplies A by mu I."""
    eye = np.eye(A.shape[0])
    rho, mu = (hi - lo) / (hi + lo), 2 / (hi + lo)
    p_prev, p_curr, scalar = 0 * eye, mu * eye, True
    omega = None
    for k in range(1, m + 1):
        omega = 2.0 / (2.0 - rho ** 2) if k == 1 else 1.0 / (1.0 - (rho ** 2 / 4.0) * omega)
        Ap = mu * A if scalar else c.mm(A, p_curr)
        p_prev, p_curr = p_curr, omega * (p_curr - mu * Ap + mu * eye) + (1.0 - omega) * p_prev
        scalar = False
    return p_curr


def ns_dense(A, hi, k, c):
    eye = np.eye(A.shape[0])
    X, scalar = eye / hi, True
    for _ in range(k):
        AX = A / hi if scalar else c.mm(A, X)
        X = (2 * eye - AX) / hi if scalar else c.mm(X, 2 * eye - AX)
        scalar = False
    return X


def pe_h(d, l, u):
    """h in powers of delta = 1 - t, with t h(t) = 1 - T_d(y(t)) / T_d(y(0)) on [l, u]."""
    alpha, beta, y0 = (u + l - 2) / (u - l), 2 / (u - l), (u + l) / (u - l)
    phi = np.zeros(1)
    for coef in npcheb.cheb2poly([0] * d + [1])[::-1]:  # T_d(alpha + beta delta) by Horner in delta
        phi = nppoly.polyadd(nppoly.polymul(phi, [alpha, beta]), [coef])
    one_minus_phi = nppoly.polysub([1.0], phi / npcheb.chebval(y0, [0] * d + [1]))
    h, rem = nppoly.polydiv(one_minus_phi, [1.0, -1.0])  # 1 - phi vanishes at delta = 1 (t = 0)
    return h, np.abs(rem).max()


def pe_dense(A, lo, hi, degrees, c):
    """X <- X h(I - A X) from X = I, on the intervals of the greedy steps; h by Paterson-Stockmeyer."""
    eye = np.eye(A.shape[0])
    X, scalar, l, u, worst_rem = eye, True, lo, hi, 0.0
    for d in degrees:
        h, rem = pe_h(d, l, u)
        worst_rem = max(worst_rem, rem)
        D = eye - (A if scalar else c.mm(A, X))
        if len(h) == 1:
            hD = h[0] * eye
        else:
            products, _, hD = ps_products(len(h) - 1, D, h)
            c.n += products
        X = hD if scalar else c.mm(X, hD)
        scalar = False
        r = 1 / npcheb.chebval((u + l) / (u - l), [0] * d + [1])
        l, u = 1 - r, 1 + r
    return X, worst_rem


def dense_checks(models):
    """Products counted on a dense matrix (n = 40, condition number 100) and the dense result against the
    eigenvalue version, Q diag(P(lambda)) Q^T."""
    rng = np.random.default_rng(0)
    n = 40
    lam = np.geomspace(1.0, 1e-2, n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * lam) @ Q.T
    lt = torch.tensor(lam).unsqueeze(0)
    rows = []

    def compare(name, X, p, counted, expected, note=''):
        P = (Q * p) @ Q.T
        rows.append('| %s | %d | %d | %.1e | %s |' % (name, counted, expected, np.linalg.norm(X - P) / np.linalg.norm(P), note))

    for m in (10, 11):
        c = Counter()
        X = cheb_dense(A, lam.min(), lam.max(), m, c)
        compare('Chebyshev, three-term, degree %d' % m, X, chebyshev_iteration(lt, m)[0].numpy(), c.n, m - 1)
    for k in (5, 6):
        c = Counter()
        X = ns_dense(A, lam.max(), k, c)
        compare('Newton-Schulz, %d steps' % k, X, ((1 - ns_delta(lt, k)) / lt)[0].numpy(), c.n, ns_products(k))
    for degrees in ([2] * 6, [3] * 4, [5] * 3):
        c = Counter()
        X, rem = pe_dense(A, lam.min(), lam.max(), degrees, c)
        compare('Polar Express-style, degree %d x %d' % (degrees[0], len(degrees)), X,
                ((1 - pe_delta(lt, degrees)) / lt)[0].numpy(), c.n, pe_products(degrees),
                'remainder of the division by 1 - delta: %.0e' % rem)
    for name, (model, _) in models.items():
        with torch.no_grad():
            p_eig, coeffs, _ = model(lt, model_input=None, normalize=True)
        X, products = apply_quadratic_dense(torch.tensor(A), [cc[0] for cc in coeffs], model.state_norm)
        compare(name, X.numpy(), p_eig[0].detach().numpy(), products, T)
        break  # one model is enough: the applier is the same for every model (T71 checked it)
    return rows


def dense_float_checks():
    """The composition on a dense matrix in floating point: n = 300, eigenvalues 1, 1/kappa and the rest
    log-uniform between them; the residual from the eigenvalues of A X (float64) against the eigenvalue
    version, with X computed in float64 and in float32."""
    rng = np.random.default_rng(1)
    n = 300
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    rows = []
    for kappa in (1e3, 1e4, 1e5, 1e6):
        lam = np.sort(np.concatenate([[1.0, 1 / kappa], 10 ** rng.uniform(-np.log10(kappa), 0, n - 2)]))[::-1].copy()
        A = (Q * lam) @ Q.T
        A = (A + A.T) / 2
        for degrees in ([2] * 6, [5] * 3, [2] * 10):
            out = []
            for dtype in (np.float64, np.float32):
                X, _ = pe_dense(A.astype(dtype), lam.min(), lam.max(), degrees, Counter())
                AX = A @ X.astype(np.float64)
                mu = np.linalg.eigvalsh((AX + AX.T) / 2)
                out.append(1 - mu.min() / mu.max())
            r_eig = residual_from_delta(pe_delta(torch.tensor(lam).unsqueeze(0), degrees)).item()
            rows.append('| %.0e | degree %d x %d | %d | %.3g | %.3g | %.3g |' % (
                kappa, degrees[0], len(degrees), pe_products(degrees), r_eig, out[0], out[1]))
    return rows


# --------------------------------------------------------------------------------------------- data

def test_spectra(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return generate_linsolve(num_batches=40, batch_size=32, dim=1000, shift_ratio=0.0,
                             dtype=torch.float64).view(-1, 1000)


def scaled_by_norm_estimate(lam):
    """The spectra divided by the trainer's norm estimate with its evaluation sketches (seed 12345)."""
    n = lam.shape[1]
    gen = torch.Generator().manual_seed(12345)
    proj = (torch.randn(n, SKETCH_DIM, generator=gen) / np.sqrt(SKETCH_DIM)).double()
    theta = (torch.randn(n, 4 * SKETCH_DIM, generator=gen) / np.sqrt(4 * SKETCH_DIM)).double()
    out = []
    for chunk in lam.split(128):
        b = chunk.shape[0]
        out.append(chunk / aq_norm(chunk, proj.expand(b, -1, -1), theta.expand(b, -1, -1)).unsqueeze(1))
    return torch.cat(out)


def load_models(dirs):
    models = {}
    for d in dirs:
        norms = {}
        index = os.path.join(d, 'index.txt')
        if os.path.exists(index):
            with open(index) as f:
                for line in f:
                    name, path = line.split(maxsplit=1)
                    m = re.search(r'iter_\d+_(?:quadratic|linear)_([a-z0-9]+)_norm_', path)
                    # a run directory without a state-norm segment predates the option (30 October): rms
                    norms[name] = m.group(1) if m else 'rms'
        for path in sorted(glob.glob(os.path.join(d, '*.pth'))):
            name = os.path.basename(path)[:-4]
            # every model must be listed by its file name, since its state norm comes from its run directory; a model
            # evaluated with the wrong one scores about 0 (8 November: an index written as "<seed> <run dir>")
            if name + '.pth' not in norms:
                raise SystemExit('%s: %s.pth is not in %s (lines "<model file> <run directory>"), so its state norm '
                                 'is unknown' % (d, name, index))
            models[name] = load_model(path, norms[name + '.pth'])
    order = lambda name: (not name.startswith('quadratic'), '_e400_' in name, name)  # noqa: E731
    return {name: models[name] for name in sorted(models, key=order)}


def model_residuals(model, lam_scaled, dtype):
    m = model.to(dtype)
    res = []
    with torch.no_grad():
        for chunk in lam_scaled.to(dtype).split(256):
            p, _, _ = m(chunk, model_input=None, normalize=True)
            e = p * chunk
            e = e / e.abs().max(dim=1, keepdim=True).values
            res.append((1 - e).abs().max(dim=1).values)
    model.double()
    return torch.cat(res).double()


# --------------------------------------------------------------------------------------------- main

def inf_median(x, label):
    """The median with nan counted as larger than everything (beyond the table, or diverging)."""
    m = torch.where(torch.isnan(x), torch.full_like(x, math.inf), x).median().item()
    return label if m == math.inf else '%.0f' % m


def inf_max(x, label):
    return label if torch.isnan(x).any() else '%.0f' % x.max().item()


def fmt(x, digits=1):
    if x != x:
        return '-'
    return ('%.' + str(digits) + 'f') % x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_matrix_product_baselines.md'))
    a = ap.parse_args()

    models = load_models(a.models)
    lam = test_spectra(a.seed)
    B, half = lam.shape[0], lam.shape[0] // 2
    kappa = lam.max(dim=1).values / lam.min(dim=1).values
    table = chebyshev_residuals(lam, MAX_CHEB)

    # method name -> (products, degree of P, residual per matrix, group)
    methods = {}

    def add(name, products, degree, res, group):
        methods[name] = (products, degree, res, group)

    add('Chebyshev, three-term, degree 10 (the trainer\'s reference; it counts 10)', 9, 10, table[10], 10)
    add('Chebyshev, three-term, degree 11', 10, 11, table[11], 10)
    add('Chebyshev, Paterson-Stockmeyer, degree 36', ps_count(36), 36, table[36], 10)
    add('Newton-Schulz, 6 steps', ns_products(6), 63, residual_from_delta(ns_delta(lam, 6)), 10)
    for degrees in ([2] * 6, [3] * 4, [5] * 3):
        add('Polar Express-style, degree %d x %d steps' % (degrees[0], len(degrees)), pe_products(degrees),
            int(np.prod(degrees)) - 1, residual_from_delta(pe_delta(lam, degrees)), 10)
    lam_scaled = scaled_by_norm_estimate(lam)
    float32_means = {}
    for name, (model, transition) in models.items():
        res = model_residuals(model, lam_scaled, torch.float64)
        add(name, T, 2 ** T if transition == 'quadratic' else T + 1, res, 10)
        float32_means[name] = score(model_residuals(model, lam_scaled, torch.float32), lam)[half:].mean().item()
    add('Newton-Schulz, 5 steps (the brief\'s 10-product count)', ns_products(5), 31, residual_from_delta(ns_delta(lam, 5)), 20)
    add('Neumann series, 1024 terms (Newton-Schulz, 10 steps)', ns_products(10), 1023, residual_from_delta(ns_delta(lam, 10)), 20)
    add('Newton-Schulz, 11 steps', ns_products(11), 2047, residual_from_delta(ns_delta(lam, 11)), 20)
    add('Polar Express-style, degree 2 x 10 steps', pe_products([2] * 10), 1023, residual_from_delta(pe_delta(lam, [2] * 10)), 20)
    add('Polar Express-style, degree 2 x 11 steps', pe_products([2] * 11), 2047, residual_from_delta(pe_delta(lam, [2] * 11)), 20)
    add('Chebyshev, Paterson-Stockmeyer, degree 1024', ps_count(1024), 1024,
        residual_from_e(lam * chebyshev_iteration(lam, 1024)), 20)

    # ---- checks
    checks = ['## Checks', '',
              'Matrix products counted on a dense matrix (n = 40, condition number 100, float64) and the dense '
              'result against the eigenvalue version Q diag(P(lambda)) Q^T:', '',
              '| Method | Products counted | Expected | Relative difference | Note |', '|---|---|---|---|---|']
    checks += dense_checks(models)
    ps_ok = all(ps_count(m) == ps_products(m, np.eye(2) / 2, np.ones(m + 1))[0] for m in range(2, 61))
    deg_comp = []
    for degrees in ([2] * 5, [2] * 6, [3] * 4, [5] * 3, [2] * 10):
        r_pe = residual_from_delta(pe_delta(lam, degrees))
        r_ch = table[int(np.prod(degrees)) - 1]
        above = (r_pe > 1e-8) & (r_ch > 1e-8)
        deg_comp.append('degree %d (%s): %.0e' % (int(np.prod(degrees)) - 1, ' x '.join(map(str, degrees)),
                                                  (torch.log(r_pe[above]) - torch.log(r_ch[above])).abs().max().item()))
    cheb_ok = max((residual_from_e(lam * chebyshev_iteration(lam, m)) - table[m]).abs().max().item() for m in (10, 36))
    checks += ['',
               'Paterson-Stockmeyer: the count used here equals chebyshev_ps.py\'s for every degree 2 to 60: %s; '
               'degree 36 costs %d, degree 1024 costs %d.' % ('yes' if ps_ok else 'NO', ps_count(36), ps_count(1024)),
               '',
               'The composition is Chebyshev: largest |log residual difference| between the Polar Express-style '
               'composition and chebyshev_iteration at the same degree, on the %d spectra (residuals above 1e-8, '
               'where rounding is negligible): %s.'
               % (B, '; '.join(deg_comp)),
               '',
               'The Chebyshev table used for every degree equals chebyshev_iteration at degrees 10 and 36 to %.0e.' % cheb_ok,
               '',
               'The composition on a dense matrix in floating point (n = 300, eigenvalues 1, 1/kappa and the rest '
               'log-uniform between them; residual from the eigenvalues of A X):', '',
               '| Condition number | Steps | Products | Residual, eigenvalue level | Dense, float64 | Dense, float32 |',
               '|---|---|---|---|---|---|']
    checks += dense_float_checks() + ['']

    # ---- per-matrix quantities
    per = {}
    for name, (products, degree, res, group) in methods.items():
        per[name] = dict(score=score(res, lam), res=res, eq=cheb_equivalent(res, table),
                         finish=ns_finish(res, float(products)))
    ho = slice(half, B)

    lines = ['# Step 1 against matrix-product methods for the inverse', '',
             'Written by `phase1_logm/tools/step1/matrix_product_baselines.py` on %s, seed %d. %d spectra of '
             'dimension 1000 from the trainer\'s generator, in float64 (condition number: median %.3g, from %.3g to '
             '%.3g); tables on the held-out half (%d spectra) unless said. Score: log(residual) / (10 log(1 - '
             'lambda_min / lambda_max)). Cost: matrix products, a product by a multiple of I being free.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), a.seed, B, kappa.median(), kappa.min(), kappa.max(), B - half),
             '']
    lines += HYPOTHESIS + checks
    head = ('| Method | Products | Degree of P | Score: mean (selection) | mean | median | worst | Residual: mean | '
            'median | worst | Chebyshev-equivalent degree, median | Products to 1e-16 with Newton-Schulz: median | worst | '
            'At the floor |')
    sep = '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'

    def row(name):
        products, degree, res, _ = methods[name]
        q = per[name]
        s, r, f = q['score'][ho], q['res'][ho], q['finish'][ho]
        return '| %s | %d | %d | %s | %s | %s | %s | %.4g | %.4g | %.4g | %s | %s | %s | %d |' % (
            name, products, degree, fmt(q['score'][:half].mean().item()), fmt(s.mean().item()), fmt(s.median().item()),
            fmt(s.min().item()), r.mean().item(), r.median().item(), r.max().item(),
            inf_median(q['eq'][ho], '> %d' % MAX_CHEB), inf_median(f, 'diverges'), inf_max(f, 'diverges'),
            int((r <= EPS).sum()))

    lines += ['## About 10 matrix products', '', head, sep] + [row(n) for n, v in methods.items() if v[3] == 10]
    lines += ['', '## Degree about 1024, or about 20 products', '', head, sep] + [row(n) for n, v in methods.items() if v[3] == 20]

    # ---- the models against Chebyshev
    t_ho = lam[ho].min(dim=1).values / lam[ho].max(dim=1).values
    cheb_mean = (torch.log(table[:, ho].clamp_min(EPS)) / (T * torch.log1p(-t_ho)).unsqueeze(0)).mean(dim=1)
    lines += ['', '## The models against Chebyshev', '',
              'Held-out mean score in float64 (this table) and in float32 (the trainer\'s precision); the Chebyshev '
              'degree with the same held-out mean score, and its cost by Paterson-Stockmeyer.', '',
              '| Model | Mean, float64 | Mean, float32 | Chebyshev degree with the same mean | Its products (Paterson-Stockmeyer) | '
              'The best composition at 10 products (degree 5 x 3), times the model |', '|---|---|---|---|---|---|']
    pe10 = per['Polar Express-style, degree 5 x 3 steps']['score'][ho].mean().item()
    for name in models:
        s = per[name]['score'][ho].mean().item()
        m = int(torch.nonzero(cheb_mean >= s)[0]) if (cheb_mean >= s).any() else None
        lines.append('| %s | %.1f | %.1f | %s | %s | %.2f |' % (name, s, float32_means[name], m if m is not None else '-',
                                                                ps_count(m) if m is not None else '-', pe10 / s))

    # ---- by condition number
    band_names = ['%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf') for lo, hi in BANDS]
    masks = [(kappa[ho] >= lo) & (kappa[ho] < hi) for lo, hi in BANDS]
    lines += ['', '## By condition number (held-out mean score)', '',
              '| Method | Products | ' + ' | '.join(band_names) + ' |', '|---|---|' + '---|' * len(BANDS),
              '| (matrices) | | ' + ' | '.join(str(int(mk.sum())) for mk in masks) + ' |']
    for name, (products, degree, res, group) in methods.items():
        s = per[name]['score'][ho]
        lines.append('| %s | %d | %s |' % (name, products, ' | '.join(fmt(s[mk].mean().item()) if mk.any() else '-' for mk in masks)))

    # ---- every composition that fits in 10 products
    seqs = pe_sequences(T)
    by_degree = {}
    for s in seqs:
        by_degree.setdefault(int(np.prod(s)) - 1, s)
    comp = {m: score(residual_from_delta(pe_delta(lam[ho], list(s))), lam[ho]) for m, s in by_degree.items()}
    best = max(by_degree)
    beaten = torch.stack([comp[m] > comp[best] for m in by_degree if m != best]).any(dim=0)
    band_best = [max(by_degree, key=lambda m: comp[m][mk].mean().item()) for mk in masks if mk.any()]
    best_seqs = ', '.join('(%s)' % ', '.join(map(str, s)) for s in seqs if int(np.prod(s)) - 1 == best)
    lines += ['', '## Every composition that fits in 10 products', '',
              '%d degree sequences (each degree at least 2, in any order) cost at most %d products by the count above; '
              'they give %d different degrees of P. The largest, %d, comes only from %s. A composition is Chebyshev of '
              'degree d_1 ... d_k - 1 on the exact interval (Checks), so its residual is that degree\'s. On the held-out '
              'half, a sequence does better than %s on %d matrices of %d; the best mean score in each band of the table '
              'above is degree %s.' % (len(seqs), T, len(by_degree), best, best_seqs, best_seqs, int(beaten.sum()),
                                       B - half, ', '.join(str(m) for m in band_best))]

    # ---- alone to 1e-16
    alone = {'Newton-Schulz': ns_alone_to_tol(lam)}
    for d in (2, 3, 5):
        alone['Polar Express-style, degree %d' % d] = pe_steps_to_tol(lam, d)
    lines += ['', '## Methods alone to a residual of 1e-16 (held-out)', '', '| Method | Products: median | worst |', '|---|---|---|']
    for name, v in alone.items():
        lines.append('| %s | %s | %s |' % (name, inf_median(v[ho], '> 60 steps'), inf_max(v[ho], '> 60 steps')))
    lines += ['',
              'All measures are at the eigenvalue level, with the exact interval. A residual at the floor (2^-52) caps '
              'the score, so the worst score of a row with matrices at the floor is the cap of the best-conditioned '
              'matrix, not a failure. In the degree-1024 rows many matrices are at or near the floor, and the means '
              'depend on how it is reached: the composition is computed exactly at the eigenvalue level (then floored at '
              '2^-52), while the three-term recurrence\'s own rounding stops near 1e-12; so the composition of degree '
              '1023 can show a higher mean than Chebyshev of degree 1024, which is not possible in exact arithmetic. '
              'Compare those rows in the ill-conditioned band. Paterson-Stockmeyer at high degree is not checked on '
              'dense matrices here; the composition is (Checks).', '']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(os.path.splitext(a.out)[0] + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['matrix', 'half', 'kappa', 'method', 'products', 'degree', 'residual', 'score',
                    'chebyshev_equivalent_degree', 'products_to_1e-16_with_newton_schulz'])
        for name, (products, degree, res, group) in methods.items():
            q = per[name]
            for i in range(B):
                w.writerow([i, 'selection' if i < half else 'held-out', '%.6g' % kappa[i].item(), name, products, degree,
                            '%.6e' % q['res'][i].item(), '%.6g' % q['score'][i].item(),
                            '' if q['eq'][i] != q['eq'][i] else int(q['eq'][i]),
                            '' if q['finish'][i] != q['finish'][i] else int(q['finish'][i])])
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
