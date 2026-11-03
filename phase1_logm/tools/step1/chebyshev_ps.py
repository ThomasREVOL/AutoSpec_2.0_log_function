"""Step 1's Chebyshev reference at the degrees Paterson-Stockmeyer reaches with the same matrix products.

The trainer's reference (`train_logm_backbone.py`, lines 392-398) builds Chebyshev one degree per matrix
product, so 10 products give degree 10. Paterson-Stockmeyer evaluates a polynomial of a matrix with fewer
products: it computes A^2, ..., A^s once, writes the polynomial as blocks of s terms in I, A, ..., A^(s-1)
(sums and scalings only) and joins the blocks by Horner's rule in A^s.

Part 1 counts its products per degree, checked against the direct sum on a random matrix.
Part 2 computes the trainer's two measures for Chebyshev at degree 10 (the reference), 25 (8 products)
and 36 (10 products), on a fresh draw of the trainer's test spectra (dimension 1000, 1280 spectra; the
cached test file is on the cluster only): the residual max|1 - lambda P| with lambda P scaled to a
maximum of 1, and the objective log(residual) / (T log(1 - lmin/lmax)) with T = 10 (lines 610-620).

Usage, from the repository root:  python phase1_logm/tools/step1/chebyshev_ps.py [--seed 0]
Writes phase1_logm/results/step1_chebyshev_ps.md.
"""
import argparse
import datetime
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402

T = 10


def paterson_stockmeyer(c, X, s):
    """Evaluate sum_i c[i] X^i with block size s; return the value and the number of matrix products."""
    m = len(c) - 1
    products = 0
    powers = [np.eye(X.shape[0]), X]
    for _ in range(2, s + 1):
        powers.append(powers[-1] @ X)
        products += 1
    r = m // s

    def block(k):
        return sum(c[s * k + j] * powers[j] for j in range(min(s - 1, m - s * k) + 1))

    if m == s * r:  # the top block is a number: its product with X^s costs nothing
        Y = c[m] * powers[s] + block(r - 1)
        start = r - 2
    else:
        Y = block(r)
        start = r - 1
    for k in range(start, -1, -1):
        Y = Y @ powers[s] + block(k)
        products += 1
    return Y, products


def ps_products(m, X, c):
    """Fewest products over the block size s, with the value it gives."""
    best = min(range(1, m + 1), key=lambda s: paterson_stockmeyer(c, X, s)[1])
    Y, products = paterson_stockmeyer(c, X, best)
    return products, best, Y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    lines = [f"# Step 1's Chebyshev reference with Paterson-Stockmeyer",
             "",
             f"Written by `phase1_logm/tools/step1/chebyshev_ps.py` on "
             f"{datetime.datetime.now():%Y-%m-%d %H:%M}, seed {args.seed}.",
             "",
             "## Matrix products per degree (Paterson-Stockmeyer)",
             "",
             "| Degree | Matrix products | Block size s | Error against the direct sum |",
             "|---|---|---|---|"]
    rng = np.random.default_rng(args.seed)
    X = rng.standard_normal((6, 6)) / 3
    for m in (4, 9, 16, 25, 36, 37):
        c = rng.standard_normal(m + 1)
        products, s, Y = ps_products(m, X, c)
        direct = sum(c[i] * np.linalg.matrix_power(X, i) for i in range(m + 1))
        lines.append(f"| {m} | {products} | {s} | {np.abs(Y - direct).max():.1e} |")
    top = max(m for m in range(1, 60) if ps_products(m, np.eye(2) / 2, np.ones(m + 1))[0] <= T)
    lines += ["", f"Highest degree with {T} products: {top} (one degree per product: {T}).", ""]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    s = generate_linsolve(num_batches=40, batch_size=32, dim=1000, shift_ratio=0.0,
                          dtype=torch.float64).view(-1, 1000)
    half = s.shape[0] // 2
    log_neumann = T * torch.log(1 - torch.abs(s[:, -1]) / torch.abs(s[:, 0]))
    kappa = s.max(1).values / s.min(1).values
    lines += ["## Chebyshev on step 1's test spectra",
              "",
              f"{s.shape[0]} spectra of dimension 1000 from the trainer's generator, in float64 (a fresh "
              f"draw: condition number median {kappa.median():.3g}); the first half is the trainer's "
              "selection half, the second the held-out half.",
              "",
              "| Chebyshev degree | Built by | Matrix products | Objective (selection / held-out) | "
              "Mean residual (selection / held-out) |",
              "|---|---|---|---|---|"]
    for deg, how, products in ((10, 'one degree per product (the trainer)', 10),
                               (25, 'Paterson-Stockmeyer', 8),
                               (36, 'Paterson-Stockmeyer', 10)):
        pa = chebyshev_iteration(s, deg) * s
        pa = pa / torch.max(torch.abs(pa), dim=1).values.unsqueeze(1)
        res = torch.max(torch.abs(1 - pa), dim=1).values
        obj = torch.log(res) / log_neumann
        lines.append(f"| {deg} | {how} | {products} | {obj[:half].mean():.1f} / {obj[half:].mean():.1f} | "
                     f"{res[:half].mean():.3f} / {res[half:].mean():.3f} |")
    lines += ["",
              "The measures are at the eigenvalue level, as in the trainer. On a dense matrix in floating "
              "point, a degree-36 polynomial evaluated this way may lose accuracy: not checked here.", ""]

    out = os.path.join(ROOT, 'phase1_logm', 'results', 'step1_chebyshev_ps.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"Written to {out}")


if __name__ == '__main__':
    main()
