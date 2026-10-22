#!/usr/bin/env python
"""Where the learned polynomial goes negative (worklist T44).

D86 (T15 of tools/quick_checks_batch1.py) found P slightly negative somewhere on a log grid from
1e-6 to 1.02 times the probe's largest Ritz value, for four models: the log form at 10 layers
(all five matrices, at most 0.2% of its maximum), omega(P) (all five, up to 2.75%), the model
without L_struct at 10 layers (thermal1 only) and the log form at 20 layers (thermal1). Whether
that matters depends on where:
  - below the matrix's smallest eigenvalue, or above its largest, there is no eigenvalue for P
    to act on, so the preconditioner stays positive definite: harmless;
  - inside the spectrum, P(A) would be indefinite on the eigenvalues there.
The probe brackets the spectrum from inside (its smallest Ritz value is above the true smallest
eigenvalue, its largest below the true largest), so a negative stretch between the two is the
case to look for.

What it prints, per matrix and model: every stretch of the same grid (20,000 log-spaced points
from 1e-6 to 1.02 times the larger of the probe's and the true largest eigenvalue) where P < 0,
its depth (the lowest P over the largest |P| on the grid), and where it lies against the true
extreme eigenvalues of D^-1/2 A D^-1/2 (shift-invert eigsh) and the probe's (200 steps,
seed 42, Jacobi, as the evaluation). Models, probe, network settings and polynomials are those
of tools/quick_checks_batch1.py, imported from it.

Usage, from the repository root (torch and scipy; CPU, about 15 minutes, mostly the
shift-invert factorisation of parabolic_fem):
  python -u tools/locate_negative_p.py > ~/autospec_project/t44_negative_p.txt
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quick_checks_batch1 as qc  # noqa: E402


def true_extremes(A):
    c = A.to("cpu")
    Asp = sp.csc_matrix((c.values().numpy(), c.row_indices().numpy(), c.ccol_indices().numpy()), shape=tuple(A.shape))
    d = 1.0 / np.sqrt(Asp.diagonal())
    T = (sp.diags(d) @ Asp @ sp.diags(d)).tocsc()
    lo = float(np.min(spla.eigsh(T, k=3, sigma=0.0, which="LM", return_eigenvectors=False)))
    hi = float(np.max(spla.eigsh(T, k=1, which="LA", return_eigenvectors=False)))
    return lo, hi


def negative_stretches(g, P):
    neg = P < 0
    out, i = [], 0
    while i < len(g):
        if neg[i]:
            j = i
            while j + 1 < len(g) and neg[j + 1]:
                j += 1
            out.append((g[i], g[j], float(P[i:j + 1].min())))
            i = j + 1
        else:
            i += 1
    return out


def verdict(a, b, lo, hi, plo, phi):
    if b < lo:
        return "below the smallest eigenvalue: harmless"
    if a > hi:
        return "above the largest eigenvalue: harmless"
    side = "inside the probe's interval" if (a >= plo and b <= phi) else \
           "between the true smallest eigenvalue and the probe's" if b < plo else \
           "between the probe's largest and the true largest" if a > phi else "across a probe end"
    return f"INSIDE THE SPECTRUM ({side}): indefinite there"


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print("models")
    M = qc.models()
    for prob in qc.MATRICES:
        A, B = qc.load(prob)
        pr = qc.compute_spectral_probe(A, m=200, k=20, seed=42, B=B)
        mi = qc.build_model_input_from_probe(pr)
        plo, phi = float(pr.theta_small[0]), float(pr.theta_large[0])
        lo, hi = true_extremes(A)
        top = 1.02 * max(phi, hi)
        g = np.geomspace(1e-6 * top, top, 20000)
        print(f"\n== {prob}  n={A.shape[0]}   true eigenvalues [{lo:.3e}, {hi:.4f}]   probe Ritz values [{plo:.3e}, {phi:.4f}]")
        for lab, layers, ckpt in M:
            co, s = qc.infer(mi, ckpt)
            P = qc.P_autospec(g, co, s)
            big = np.max(np.abs(P))
            st = negative_stretches(g, P)
            if not st:
                print(f"   {lab:28s} positive on the whole grid (min P / max |P| = {P.min() / big:.2e})")
                continue
            for a, b, m in st:
                print(f"   {lab:28s} P < 0 on [{a:.3e}, {b:.3e}]  depth {m / big:.2e}   {verdict(a, b, lo, hi, plo, phi)}")


if __name__ == "__main__":
    main()
