#!/usr/bin/env python
"""Test matrices whose difficulty survives Jacobi scaling: high-contrast diffusion (worklist T5).

Why. Every SuiteSparse matrix used so far is either easy after Jacobi scaling or hard for
reasons the scaling removes, and the clustered test problems are diagonal. A diffusion problem
-div(k grad u) = f whose coefficient jumps between regions is hard for a reason that is not on
the diagonal: each region of high conductivity k surrounded by low conductivity contributes one
small eigenvalue of the Jacobi-scaled operator, of order 1/contrast, standing apart from the
rest of the spectrum. So the number of inclusions sets the size of a cluster of small
eigenvalues of the matrix's own, and the contrast sets its depth: the real-matrix version of the
question the clustered diagonal problems asked (does a structural term pay where the test
problem has a cluster of its own?).

What. A 5-point finite-difference discretisation on an N x N grid of interior nodes with
Dirichlet boundary conditions, face coefficients the harmonic mean of the two nodal values. The
background has k = 1; m square inclusions of side 8 nodes, on a regular sqrt(m) x sqrt(m)
layout well inside the domain, have k = contrast. m = 0 (the plain Laplacian, the control), 4,
16 and 64; contrast 1e3 and 1e6. For each matrix the smallest eigenvalues of the Jacobi-scaled
matrix D^(-1/2) A D^(-1/2) are computed (shift-invert) and written to the manifest, with the gap
between the m-th and the (m+1)-th, so the cluster can be checked before anything is run.

Output. <location>/Contrast/<name>.mat in the SuiteSparse layout (Problem.A), read by the
evaluation as Contrast/<name>; evaluate with Jacobi (EVAL_B=jacobi, the default). manifest.json.

Usage:
    python tools/make_contrast_test_set.py [--location data/SuiteSparse/ssget/mat] [--N 256]
"""
import argparse
import json
import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIDE = 8
MS = (4, 16, 64)
CONTRASTS = {"c1e3": 1e3, "c1e6": 1e6}


def coefficient(N, m, contrast):
    k = np.ones((N, N))
    if m:
        r = int(round(np.sqrt(m)))
        assert r * r == m
        centres = ((np.arange(r) + 0.5) * N / r).astype(int)
        for ci in centres:
            for cj in centres:
                k[ci - SIDE // 2:ci + SIDE // 2, cj - SIDE // 2:cj + SIDE // 2] = contrast
    return k


def assemble(k):
    """5-point FD of -div(k grad u), Dirichlet, harmonic-mean face coefficients, unit spacing."""
    N = k.shape[0]
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    diag = np.zeros((N, N))
    for di, dj in ((1, 0), (0, 1)):
        a = k[: N - di, : N - dj]
        b = k[di:, dj:]
        kf = 2.0 * a * b / (a + b)
        i0 = idx[: N - di, : N - dj].ravel()
        i1 = idx[di:, dj:].ravel()
        rows += [i0, i1]; cols += [i1, i0]; vals += [-kf.ravel(), -kf.ravel()]
        diag[: N - di, : N - dj] += kf
        diag[di:, dj:] += kf
    # faces to the Dirichlet boundary, with the node's own coefficient
    diag[0, :] += k[0, :]; diag[-1, :] += k[-1, :]; diag[:, 0] += k[:, 0]; diag[:, -1] += k[:, -1]
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N))
    A.sum_duplicates()
    return A


def smallest_scaled(A, count):
    d = 1.0 / np.sqrt(A.diagonal())
    S = sp.diags(d) @ A @ sp.diags(d)
    lam = spla.eigsh(S.tocsc(), k=count, sigma=0.0, which="LM", return_eigenvectors=False)
    return np.sort(lam)


def write(out_dir, name, A):
    prob = np.zeros((1, 1), dtype=[("A", "O"), ("name", "O")])
    prob[0, 0]["A"] = A
    prob[0, 0]["name"] = np.array([name])
    sio.savemat(os.path.join(out_dir, name + ".mat"), {"Problem": prob})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--location", default="data/SuiteSparse/ssget/mat")
    ap.add_argument("--N", type=int, default=256)
    args = ap.parse_args()
    out_dir = os.path.join(args.location, "Contrast")
    os.makedirs(out_dir, exist_ok=True)
    cases = [("hc_m0", 0, 1.0)] + [(f"hc_{ct}_m{m}", m, c) for ct, c in CONTRASTS.items() for m in MS]
    manifest = []
    for name, m, c in cases:
        A = assemble(coefficient(args.N, m, c))
        write(out_dir, name, A)
        lam = smallest_scaled(A, m + 6)
        gap = float(lam[m] / lam[m - 1]) if m else None
        manifest.append(dict(name=name, n=int(A.shape[0]), inclusions=m, contrast=c,
                             smallest_scaled=[float(x) for x in lam], gap_after_m=gap))
        print(f"{name:14s} n={A.shape[0]}  smallest scaled eigenvalues {lam[0]:.2e} .. {lam[-1]:.2e}"
              + (f"  | lambda_(m+1)/lambda_m = {gap:.1f}" if m else ""), flush=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"{len(manifest)} matrices in {out_dir}")


if __name__ == "__main__":
    main()
