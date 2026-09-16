#!/usr/bin/env python
"""Build a small SPD test matrix and write it as a SuiteSparse-style .mat.

The tracked laplacian.mat is an isotropic 2-D grid. This writes an anisotropic
one of the same size: same sparsity, very different spectral density, and much
worse conditioned. Anisotropy is not diagonal, so the first-level Jacobi scaling
does not remove it -- which is what makes it a real second test rather than a
rescaling of the first.

Usage:  python tools/make_test_matrix.py [epsilon] [grid]
"""
import sys

import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def main():
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 78

    I = sp.identity(n, format="csr")
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    A = (sp.kron(T, I) + eps * sp.kron(I, T)).tocsc()

    name = "laplacian_aniso_%g" % eps
    out = "src/evaluation/evaluation_matlab/test_matrices/%s.mat" % name

    prob = np.zeros((1, 1), dtype=[("A", "O"), ("name", "O")])
    prob[0, 0]["A"] = A
    prob[0, 0]["name"] = np.array([name])
    sio.savemat(out, {"Problem": prob})

    d = np.asarray(A.diagonal())
    Dinv = sp.diags(1.0 / d)
    ev = np.linalg.eigvalsh((Dinv @ A).toarray())
    print("%s  n=%d  nnz=%d" % (out, A.shape[0], A.nnz))
    print("after Jacobi scaling: lambda in [%.4e, %.4e]  kappa=%.3e"
          % (ev.min(), ev.max(), ev.max() / ev.min()))


if __name__ == "__main__":
    main()
