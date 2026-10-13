#!/usr/bin/env python
"""shipsec5 (worklist N6): does the diagonal shift in Oleg's MATLAB demo explain the paper's lower iteration count?
Run from the repository root: python tools/check_shipsec5_shift.py"""
# Oleg's demo (autospec_simple_demo.m, makeSymmetricPositiveDefinite, lines 141-148) solves
#   A + 1e-12 * norm(A,1) * I   instead of A.  Same test as ship_cg_check.py, on that matrix.
import glob, time, numpy as np, scipy.io as sio, scipy.sparse as sp, scipy.sparse.linalg as sla
for name in ("shipsec5", "thermal1", "parabolic_fem"):
    f = glob.glob(f"data/SuiteSparse/**/{name}.mat", recursive=True)
    if not f: print(name, "not found"); continue
    A = sp.csr_matrix(sio.loadmat(f[0])["Problem"]["A"][0][0]); n = A.shape[0]; d = A.diagonal()
    shift = 1e-12 * sla.norm(A, 1)
    print(f"{name:14s} norm1 {sla.norm(A,1):.3e}  shift {shift:.3e}  diag min {d.min():.3e}  "
          f"diag entries below the shift: {(d < shift).sum()} of {n}")
    if name != "shipsec5": continue
    As = (A + shift * sp.identity(n, format="csr")).tocsr(); ds = As.diagonal()
    b = np.random.default_rng(42).standard_normal(n); b /= np.linalg.norm(b)
    x = np.zeros(n); r = b.copy(); z = r / ds; p = z.copy(); rz = r @ z; h = [1.0]; t = time.time()
    for _ in range(8000):
        Ap = As @ p; a = rz / (p @ Ap); x += a * p; r -= a * Ap
        h.append(np.linalg.norm(b - As @ x))
        if h[-1] <= 1e-10: break
        z = r / ds; rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
    h = np.array(h); first = lambda v: int(np.argmax(h <= v)) if (h <= v).any() else None
    print(f"shifted shipsec5, Jacobi CG: to 1e-6 {first(1e-6)}  to 1e-8 {first(1e-8)}  to 1e-9 {first(1e-9)}  "
          f"to 1e-10 {first(1e-10)}  min {h.min():.2e}  ({time.time()-t:.0f}s)")
    print("unshifted, for reference:     to 1e-6 4352  to 1e-8 5045  to 1e-9 5408  to 1e-10 None   paper 4528 to 1e-10")
