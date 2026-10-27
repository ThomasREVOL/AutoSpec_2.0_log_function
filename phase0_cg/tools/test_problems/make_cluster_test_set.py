#!/usr/bin/env python
"""Test problems whose own small eigenvalues are clustered (worklist T2, M2).

Why. Every SuiteSparse matrix used so far is either easy after Jacobi scaling
or hard for reasons the scaling removes, and none has a cluster of small
eigenvalues of its own (B17). So the question M2 was opened for -- does a
backbone that sees 20 + 20 eigenvalues instead of 5 + 5 handle a clustered
bottom of the spectrum better -- cannot be answered on them. These problems
supply it.

What. Diagonal SPD matrices. CG and the Lanczos probe on diag(lambda) with a
random right-hand side behave exactly as on Q diag(lambda) Q^T for any
orthogonal Q, so nothing is lost by keeping the matrix diagonal, and the
exact spectrum stays known for the analysis of the preconditioned
eigenvalues. Because Jacobi solves a diagonal matrix exactly, these problems
must be evaluated with B = identity (EVAL_B=identity), never with Jacobi.

The spectrum. A smooth bulk decaying from 1 to 1/kappa,
    lambda_i = exp(-ln(kappa) * (i / (n - 1))^eta),   i = 0 .. n-1,
then, as the training generator's cluster mode does
(src/utils/generate_eigenspectrum.py, _add_low_cluster), the m smallest
eigenvalues are multiplied by a profile that is 1 where they meet the bulk
and levels off at a floor 1/depth below it:
    f(j) = r + (1 - r) g(j),  g(j) = (1 - w)(1 + j)^(-p) + w exp(-j / tau),
with r = 1/depth and j counted from the bulk. The shape constants are fixed
at the middle of the training ranges (w = 0.5, p = 1, tau = 3) so that only
m and depth vary.

The grid. Training draws m from 10 to 30 and depth from 1 to 10. Each bulk
is paired with a control without a cluster, one cluster inside that range
(m = 20, depth 5) and three outside it, wider (m = 100), deeper (depth 30) or
both, so the in- and out-of-distribution cases can be told apart.

Output. One <location>/Synthetic/<name>.mat per problem, in the SuiteSparse
layout (Problem.A) that load_suitesparse reads directly, and a manifest.json
listing each problem's parameters and condition number. Evaluate with
--problem Synthetic/<name>.

Usage:
    python tools/make_cluster_test_set.py [--location data/SuiteSparse/ssget/mat] [--n 20000]
"""
import argparse
import json
import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

W, P, TAU = 0.5, 1.0, 3.0
ETA = 2.0
KAPPAS = {"k1e4": 1e4, "k1e5": 1e5}
CLUSTERS = {                     # name: (m, depth); None is the control
    "none": None,
    "m20_d5": (20, 5.0),         # inside the training range
    "m20_d30": (20, 30.0),       # deeper than training
    "m100_d5": (100, 5.0),       # wider than training
    "m100_d30": (100, 30.0),     # both
}


def spectrum(n, kappa, cluster):
    i = np.arange(n, dtype=np.float64)
    lam = np.exp(-np.log(kappa) * (i / (n - 1.0)) ** ETA)
    if cluster is not None:
        m, depth = cluster
        j = np.arange(m, dtype=np.float64)
        g = (1.0 - W) * (1.0 + j) ** (-P) + W * np.exp(-j / TAU)
        r = 1.0 / depth
        lam[-m:] = lam[-m:] * (r + (1.0 - r) * g)
    return np.sort(lam)[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--location", default="data/SuiteSparse/ssget/mat")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()

    out_dir = os.path.join(args.location, "Synthetic")
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for kname, kappa in KAPPAS.items():
        for cname, cluster in CLUSTERS.items():
            name = f"clu_{kname}_{cname}"
            lam = spectrum(args.n, kappa, cluster)
            A = sp.diags(lam, 0, shape=(args.n, args.n), format="csc")
            sio.savemat(os.path.join(out_dir, name + ".mat"),
                        {"Problem": {"A": A, "name": "Synthetic/" + name}},
                        do_compression=True)
            m, depth = cluster if cluster else (0, 1.0)
            manifest[name] = {"n": args.n, "kappa_bulk": kappa, "eta": ETA,
                              "cluster_m": m, "cluster_depth": depth,
                              "w": W, "p": P, "tau": TAU,
                              "kappa": float(lam[0] / lam[-1]),
                              "smallest_5": [float(x) for x in lam[-5:]]}
            print(f"{name:20s} kappa {lam[0] / lam[-1]:10.3e}  "
                  f"cluster m={m:3d} depth={depth:4.0f}")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {len(manifest)} problems to {out_dir}")


if __name__ == "__main__":
    main()
