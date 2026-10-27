#!/usr/bin/env python
"""Test spectra with decay shapes inside and outside the training family (worklist T6).

Why. Oleg: training on clusters gives no guarantee of generalisation to other decays.
Michael: report it as in-distribution against out-of-distribution, and measure how far a test
spectrum is from training by the generator's own parameters, which images or text cannot do.

The training family (src/utils/generate_eigenspectrum.py, make_spectrum) decays as
    log lambda_i = -ln(kappa) * (i / (n - 1))^eta,   eta drawn from [2, 4],
times a mild blend and jitter. So eta is the axis: this writes the same bulk at
eta = 0.5, 1, 1.5 (outside, decaying fast from the top, a long flat tail), 2, 3, 4 (inside;
2 is a Gaussian decay in the index, which is Oleg's case), 6, 8 (outside, flat then a sharp drop
at the bottom), and polynomial decays lambda_i = (1 + c i)^(-p), p = 1, 2, a different shape
altogether, each at kappa = 1e4 and 1e5. distance_eta = |ln(eta / clip(eta, 2, 4))|, 0 inside.

Diagonal SPD matrices, as for the clustered problems (CG and the probe behave the same on any
rotation, the spectrum stays known); evaluate with B = identity (EVAL_B=identity), since
Jacobi solves a diagonal matrix exactly. One <location>/Decay/<name>.mat per problem, read by
the evaluation as Decay/<name>, and a manifest.json.

Usage:
    python tools/make_decay_test_set.py [--location data/SuiteSparse/ssget/mat] [--n 20000]
"""
import argparse
import json
import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

ETAS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
POLYS = (1.0, 2.0)
KAPPAS = {"k1e4": 1e4, "k1e5": 1e5}


def eta_spectrum(n, kappa, eta):
    i = np.arange(n, dtype=np.float64)
    return np.exp(-np.log(kappa) * (i / (n - 1.0)) ** eta)


def poly_spectrum(n, kappa, p):
    i = np.arange(n, dtype=np.float64)
    c = (kappa ** (1.0 / p) - 1.0) / (n - 1.0)        # so that lambda_max / lambda_min = kappa
    return (1.0 + c * i) ** (-p)


def write(out_dir, name, lam):
    A = sp.diags(np.sort(lam)[::-1], 0, format="csc")
    prob = np.zeros((1, 1), dtype=[("A", "O"), ("name", "O")])
    prob[0, 0]["A"] = A
    prob[0, 0]["name"] = np.array([name])
    sio.savemat(os.path.join(out_dir, name + ".mat"), {"Problem": prob})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--location", default="data/SuiteSparse/ssget/mat")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    out_dir = os.path.join(args.location, "Decay")
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for ktag, kappa in KAPPAS.items():
        for eta in ETAS:
            name = f"dec_{ktag}_eta{eta:g}"
            lam = eta_spectrum(args.n, kappa, eta)
            write(out_dir, name, lam)
            d = abs(np.log(eta / min(max(eta, 2.0), 4.0)))
            manifest.append(dict(name=name, shape="eta", eta=eta, kappa=float(lam.max() / lam.min()),
                                 in_training_family=bool(2.0 <= eta <= 4.0), distance_eta=round(float(d), 4)))
        for p in POLYS:
            name = f"dec_{ktag}_poly{p:g}"
            lam = poly_spectrum(args.n, kappa, p)
            write(out_dir, name, lam)
            manifest.append(dict(name=name, shape="polynomial", p=p, kappa=float(lam.max() / lam.min()),
                                 in_training_family=False, distance_eta=None))
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    for m in manifest:
        print(f"{m['name']:22s} kappa {m['kappa']:.3g}  {'inside' if m['in_training_family'] else 'outside'}")
    print(f"{len(manifest)} problems in {out_dir}")


if __name__ == "__main__":
    main()
