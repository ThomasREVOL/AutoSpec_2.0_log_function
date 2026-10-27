#!/usr/bin/env python
"""Why Chebyshev fails on Contrast/hc_c1e6_m64 with a 200-step probe (worklist D90, follow-up).

D90: at contrast 1e6 with 64 inclusions, Chebyshev with a 200-step probe still has a residual of
2.3e-2 after 6,000 iterations, on all five right-hand sides, while with a 50-step probe it stops at
461 iterations and AutoSpec at 412. Suspected reason, the mechanism of T47 at its extreme: a probe
that finds the 64 isolated small eigenvalues (about 1e-9 of the largest) pulls the lower end of
Chebyshev's interval down to them, Chebyshev's interior minima sink with it, and the bulk of the
spectrum is left almost unpreconditioned.

What it prints, per probe length (50 and 200 steps, plain Lanczos) and probe seed (42 to 46: the
evaluation seeds the probe with the right-hand side's seed): the probe's smallest and largest Ritz
values, how many of its Ritz values sit among the 64 isolated eigenvalues, and, for Chebyshev of
degree 11 and for AutoSpec without L_struct, mu = lambda P(lambda) relative to its maximum, at the
smallest eigenvalue and at its lowest on the bulk (from the 65th eigenvalue to the largest), with
the iteration count F2's model predicts from that floor: 64 + 0.5 sqrt(1 / floor) ln(2 / 1e-10),
the 64 isolated eigenvalues removed at one iteration each.

The true small eigenvalues are read from the manifest of tools/make_contrast_test_set.py (computed
there by shift-invert, 70 of them), not recomputed: 64 nearly equal isolated eigenvalues make a
fresh ARPACK call for 20 of them very slow.

Usage, from the repository root (CPU, about a minute):
  python -u tools/check_contrast_failure.py > ~/autospec_project/d90_contrast_m64.txt
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe_robustness"))
import check_long_probe as c  # noqa: E402

PROB = "Contrast/hc_c1e6_m64"
M = 64
EPS = 1e-10


def floor_and_prediction(lam_grid, mu, n_bulk):
    top = np.max(np.abs(mu))
    floor = float(np.min(mu[-n_bulk:]) / top)
    pred = M + 0.5 * np.sqrt(1.0 / floor) * np.log(2.0 / EPS) if floor > 0 else float("inf")
    return float(mu[0] / top), floor, pred


def main():
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "0"
    os.environ["AUTOSPEC_PROBE_REORTH"] = "0"
    man = json.load(open(os.path.join(c.LOC, "Contrast", "manifest.json")))
    lam = np.array(next(e for e in man if e["name"] == PROB.split("/")[1])["smallest_scaled"])
    l1, lm, lb = float(lam[0]), float(lam[M - 1]), float(lam[M])
    ckpt = c.model_path("log_ratio_exp")
    print(f"model no L_struct: {ckpt.split('/checkpoints/randnla/')[-1] if ckpt else 'NOT FOUND'}")
    A = c.load_suitesparse(c.LOC, PROB, "cpu")
    B = c.Jacobi(A)
    print(f"{PROB}  n={A.shape[0]}  true eigenvalues: smallest {l1:.3e}, 64th {lm:.3e}, 65th {lb:.3e} "
          f"(the 64 isolated ones end {lb / lm:.0f} times below the bulk)")
    print("mu = lambda P(lambda) over its maximum; floor = its lowest value on the bulk; predicted = 64 + 0.5 sqrt(1/floor) ln(2e10)")
    for P in (50, 200):
        print(f"\n--- probe {P} steps")
        for seed in (42, 43, 44, 45, 46):
            pr = c.compute_spectral_probe(A, m=P, k=20, seed=seed, B=B)
            lo, hi = float(pr.theta_small[0]), float(pr.theta_large[0])
            found = int(np.sum(pr.theta_small.numpy() < np.sqrt(lm * lb)))
            bulk = np.unique(np.concatenate([np.geomspace(lb, hi, 20001), np.linspace(lb, hi, 20001)]))
            grid = np.concatenate([[l1], np.geomspace(l1, hi, 20000), bulk])
            Pc = c.on(c.Chebyshev, grid, degree=11, lambda_min=lo, lambda_max=hi, B=None)
            rows = [("Chebyshev 11",) + floor_and_prediction(grid, grid * Pc, bulk.size)]
            if ckpt:
                mi = c.build_model_input_from_probe(pr)
                r = c.infer_coefficients_from_model_input(mi, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                                          num_coeffs=None, model_device="cpu")
                cf = torch.tensor(np.asarray(r.coeffs, dtype=float), dtype=torch.float64)
                Pa = c.on(c.AutoSpec, grid / r.scaling_factor, coeffs=cf, B=None)
                rows.append(("AutoSpec",) + floor_and_prediction(grid, grid * Pa, bulk.size))
            print(f"  seed {seed}: Ritz [{lo:.3e}, {hi:.4f}] ({lo / l1:.2f} x the true smallest), "
                  f"{found} of its 20 smallest Ritz values among the 64 isolated eigenvalues")
            for lab, m1, fl, pred in rows:
                print(f"     {lab:13s} mu at the smallest {m1:9.2e}   floor on the bulk {fl:9.2e}   predicted {pred:9.0f}")


if __name__ == "__main__":
    main()
