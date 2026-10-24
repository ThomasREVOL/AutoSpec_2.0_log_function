#!/usr/bin/env python
"""Classical polynomials given the probe's information, against AutoSpec (worklist T25 and T26).

T25. A reviewer of the published paper asked whether the network does more than amortise a small
fitting problem: given the same eigenvalue estimates, fit the degree-11 polynomial directly. Zihang's
per-instance fitting code (src/per_instance_polynomial_fitting, copied from main) fits lambda P(lambda)
to 1 on the probe's 20 largest and 20 smallest Ritz values plus 64 nodes spread between them, by least
squares or by minimax; his evaluation deploys the result with precond/FittedPolynomial.py. This tool
deploys it the same way, inside our evaluation's settings, next to Chebyshev and our models.

T26. F2 says AutoSpec wins because it reads 80 numbers about the spectrum where Chebyshev reads two.
The classical construction that uses the probe's information is a fit weighted by how many eigenvalues
the probe finds in each part of the spectrum: all the Ritz values of the probe's tridiagonal matrix,
each weighted by the square of the first component of its eigenvector (the Gauss quadrature weights,
the same estimate the deflation model of D87 uses). If that fit recovers most of AutoSpec's lead, the
lead is the information; if not, the network adds something beyond it.

Per matrix and right-hand side (b_randn, seeds 42 to 46; the 200-step probe seeded with the same seed,
as in the evaluation), with Jacobi as B, degree 11 throughout:
  fit LS         Zihang's direct least squares, shifted-Chebyshev basis, his default nodes and scale 1.5
  fit minimax    his direct minimax (linear program), same nodes
  fit weighted   the density-weighted least squares above, same basis and scale (T26)
  Chebyshev 11   on the probe's interval
  AutoSpec       the paper's checkpoint, and our models without L_struct, with the log form and with omega(P)
each solved with the evaluation's own CG wrapper (no restart) to a true relative residual of 1e-10.
Work W against Chebyshev charges each method its matrix-vector products per CG iteration (12 for the
fits and AutoSpec, 11 for Chebyshev). "Lead recovered" is (1 - W_fit) / (1 - W_AutoSpec), the share of
the no-L_struct model's lead over Chebyshev that a fit reproduces. Fits whose P is not positive on the
fitting interval are flagged, since PCG then runs with an indefinite preconditioner.

Usage, from the repository root (torch; CPU, about 1 to 2 hours on the default six matrices):
  python -u tools/compare_fitted_polynomials.py > ~/autospec_project/t25_t26.txt
  python -u tools/compare_fitted_polynomials.py --matrices Local/laplacian UTEP/Dubcova2 --seeds 42 43
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.linalg as sla
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quick_checks_batch1 as qc  # noqa: E402  (models, probe, inference; puts src/ on the path)
from per_instance_polynomial_fitting import (  # noqa: E402
    build_spectral_support, evaluate_direct_polynomial, fit_direct_least_squares, fit_direct_minimax)
from per_instance_polynomial_fitting.fitting import _direct_design  # noqa: E402
from evaluation.evaluation_python.precond.FittedPolynomial import FittedPolynomial  # noqa: E402
from evaluation.evaluation_python import run_suitesparse_evaluation as ev  # noqa: E402

MATRICES = ["Local/laplacian", "UTEP/Dubcova2", "AMD/G2_circuit", "Schmid/thermal1",
            "Oleg/thermal_cookie", "Wissgott/parabolic_fem"]
DEGREE = 11
TOL = 1e-10
MODELS = [("AutoSpec, paper's checkpoint", None), ("AutoSpec, no L_struct", "log_ratio_exp"),
          ("AutoSpec, log form", "log_ratio_exp_logcond_8"), ("AutoSpec, omega(P)", "log_ratio_exp_omegap_24")]
COST = 12          # per CG iteration for the fits and AutoSpec; Chebyshev 11
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def weighted_fit(pr, support):
    """Least squares of lambda P(lambda) - 1 over every Ritz value of the probe, weighted by its Gauss
    quadrature weight (how much of the spectrum the probe puts there), in Zihang's basis and scale."""
    alpha = pr.alpha.detach().cpu().numpy().astype(np.float64)
    beta = pr.beta.detach().cpu().numpy().astype(np.float64)[:alpha.size - 1]
    theta, S = sla.eigh_tridiagonal(alpha, beta)
    w = S[0] ** 2
    keep = theta > 0
    nodes = np.clip(theta[keep] / support.scaling_factor, support.basis_lower, support.basis_upper)
    w = w[keep] / w[keep].sum()
    design, _ = _direct_design(nodes, DEGREE, support.basis_lower, support.basis_upper, basis="shifted_chebyshev")
    sw = np.sqrt(w)
    coef = sla.lstsq(design * sw[:, None], sw, lapack_driver="gelsd")[0]
    return coef


def positive_on(support, coef):
    P = evaluate_direct_polynomial(support.dense_grid_normalized, coef, basis_lower=support.basis_lower,
                                   basis_upper=support.basis_upper, basis="shifted_chebyshev")
    return bool(np.min(P) > 0)


def pcg(S, b, M):
    Ms = ev.preconditioner_to_linear_operator(M, S, b.dtype)
    _, _, _, hist, _ = ev.run_scipy_cg(S, b, max_iters=6000, timeout=None, rtol=1e-12, M=Ms, cg_restart=None)
    return ev.first_iters_below_rel_res(hist, TOL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrices", nargs="+", default=MATRICES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--probe", type=int, default=200)
    ap.add_argument("--json", default=os.path.expanduser("~/autospec_project/t25_t26.json"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.environ["AUTOSPEC_PROBE_REORTH"] = "0"

    models = []
    for lab, loss in MODELS:
        p = os.path.join(qc.ROOT, "checkpoints", "linsolve_model_10_layer_paper.pth") if loss is None else qc.find(10, loss)
        print(f"  {lab:30s} {'NOT FOUND' if not p or not os.path.exists(p) else p.split('/checkpoints/')[-1][:120]}")
        if p and os.path.exists(p):
            models.append((lab, p))
    labels = ["fit LS", "fit minimax", "fit weighted", "Chebyshev 11"] + [lab for lab, _ in models]

    out = {}
    for prob in a.matrices:
        A, _ = qc.load(prob)
        A = A.to(DEVICE)                          # on the GPU when there is one, as in the evaluation
        Bj = qc.Jacobi(A)
        n = A.shape[0]
        print(f"\n=================== {prob}  n={n}  probe {a.probe}", flush=True)
        rows = {lab: [] for lab in labels}
        notes = {lab: [] for lab in labels}
        for seed in a.seeds:
            pr = qc.compute_spectral_probe(A, m=a.probe, k=20, seed=seed, B=Bj)
            mi = qc.build_model_input_from_probe(pr)
            torch.manual_seed(seed)                      # as set_global_seed, then gen_b_randn, normalised
            b = torch.normal(0, 1, size=(n,), dtype=torch.float64)
            b = b / torch.linalg.norm(b)

            support = build_spectral_support(pr.theta_large.cpu().numpy(), pr.res_large.cpu().numpy(),
                                             pr.theta_small.cpu().numpy(), pr.res_small.cpu().numpy())
            S_fit = A * (1.0 / support.scaling_factor)
            fits = {"fit LS": fit_direct_least_squares(support, DEGREE).coefficients,
                    "fit minimax": fit_direct_minimax(support, DEGREE).coefficients,
                    "fit weighted": weighted_fit(pr, support)}
            for lab, coef in fits.items():
                M = FittedPolynomial(S_fit, coef, basis_lower=support.basis_lower, basis_upper=support.basis_upper,
                                     B=Bj, basis="shifted_chebyshev")
                rows[lab].append(pcg(S_fit, b, M))
                if not positive_on(support, coef):
                    notes[lab].append(seed)
            Mc = qc.Chebyshev(A, degree=DEGREE, lambda_min=float(pr.theta_small[0]), lambda_max=float(pr.theta_large[0]), B=Bj)
            rows["Chebyshev 11"].append(pcg(A, b, Mc))
            for lab, p in models:
                co, s = qc.infer(mi, p)
                S_a = A * (1.0 / s)
                rows[lab].append(pcg(S_a, b, qc.AutoSpec(S_a, co, B=Bj)))
            print(f"   seed {seed}: " + ", ".join(f"{lab} {rows[lab][-1]}" for lab in labels), flush=True)

        def W(lab):
            cost = 11 if lab == "Chebyshev 11" else COST
            pairs = [(x, c) for x, c in zip(rows[lab], rows["Chebyshev 11"]) if x is not None and c is not None]
            return np.mean([cost * x / (11 * c) for x, c in pairs]) if pairs else float("nan")
        w_auto = W("AutoSpec, no L_struct") if "AutoSpec, no L_struct" in rows else float("nan")
        print(f"   {'':30s} {'iterations to 1e-10':26s} {'W':>6s}  {'lead recovered':>14s}")
        for lab in labels:
            v = [x for x in rows[lab] if x is not None]
            it = f"{np.mean(v):7.1f} [{min(v):4d}, {max(v):4d}] {len(v)}/{len(rows[lab])}" if v else f"   none            0/{len(rows[lab])}"
            rec = (1 - W(lab)) / (1 - w_auto) if lab.startswith("fit") and np.isfinite(w_auto) and w_auto < 1 else float("nan")
            flag = f"   P not positive for seeds {notes[lab]}" if notes[lab] else ""
            print(f"   {lab:30s} {it:26s} {W(lab):6.3f}  {rec:14.2f}{flag}" if np.isfinite(rec) else
                  f"   {lab:30s} {it:26s} {W(lab):6.3f}  {'':>14s}{flag}")
        out[prob] = {lab: {"iterations": rows[lab], "W": W(lab), "P_not_positive_seeds": notes[lab]} for lab in labels}
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    print(f"\nsaved {a.json}")


if __name__ == "__main__":
    main()
