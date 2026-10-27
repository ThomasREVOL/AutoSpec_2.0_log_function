#!/usr/bin/env python
"""Chebyshev given the probe's information, the way CG's cost depends on it (worklist T26, second
construction).

F2 says AutoSpec beats Chebyshev because it reads 80 numbers about the spectrum where Chebyshev reads
two, and leaves a few isolated small eigenvalues for CG to remove where Chebyshev leaves a band.
T26's first construction, a least-squares fit weighted by the probe's density (the Gauss quadrature
weights), was worse than the plain fit on all six matrices: it spends the polynomial where most
eigenvalues are, while CG's count is set by the small preconditioned eigenvalues.

This construction uses the same information for what CG needs. Chebyshev 11 on [a, theta_max], with
a chosen per instance, before any solve, from the probe alone: the probe's tridiagonal matrix gives
every Ritz value theta_i and its Gauss weight w_i, so n w_i estimates how many eigenvalues lie near
theta_i. For each candidate a (theta_min and 80 values up to theta_max / 20), the preconditioned
values mu_i = theta_i P_a(theta_i) are scored with the deflation model of D87, the number of
deflated eigenvalues left free:
    k(a) = min over j of [ (estimated eigenvalues with mu below mu_j) + 0.5 sqrt(mu_max / mu_j) ln(2/eps) ]
and the a with the lowest k(a) is used. a = theta_min is the usual Chebyshev, so the rule can only
raise the interval where the probe says it pays. It differs from tuning theta (F6): nothing is chosen
by looking at solves. Any odd-degree Chebyshev residual polynomial keeps lambda P(lambda) positive for
every lambda > 0, so PCG stays valid whatever a is.

Per matrix and right-hand side (b_randn, seeds 42 to 46, the 200-step probe seeded with the same
seed, Jacobi as B, as in T25):
  Chebyshev 11           on the probe's interval, the baseline
  Chebyshev 11, raised   on [a, theta_max], a chosen by the rule above
  sweep                  a = f theta_min for f = 3, 10, 30, 100, 300, 1000 (while a < theta_max / 20);
                         "sweep best" is the best of these and f = 1 in hindsight, per right-hand side,
                         which says whether the rule or the family limits
  AutoSpec, no L_struct  the reference lead
PCG to a true relative residual of 1e-10 with the evaluation's CG wrapper; W against Chebyshev 11
(12 matrix-vector products per iteration for AutoSpec, 11 for every Chebyshev); "lead recovered" is
(1 - W_raised) / (1 - W_AutoSpec). Least-squares fits are in T25's output, same seeds and settings.

Usage, from the repository root (GPU when there is one, as the evaluation; about an hour):
  python -u tools/compare_raised_chebyshev.py > ~/autospec_project/t26_raised.txt
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import scipy.linalg as sla
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quick_checks_batch1 as qc  # noqa: E402  (models, probe, inference; puts src/ on the path)
from compare_fitted_polynomials import MATRICES, pcg  # noqa: E402

DEGREE = 11
TOL = 1e-10
LN = math.log(2.0 / TOL)
SWEEP = (3, 10, 30, 100, 300, 1000)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def ritz(pr):
    """Every Ritz value of the probe's tridiagonal matrix and its Gauss quadrature weight."""
    alpha = pr.alpha.detach().cpu().numpy().astype(np.float64)
    beta = pr.beta.detach().cpu().numpy().astype(np.float64)[:alpha.size - 1]
    theta, S = sla.eigh_tridiagonal(alpha, beta)
    w = S[0] ** 2
    keep = theta > 0
    return theta[keep], w[keep] / w[keep].sum()


def mu_cheb(x, a, hi):
    return x * qc.on_grid(qc.Chebyshev, torch.from_numpy(np.ascontiguousarray(x)), degree=DEGREE,
                          lambda_min=float(a), lambda_max=float(hi), B=None)


def predicted(mu, count):
    o = np.argsort(mu)
    mu, count = mu[o], count[o]
    below = np.concatenate([[0.0], np.cumsum(count)[:-1]])
    k = below + 0.5 * np.sqrt(mu.max() / np.maximum(mu, 1e-300)) * LN
    j = int(np.argmin(k))
    return float(k[j]), float(below[j])


def choose(theta, w, n, lo, hi):
    best = None
    for a in np.unique(np.concatenate([[lo], np.geomspace(lo, hi / 20, 80)])):
        k, m = predicted(mu_cheb(theta, a, hi), n * w)
        if best is None or k < best[0]:
            best = (k, float(a), m)
    return best


def check_closed_form():
    """The class against the closed form of the degree-11 Chebyshev residual polynomial."""
    x = np.geomspace(1e-6, 1.2, 400)
    a, b = 3e-4, 0.98
    T = lambda y: np.polynomial.chebyshev.chebval(y, [0] * DEGREE + [1])
    ref = 1 - T((b + a - 2 * x) / (b - a)) / T((b + a) / (b - a))
    err = float(np.max(np.abs(mu_cheb(x, a, b) - ref)))
    print(f"Chebyshev class against the closed form, residual degree {DEGREE}: max difference {err:.1e}"
          f"{'' if err < 1e-8 else '   MISMATCH: the rule would score a different polynomial'}; "
          f"lowest lambda P(lambda) on (0, 1.2]: {mu_cheb(x, a, b).min():.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrices", nargs="+", default=MATRICES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--probe", type=int, default=200)
    ap.add_argument("--json", default=os.path.expanduser("~/autospec_project/t26_raised.json"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.environ["AUTOSPEC_PROBE_REORTH"] = "0"
    check_closed_form()
    ckpt = qc.find(10, "log_ratio_exp")
    assert ckpt, "model without L_struct not found"
    print(f"AutoSpec, no L_struct: {ckpt.split('/checkpoints/')[-1][:120]}")

    out = {}
    for prob in a.matrices:
        A, _ = qc.load(prob)
        A = A.to(DEVICE)
        Bj = qc.Jacobi(A)
        n = A.shape[0]
        print(f"\n=================== {prob}  n={n}  probe {a.probe}", flush=True)
        rows = {k: [] for k in ("Chebyshev 11", "Chebyshev 11, raised", "sweep best", "AutoSpec, no L_struct")}
        info = []
        for seed in a.seeds:
            pr = qc.compute_spectral_probe(A, m=a.probe, k=20, seed=seed, B=Bj)
            mi = qc.build_model_input_from_probe(pr)
            torch.manual_seed(seed)                      # as set_global_seed, then gen_b_randn, normalised
            b = torch.normal(0, 1, size=(n,), dtype=torch.float64)
            b = b / torch.linalg.norm(b)
            theta, w = ritz(pr)
            lo, hi = float(pr.theta_small[0]), float(pr.theta_large[0])
            k_pred, a_star, m_pred = choose(theta, w, n, lo, hi)
            cheb = lambda lmin: pcg(A, b, qc.Chebyshev(A, degree=DEGREE, lambda_min=lmin, lambda_max=hi, B=Bj))
            base, raised = cheb(lo), cheb(a_star)
            sweep = {f: cheb(lo * f) for f in SWEEP if lo * f < hi / 20}
            co, s = qc.infer(mi, ckpt)
            S_a = A * (1.0 / s)
            auto = pcg(S_a, b, qc.AutoSpec(S_a, co, B=Bj))
            done = {f: x for f, x in [(1, base)] + list(sweep.items()) if x is not None}
            f_best = min(done, key=done.get) if done else None
            for k, v in (("Chebyshev 11", base), ("Chebyshev 11, raised", raised),
                         ("sweep best", done[f_best] if f_best else None), ("AutoSpec, no L_struct", auto)):
                rows[k].append(v)
            info.append({"seed": seed, "theta_min": lo, "theta_max": hi, "a": a_star, "a_over_theta_min": a_star / lo,
                         "predicted": k_pred, "deflated_predicted": m_pred, "sweep": sweep, "sweep_best_f": f_best})
            print(f"   seed {seed}: Chebyshev {base}, raised {raised} (a = {a_star / lo:.1f} theta_min, predicted {k_pred:.0f} "
                  f"with {m_pred:.1f} deflated), sweep " + ", ".join(f"{f}: {x}" for f, x in sweep.items())
                  + f", AutoSpec {auto}", flush=True)

        def W(lab):
            cost = 12 if lab.startswith("AutoSpec") else 11
            pairs = [(x, c) for x, c in zip(rows[lab], rows["Chebyshev 11"]) if x is not None and c is not None]
            return float(np.mean([cost * x / (11 * c) for x, c in pairs])) if pairs else float("nan")
        w_auto = W("AutoSpec, no L_struct")
        print(f"   {'':24s} {'iterations to 1e-10':26s} {'W':>6s}  {'lead recovered':>14s}")
        for lab in rows:
            v = [x for x in rows[lab] if x is not None]
            it = f"{np.mean(v):7.1f} [{min(v):4d}, {max(v):4d}] {len(v)}/{len(rows[lab])}" if v else f"   none            0/{len(rows[lab])}"
            rec = (1 - W(lab)) / (1 - w_auto) if lab.startswith(("Chebyshev 11,", "sweep")) and w_auto < 1 else float("nan")
            print(f"   {lab:24s} {it:26s} {W(lab):6.3f}  " + (f"{rec:14.2f}" if np.isfinite(rec) else ""))
        out[prob] = {"rows": rows, "W": {lab: W(lab) for lab in rows}, "per_seed": info}
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    print(f"\nsaved {a.json}")


if __name__ == "__main__":
    main()
