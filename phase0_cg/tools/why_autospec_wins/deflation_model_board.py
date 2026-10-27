#!/usr/bin/env python
"""Does F2's deflation model predict the whole board, or only the Laplacian? (worklist T18)

F2's model turns a preconditioned spectrum into an iteration count without a solve. Sort the
preconditioned eigenvalues mu_1 <= mu_2 <= ... <= mu_max, remove the m smallest at one iteration
each, apply CG's band rate to what is left, and keep the best m:

    k(m) = m + 0.5 * sqrt(mu_max / mu_(m+1)) * ln(2 / eps),    predicted = min over m.

On the Laplacian it predicts 30 iterations for AutoSpec and 55 for Chebyshev where the solves
need 27.8 and 54.0. It has been checked only there, because it needs the whole spectrum. This
tool needs none: it estimates each matrix's spectral density by stochastic Lanczos quadrature
(SLQ), a few thousand matrix-vector products, and applies the model to it.

How. T = D^(-1/2) A D^(-1/2), the operator CG sees with Jacobi as the first level. For each of
--vectors random start vectors, --steps Lanczos steps on T with full reorthogonalisation; the
eigenvalues theta_j of each tridiagonal matrix are quadrature nodes and n * (first eigenvector
component)^2 / vectors their weights, i.e. how many of T's eigenvalues each node stands for.
Converged extreme Ritz values are exact eigenvalues, so isolated outliers at the ends come out
as single nodes with weight about 1; the bulk is resolved as a density. Each method's
polynomial P, built exactly as the evaluation builds it (the same probe, network, scale and
Chebyshev degree), is evaluated at the nodes; mu = theta P(theta), and the model's minimum is
taken over the nodes in order of mu, each node's count being the weight of the nodes below it.

The models, settings and measured counts come from an existing sweep (--tags, a regular
expression on the sweep tag, and --probe): the checkpoint, scale, input convention and degrees
are read from its summary files, so the prediction is for exactly the solves that were run. The
prediction is made for each right-hand-side seed's probe and averaged, as the measurement is.
The Laplacian is also done with its exact spectrum, to check the density estimate itself.

Output: per matrix, the predicted and measured iterations of both methods and the work ratios
W = (D + 2) N_AutoSpec / (d N_Chebyshev); then the rank correlation of predicted against
measured W across the matrices, which is the question.

Usage, from the repository root (torch; a GPU makes the large matrices quick):
  python tools/deflation_model_board.py --tags '^T2NTM1_(S|L|C)$' --probe 200
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase0_cg", "tools", "probe_robustness"))
from evaluation.evaluation_python.autospec.compute_spectral_probe import lanczos_extremal_ritz  # noqa: E402
from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    build_model_input_from_probe, compute_spectral_probe, infer_coefficients_from_model_input)
from evaluation.evaluation_python.precond.Jacobi import Jacobi  # noqa: E402
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402
from evaluation.evaluation_python.precond.Chebyshev import Chebyshev  # noqa: E402
from evaluation.evaluation_python.utils import load_suitesparse  # noqa: E402
from summarize_sweeps import load as load_runs  # noqa: E402

LOC = os.path.join(ROOT, "data", "SuiteSparse", "ssget", "mat")
EPS = 1e-10


def diag_op(values, device):
    n = values.numel()
    return torch.sparse_csc_tensor(torch.arange(n + 1, device=device), torch.arange(n, device=device),
                                   values.to(torch.float64), size=(n, n), dtype=torch.float64, device=device)


def on_nodes(cls, x, device, **kw):
    x = torch.as_tensor(x, dtype=torch.float64, device=device)
    return cls(diag_op(x, device), **kw).apply(torch.ones(x.numel(), dtype=torch.float64, device=device)).cpu().numpy()


def predicted(theta, w, P):
    """F2's model on a weighted spectrum: nodes theta with counts w, polynomial values P."""
    mu = theta * P
    mu = mu / np.max(np.abs(mu))
    if np.any(mu <= 0):
        return float("nan"), int(np.sum(w[mu <= 0]))
    o = np.argsort(mu)
    mu, w = mu[o], w[o]
    below = np.concatenate([[0.0], np.cumsum(w)[:-1]])      # eigenvalues strictly below each node
    k = below + 0.5 * np.sqrt(mu[-1] / mu) * np.log(2.0 / EPS)
    return float(np.min(k)), 0


def slq(Top, n, device, vectors, steps, seed):
    """Nodes and weights (in eigenvalue counts) of a stochastic Lanczos quadrature of T."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    th, wt = [], []
    for _ in range(vectors):
        z = (torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1).to(device)  # Rademacher
        r = lanczos_extremal_ritz(Top, m=steps, k=1, v0=z, n=n, reorth=True, dtype=torch.float64, device=device)
        a = r.alpha.cpu().numpy(); b = r.beta.cpu().numpy()[: a.size - 1]
        Tm = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
        e, S = np.linalg.eigh(Tm)
        th.append(e); wt.append(S[0, :] ** 2)
    th = np.concatenate(th); wt = np.concatenate(wt) * n / vectors
    return th, wt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="regular expression on the sweep tag, as in summarize_sweeps.py")
    ap.add_argument("--probe", type=int, default=200)
    ap.add_argument("--vectors", type=int, default=30)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    runs = [r for r in load_runs() if re.search(args.tags, r["tag"]) and r["probe"] == args.probe]
    if not runs:
        raise SystemExit("no sweep results match --tags %r at probe %d" % (args.tags, args.probe))
    by_prob = collections.defaultdict(list)
    for r in runs:
        by_prob[r["problem"]].append(r)
    # the settings of each problem's solves, from its summary files
    summaries = {}
    for d in glob.glob(os.path.join(ROOT, "checkpoints", "suitesparse_eval_*_PROBE%d_*_rhs*" % args.probe)):
        if not re.search(args.tags, re.sub(r"_PROBE\d+_.*$", "", os.path.basename(d)[len("suitesparse_eval_"):])):
            continue
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f.endswith("summary.json"):
                    s = json.load(open(os.path.join(dp, f)))
                    summaries.setdefault(s["problem"], s)
    print(f"{len(by_prob)} matrices from {sorted({r['tag'] for r in runs})}, probe {args.probe}, "
          f"SLQ {args.vectors} vectors x {args.steps} steps, device {args.device}\n")

    out = []
    for prob in sorted(by_prob, key=str):
        rs = by_prob[prob]; s = summaries[prob]
        os.environ["AUTOSPEC_SCALE_MARGIN"] = str(s.get("autospec_scale_margin", 1.0))
        os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "1" if s.get("autospec_legacy_input_scaling") else "0"
        D, d, ckpt = int(s["autospec_model_degree"]), int(s["preconditioner_matvec_degree"]), s["autospec_checkpoint_path"]
        A = load_suitesparse(LOC, prob, args.device)
        n = A.shape[0]
        B = Jacobi(A)
        dinv = 1.0 / torch.sqrt(B.D.to(torch.float64))
        Top = lambda x, _A=A, _d=dinv: _d * (_A @ (_d * x))  # noqa: E731   T = D^-1/2 A D^-1/2
        theta, w = slq(Top, n, args.device, args.vectors, args.steps, seed=0)

        pa, pc = [], []
        for seed in sorted({r["rhs"] for r in rs}):
            pr = compute_spectral_probe(A, m=args.probe, k=20, seed=seed, B=B)
            res = infer_coefficients_from_model_input(build_model_input_from_probe(pr), checkpoint_path=ckpt, degree=None,
                                                      backbone_input_dim=None, num_coeffs=None, model_device=args.device)
            Pa = on_nodes(AutoSpec, theta / res.scaling_factor, args.device,
                          coeffs=torch.tensor(np.asarray(res.coeffs, dtype=float), dtype=torch.float64), B=None)
            Pc = on_nodes(Chebyshev, theta, args.device, degree=d, lambda_min=float(pr.theta_small[0]),
                          lambda_max=float(pr.theta_large[0]), B=None)
            pa.append(predicted(theta, w, Pa)[0]); pc.append(predicted(theta, w, Pc)[0])
            if "laplacian" in str(prob).lower() and n <= 20000 and seed == min(r["rhs"] for r in rs):
                Ad = A.to_dense().cpu().numpy(); dd = 1.0 / np.sqrt(np.diag(Ad))
                lam = np.linalg.eigvalsh(dd[:, None] * Ad * dd[None, :]); one = np.ones_like(lam)
                ea = predicted(lam, one, on_nodes(AutoSpec, lam / res.scaling_factor, args.device,
                               coeffs=torch.tensor(np.asarray(res.coeffs, dtype=float), dtype=torch.float64), B=None))[0]
                ec = predicted(lam, one, on_nodes(Chebyshev, lam, args.device, degree=d, lambda_min=float(pr.theta_small[0]),
                               lambda_max=float(pr.theta_large[0]), B=None))[0]
                print(f"  check on {prob}, seed {seed}: exact spectrum predicts AutoSpec {ea:.1f}, Chebyshev {ec:.1f}; "
                      f"SLQ predicts {pa[-1]:.1f} and {pc[-1]:.1f}")
        both = [r for r in rs if r["a"] is not None and r["c"] is not None]
        ma = np.mean([r["a"] for r in both]) if both else float("nan")
        mc = np.mean([r["c"] for r in both]) if both else float("nan")
        PA, PC = float(np.nanmean(pa)), float(np.nanmean(pc))
        Wp = (D + 2) * PA / (d * PC); Wm = (D + 2) * ma / (d * mc)
        out.append((prob, n, PA, ma, PC, mc, Wp, Wm))
        print(f"  {str(prob):28s} n={n:8d}  AutoSpec predicted {PA:7.1f} measured {ma:7.1f} | "
              f"Chebyshev predicted {PC:7.1f} measured {mc:7.1f} | W predicted {Wp:.3f} measured {Wm:.3f}", flush=True)

    ok = [o for o in out if np.isfinite(o[6]) and np.isfinite(o[7])]
    if len(ok) >= 3:
        rp = np.argsort(np.argsort([o[6] for o in ok])); rm = np.argsort(np.argsort([o[7] for o in ok]))
        rho = 1 - 6 * np.sum((rp - rm) ** 2) / (len(ok) * (len(ok) ** 2 - 1))
        ea = np.median([abs(o[2] - o[3]) / o[3] for o in ok]); ec = np.median([abs(o[4] - o[5]) / o[5] for o in ok])
        print(f"\nrank correlation of predicted against measured W over {len(ok)} matrices: {rho:+.2f}")
        print(f"median relative error of the predicted iterations: AutoSpec {100 * ea:.0f}%, Chebyshev {100 * ec:.0f}%")


if __name__ == "__main__":
    main()
