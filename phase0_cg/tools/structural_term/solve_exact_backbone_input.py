#!/usr/bin/env python
"""Red against green, solved: does AutoSpec converge more slowly when its backbone is fed the exact
eigenvalues? (worklist T50, step 1)

D99 drew, on thermal1, G2_circuit and parabolic_fem, the polynomial AutoSpec builds from a 1,000-step
probe through its embedding (red, "A") and the one its backbone builds from the exact extreme
eigenvalues (green, "C"): green's deepest dips are about twice as deep, its values at the bottom of the
spectrum 2 to 3% higher. Whether that costs iterations depends on how many eigenvalues sit in the dips,
which the plot does not show (Oleg, 23 October), so this tool solves.

Per matrix, three preconditioners from the same 1,000-step reorthogonalised probe (seed 42, Jacobi):
  A   AutoSpec as evaluated (probe, embedding, backbone), the model without L_struct of D91 and D99
  C   the same backbone fed the exact 5 largest and 5 smallest eigenvalues of D^-1/2 A D^-1/2
  Ch  Chebyshev of degree 11 on the probe's interval, as the evaluation builds it
each applied as run_suitesparse_evaluation.py applies it (AutoSpec on A divided by its scale, Jacobi as
B), for five right-hand sides (b_randn, seeds 42 to 46), with two solvers:
  PCG    the evaluation's own CG wrapper (run_scipy_cg, no restart), iterations until the true relative
         residual first falls below 1e-10, as in every count of the project
  GMRES  full GMRES (no restart, at most 1,200 iterations), right-preconditioned, so that the residual it
         minimises is the true residual ||b - A x_k||; same threshold; the true residual of its final
         iterate is printed as a check
GMRES orthogonalises fully and is free of CG's finite-precision delays: a difference between the
solvers is CG's own behaviour, a difference between A and C under both is the polynomial's.
W is the work against Chebyshev with the same solver, each method charged its matrix-vector products
per iteration (AutoSpec 12, Chebyshev 11), on the right-hand sides where both converged.

Usage, from the repository root (CPU, about 1 to 2 hours, mostly parabolic_fem; GMRES there keeps up
to 1,200 vectors of 525,825 entries, about 5 GB):
  python -u tools/solve_exact_backbone_input.py > ~/autospec_project/t50_step1.txt
"""
import os
import sys

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe_robustness"))
import check_long_probe as c  # noqa: E402  (also puts src/ on the path)
from evaluation.evaluation_python.autospec.inference import obtain_coefficients  # noqa: E402
from evaluation.evaluation_python import run_suitesparse_evaluation as ev  # noqa: E402

MATRICES = ["Schmid/thermal1", "AMD/G2_circuit", "Wissgott/parabolic_fem"]
SEEDS = (42, 43, 44, 45, 46)
K = 5
TOL = 1e-10
GMRES_MAX = 1200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COST = {"A": 12, "C": 12, "Ch": 11}
NAME = {"A": "AutoSpec as evaluated (embedding)", "C": "backbone fed the exact eigenvalues",
        "Ch": "Chebyshev 11, probe's interval"}
D70 = {"Schmid/thermal1": (151.6, 557), "AMD/G2_circuit": (211.8, 513), "Wissgott/parabolic_fem": (312.4, 441)}


def gmres_right(Aop, Mop, b, tol, maxit):
    """Full GMRES, right-preconditioned (solves A M y = b, x = M y), classical Gram-Schmidt applied
    twice, Givens rotations. Returns x and the history of ||b - A x_k|| / ||b||, k = 0, 1, ..."""
    n = b.size
    beta = np.linalg.norm(b)
    V = np.zeros((maxit + 1, n))
    R = np.zeros((maxit, maxit))
    cs, sn = np.zeros(maxit), np.zeros(maxit)
    g = np.zeros(maxit + 1)
    g[0] = beta
    V[0] = b / beta
    hist = [1.0]
    k = 0
    for j in range(maxit):
        w = Aop(Mop(V[j]))
        h = V[:j + 1] @ w
        w = w - V[:j + 1].T @ h
        h2 = V[:j + 1] @ w
        w = w - V[:j + 1].T @ h2
        h = h + h2
        hn = np.linalg.norm(w)
        col = np.concatenate([h, [hn]])
        for i in range(j):
            t = cs[i] * col[i] + sn[i] * col[i + 1]
            col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1]
            col[i] = t
        rho = np.hypot(col[j], col[j + 1])
        cs[j], sn[j] = col[j] / rho, col[j + 1] / rho
        col[j] = rho
        R[:j + 1, j] = col[:j + 1]
        g[j + 1] = -sn[j] * g[j]
        g[j] = cs[j] * g[j]
        hist.append(abs(g[j + 1]) / beta)
        k = j + 1
        if hist[-1] <= tol or hn == 0.0:
            break
        V[j + 1] = w / hn
    y = sla.solve_triangular(R[:k, :k], g[:k])
    return Mop(V[:k].T @ y), np.array(hist)


def first_below(hist, tol=TOL):
    idx = np.nonzero(np.asarray(hist) <= tol)[0]
    return int(idx[0]) if idx.size else None


def summary(xs):
    v = [x for x in xs if x is not None]
    return f"{np.mean(v):7.1f} [{min(v):4d}, {max(v):4d}] {len(v)}/{len(xs)}" if v else f"{'none':>7s} {'':12s} 0/{len(xs)}"


def main():
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "0"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    ckpt = c.model_path("log_ratio_exp")
    assert ckpt, "model without L_struct not found"
    print(f"model no L_struct: {ckpt.split('/checkpoints/randnla/')[-1]}")
    print(f"device: {DEVICE}")
    model = c.load_autospec_model(checkpoint_path=ckpt, device="cpu")

    def coeffs(mi, bypass):
        s = float(mi[0])
        x = mi.detach().cpu().clone().to(torch.float64)
        h = x.numel() // 4
        x[:h] /= s; x[2 * h:3 * h] /= s; x[3 * h:] /= s       # the normalisation of inference.py, our models' convention
        with torch.no_grad():
            co = obtain_coefficients(model, x.to(torch.float32), approx_inference=not bypass)
        return np.asarray(co, dtype=float), s

    for prob in MATRICES:
        A = c.load_suitesparse(c.LOC, prob, DEVICE)   # on the GPU when there is one, as in the evaluation
        Bj = c.Jacobi(A)
        n = A.shape[0]
        cc = A.to("cpu")
        Asp = sp.csc_matrix((cc.values().numpy(), cc.row_indices().numpy(), cc.ccol_indices().numpy()), shape=tuple(A.shape))
        d = 1.0 / np.sqrt(Asp.diagonal())
        T = (sp.diags(d) @ Asp @ sp.diags(d)).tocsc()
        small = np.sort(spla.eigsh(T, k=20, sigma=0.0, which="LM", return_eigenvectors=False))[:K]
        large = np.sort(spla.eigsh(T, k=K, which="LA", return_eigenvectors=False))[::-1]

        os.environ["AUTOSPEC_PROBE_REORTH"] = "1"
        pr = c.compute_spectral_probe(A, m=1000, k=20, seed=42, B=Bj)
        mi = c.build_model_input_from_probe(pr)
        h = mi.numel() // 4
        rA = c.infer_coefficients_from_model_input(mi, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                                   num_coeffs=None, model_device="cpu")
        coA, sA = coeffs(mi, bypass=False)
        assert np.allclose(np.asarray(rA.coeffs, dtype=float), coA, rtol=1e-5, atol=1e-6), "own normalisation differs from inference.py"
        mx = mi.clone()
        mx[:K] = torch.as_tensor(large.copy(), dtype=mx.dtype, device=mx.device)
        mx[3 * h - K:3 * h] = torch.as_tensor(small[::-1].copy(), dtype=mx.dtype, device=mx.device)
        coC, sC = coeffs(mx, bypass=True)
        lo, hi = float(pr.theta_small[0]), float(pr.theta_large[0])

        # (system matrix, preconditioner) exactly as the evaluation pairs them
        systems = {"A": (A * (1.0 / sA), c.AutoSpec(A * (1.0 / sA), coA, B=Bj)),
                   "C": (A * (1.0 / sC), c.AutoSpec(A * (1.0 / sC), coC, B=Bj)),
                   "Ch": (A, c.Chebyshev(A, degree=11, lambda_min=lo, lambda_max=hi, B=Bj))}
        print(f"\n=================== {prob}  n={n}   probe interval [{lo:.3e}, {hi:.4f}]   "
              f"(D70, probe seeded with each right-hand side: AutoSpec {D70[prob][0]}, Chebyshev {D70[prob][1]} PCG iterations)", flush=True)
        res = {}
        for seed in SEEDS:
            torch.manual_seed(seed)                       # as set_global_seed, then gen_b_randn, normalised
            b = torch.normal(0, 1, size=(n,), dtype=torch.float64)
            b = b / torch.linalg.norm(b)
            bn = b.numpy()
            for v, (S, M) in systems.items():
                Ms = ev.preconditioner_to_linear_operator(M, S, b.dtype)
                _, _, _, hist_cg, _ = ev.run_scipy_cg(S, b, max_iters=6000, timeout=None, rtol=1e-12, M=Ms, cg_restart=None)
                Ssp = ev.torch_matrix_to_scipy(S)
                x, hist_gm = gmres_right(lambda z: Ssp @ z, Ms.matvec, bn, TOL, GMRES_MAX)
                true_gm = np.linalg.norm(bn - Ssp @ x) / np.linalg.norm(bn)
                res.setdefault(v, []).append((first_below(hist_cg), first_below(hist_gm), true_gm))
                print(f"   seed {seed} {v:2s}: PCG {first_below(hist_cg)}, GMRES {first_below(hist_gm)} "
                      f"(final true residual {true_gm:.1e})", flush=True)
        print(f"   {'':40s} {'PCG iterations to 1e-10':28s} {'W':>6s}   {'GMRES iterations to 1e-10':28s} {'W':>6s}")
        for v in ("A", "C", "Ch"):
            cgs = [r[0] for r in res[v]]; gms = [r[1] for r in res[v]]
            def W(k):
                pairs = [(x[k], y[k]) for x, y in zip(res[v], res["Ch"]) if x[k] is not None and y[k] is not None]
                return np.mean([COST[v] * a / (COST["Ch"] * b_) for a, b_ in pairs]) if pairs else float("nan")
            print(f"   {v:3s}{NAME[v]:37s} {summary(cgs):28s} {W(0):6.3f}   {summary(gms):28s} {W(1):6.3f}")


if __name__ == "__main__":
    main()
