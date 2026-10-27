#!/usr/bin/env python
"""Five quick checks from the worklist in one CPU run: T11, T12, T15, T17, T19.

Every number comes from evaluating each model's polynomial exactly as the solver applies it:
the evaluation's own Lanczos probe (200 steps, seed 42, Jacobi as B), the network at the
evaluation's settings (MATLAB scale 1.0; the two released checkpoints read with the whole input
divided by the scale, as they were trained), and the AutoSpec and Chebyshev classes the solver
uses, applied to a diagonal operator so that P is read off at every point at once (the method of
tools/plot_residual_polynomial.py). No CG solve is run.

  T11, T12  On the Laplacian, whose spectrum is computed exactly: kappa(AP), the number of
            preconditioned eigenvalues below 0.1 and 0.25 of the largest, and the iteration
            count predicted from them (F2's tool), for AutoSpec at 9, 10 and 11 layers against
            Chebyshev of equal cost (degree 11 for 9 layers, 13 for 11; 11 for 10, the
            mismatched pair F2 quotes). The solve itself is in the T13 jobs.
  T17       The same quantities for the omega(P) model: does it leave clusters of small
            eigenvalues on the Laplacian?
  T15       Is P(lambda) > 0 over the whole interval, down to well below what the probe sees?
            The minimum of P over a log grid from 1e-6 to 1.02 times the largest eigenvalue,
            relative to its maximum, for every model on five matrices, and on the Laplacian's
            exact spectrum. A negative value would make the preconditioner indefinite.
  T19       Are the extreme eigenvalues of Dubcova2 isolated and those of parabolic_fem a
            continuum? The ten smallest and ten largest Ritz values of a 200-step probe and of
            a 1,000-step reorthogonalised one, scaled by the largest, with their gaps.

Usage, from the repository root (torch; CPU is enough, about 15 minutes):
  python tools/quick_checks_batch1.py > ~/autospec_project/quick_checks_batch1.txt
"""
import glob
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    build_model_input_from_probe, compute_spectral_probe, infer_coefficients_from_model_input)
from evaluation.evaluation_python.precond.Jacobi import Jacobi  # noqa: E402
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402
from evaluation.evaluation_python.precond.Chebyshev import Chebyshev  # noqa: E402
from evaluation.evaluation_python.utils import load_suitesparse  # noqa: E402

LOC = os.path.join(ROOT, "data", "SuiteSparse", "ssget", "mat")
MATRICES = ["Local/laplacian", "UTEP/Dubcova2", "Schmid/thermal1", "AMD/G2_circuit", "Wissgott/parabolic_fem"]
EPS = 1e-10


# --------------------------------------------------------------------------- models
def usable(d):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools/screen_models.py"), "--check", d],
                          cwd=ROOT, capture_output=True).returncode == 0


def find(layers, loss, seed=None):
    """First usable clean model of this size and loss (seed 6000/42 preferred, as in the sweeps)."""
    hits = []
    for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints/randnla/**/model.pth"), recursive=True)):
        q = p.replace(os.sep, "/")
        if not all(s in q for s in ("/relu_mlp_norm/", "/shift_0.0/", f"nlayers_{layers}/", "epochs_1300/",
                                    f"/loss_{loss}/", "/input_dim_5/hid_dim_16/", "head_epochs_500/")):
            continue
        if not ("/head_shift_0.0/" in q or "/head_shift_0.0_wu20/" in q):
            continue
        if seed and f"/hid_dim_16/seed_{seed}/" not in q:
            continue
        hits.append(p)
    hits.sort(key=lambda p: (0 if "/hid_dim_16/seed_6000/" in p and "/seed_42/model.pth" in p else 1, p))
    for p in hits:
        if usable(os.path.dirname(p)):
            return p
    return None


def models():
    out = []
    for lab, layers, loss in [("no L_struct, 9 layers", 9, "log_ratio_exp"),
                              ("no L_struct, 10 layers", 10, "log_ratio_exp"),
                              ("no L_struct, 11 layers", 11, "log_ratio_exp"),
                              ("paper's term, 10 layers", 10, "log_ratio_exp_cond_8"),
                              ("log form, 10 layers", 10, "log_ratio_exp_logcond_8"),
                              ("omega(P), 10 layers", 10, "log_ratio_exp_omegap_24"),
                              ("no L_struct, 20 layers", 20, "log_ratio_exp"),
                              ("log form, 20 layers", 20, "log_ratio_exp_logcond_8")]:
        p = find(layers, loss)
        print(f"  {lab:28s} {'NOT FOUND' if p is None else p.split('/checkpoints/randnla/')[-1][:110]}")
        if p:
            out.append((lab, layers, p))
    for lab, f in [("paper's checkpoint", "linsolve_model_10_layer_paper.pth"),
                   ("other released file", "linsolve_model_10_layer.pth")]:
        p = os.path.join(ROOT, "checkpoints", f)
        print(f"  {lab:28s} {'NOT FOUND' if not os.path.exists(p) else 'checkpoints/' + f}")
        if os.path.exists(p):
            out.append((lab, 10, p))
    return out


# --------------------------------------------------------------------------- polynomials
def diag_op(values):
    n = values.numel()
    return torch.sparse_csc_tensor(torch.arange(n + 1), torch.arange(n), values.to(torch.float64),
                                   size=(n, n), dtype=torch.float64)


def on_grid(cls, grid, **kw):
    return cls(diag_op(grid), **kw).apply(torch.ones(grid.numel(), dtype=torch.float64)).numpy()


def infer(model_input, ckpt):
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "1" if os.path.basename(ckpt).startswith("linsolve_model_") else "0"
    r = infer_coefficients_from_model_input(model_input, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                            num_coeffs=None, model_device="cpu")
    return np.asarray(r.coeffs, dtype=float), float(r.scaling_factor)


def P_autospec(lam, coeffs, s):
    return on_grid(AutoSpec, torch.from_numpy(lam / s), coeffs=torch.tensor(coeffs, dtype=torch.float64), B=None)


def P_cheb(lam, degree, probe):
    return on_grid(Chebyshev, torch.from_numpy(lam), degree=degree, lambda_min=float(probe.theta_small[0]),
                   lambda_max=float(probe.theta_large[0]), B=None)


def placement(lam, P):
    mu = lam * P
    mu = mu / np.max(np.abs(mu))
    s = np.sort(mu)
    pred = float("nan")
    if s[0] > 0:
        ms = np.arange(min(500, s.size - 1))
        pred = float(np.min(ms + 0.5 * np.sqrt(s[-1] / s[ms]) * np.log(2.0 / EPS)))
    Pa = np.abs(P)
    return dict(kAP=(s[-1] / s[0]) if s[0] > 0 else float("inf"), b01=int(np.sum(mu < 0.1)), b025=int(np.sum(mu < 0.25)),
                pred=pred, kP=Pa.max() / Pa.min(), neg=int(np.sum(mu <= 0)))


# --------------------------------------------------------------------------- main
def load(problem):
    A = load_suitesparse(LOC, problem, "cpu")
    B = Jacobi(A)
    return A, B


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print("models")
    M = models()

    probes = {}
    print("\nprobes (200 steps, seed 42, Jacobi)")
    for prob in MATRICES:
        A, B = load(prob)
        pr = compute_spectral_probe(A, m=200, k=20, seed=42, B=B)
        probes[prob] = (A, B, pr, build_model_input_from_probe(pr))
        print(f"  {prob:24s} n={A.shape[0]}  Ritz range [{float(pr.theta_small[0]):.3e}, {float(pr.theta_large[0]):.3e}]")

    # ---- T11, T12, T17: the Laplacian's exact spectrum
    A, B, pr, mi = probes["Local/laplacian"]
    Ad = A.to_dense().numpy()
    d = 1.0 / np.sqrt(np.diag(Ad))
    lam = np.linalg.eigvalsh(d[:, None] * Ad * d[None, :])
    print(f"\n== T11, T12, T17: the Laplacian, all {lam.size} eigenvalues of D^-1/2 A D^-1/2 "
          f"(distinct values counted with multiplicity here)")
    print(f"   {'preconditioner':34s} {'matvecs/it':>10s} {'kappa(AP)':>10s} {'<0.1':>6s} {'<0.25':>6s} {'predicted':>9s} {'kappa(P)':>9s}")
    rows = []
    for lab, layers, ckpt in M:
        co, s = infer(mi, ckpt)
        q = placement(lam, P_autospec(lam, co, s))
        rows.append((f"AutoSpec, {lab}", layers + 2, q))
    for deg in (11, 13):
        rows.append((f"Chebyshev, degree {deg}", deg, placement(lam, P_cheb(lam, deg, pr))))
    for name, mv, q in rows:
        print(f"   {name:34s} {mv:10d} {q['kAP']:10.1f} {q['b01']:6d} {q['b025']:6d} {q['pred']:9.1f} {q['kP']:9.1f}")
    print("   Equal cost: 9 layers (11 matvecs) against Chebyshev 11, 11 layers (13) against Chebyshev 13;"
          " 10 layers (12) against Chebyshev 11 is F2's mismatched pair.")

    # ---- T15: positivity of P
    print("\n== T15: min P / max P over a log grid from 1e-6 to 1.02 times the largest Ritz value"
          " (negative = indefinite there); last column on the Laplacian's exact spectrum")
    print("   " + f"{'model':28s}" + "".join(f"{p.split('/')[1][:13]:>15s}" for p in MATRICES) + f"{'Laplacian, exact':>18s}")
    for lab, layers, ckpt in M:
        cells = []
        for prob in MATRICES:
            _, _, prb, mip = probes[prob]
            hi = float(prb.theta_large[0])
            g = np.geomspace(1e-6 * hi, 1.02 * hi, 20000)
            co, s = infer(mip, ckpt)
            P = P_autospec(g, co, s)
            cells.append(np.min(P) / np.max(np.abs(P)))
        co, s = infer(mi, ckpt)
        Pl = P_autospec(lam, co, s)
        cells.append(np.min(Pl) / np.max(np.abs(Pl)))
        print("   " + f"{lab:28s}" + "".join(f"{c:15.2e}" for c in cells[:-1]) + f"{cells[-1]:18.2e}"
              + ("   <-- NEGATIVE" if min(cells) <= 0 else ""))

    # ---- T19: extremes isolated or a continuum
    print("\n== T19: the ten smallest and ten largest Ritz values, scaled by the largest, and the ratio to the next one")
    for prob in ("UTEP/Dubcova2", "Wissgott/parabolic_fem"):
        A, B, pr200, _ = probes[prob]
        os.environ["AUTOSPEC_PROBE_REORTH"] = "1"
        pr1k = compute_spectral_probe(A, m=1000, k=20, seed=42, B=B)
        os.environ["AUTOSPEC_PROBE_REORTH"] = "0"
        for tag, pr in (("200 steps", pr200), ("1000 steps, reorthogonalised", pr1k)):
            top = float(pr.theta_large[0])
            sm = np.sort(pr.theta_small.numpy())[:10] / top
            lg = np.sort(pr.theta_large.numpy())[::-1][:10] / top
            print(f"   {prob} ({tag})")
            print("     smallest: " + "  ".join(f"{x:.3e}" for x in sm))
            print("     ratio to next: " + "  ".join(f"{sm[i + 1] / sm[i]:.2f}" for i in range(9)))
            print("     largest:  " + "  ".join(f"{x:.4f}" for x in lg))
            print("     ratio to next: " + "  ".join(f"{lg[i] / lg[i + 1]:.4f}" for i in range(9)))


if __name__ == "__main__":
    main()
