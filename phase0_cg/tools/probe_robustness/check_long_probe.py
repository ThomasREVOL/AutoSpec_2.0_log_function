#!/usr/bin/env python
"""Check the long-probe result (worklist T47, Oleg's request in the meeting of 20 October).

D70 found AutoSpec without L_struct flat from a 200- to a 1,000-step reorthogonalised probe on
thermal1, G2_circuit and parabolic_fem, while Chebyshev slowed by up to 2.7 times. Oleg: a model
without L_struct is trained on an objective Chebyshev minimises, so it should behave like
Chebyshev; first verify that the probe really gives more accurate eigenvalues as it lengthens,
and that the model receives them. Three checks per matrix and probe length (200 plain, 500 and
1,000 reorthogonalised, as in D70), with the evaluation's own probe (seed 42, Jacobi as B):

  1. Are the Ritz values right? The probe's 10 smallest and 5 largest Ritz values against the
     true extreme eigenvalues of D^-1/2 A D^-1/2 (shift-invert eigsh), with the relative error
     of each and the probe's own residual estimate.
  2. What does AutoSpec receive? The embedding turns the probe's 80 numbers into the 5 + 5
     estimates the backbone reads; they are printed, rescaled, next to the true eigenvalues. If
     they do not follow the probe down, the embedding absorbs the change.
  3. What does each polynomial do with them? The preconditioned value mu = lambda P(lambda) at
     each of the 10 smallest true eigenvalues, relative to the largest value it reaches on the
     whole interval, for AutoSpec and for Chebyshev (degree 11, built from the probe's extremes).
     A value near 0 leaves that eigenvalue for CG to remove; near 1, the polynomial has dealt with it.
  4. Where does each polynomial dip inside the spectrum? The lowest mu between the 10th smallest true
     eigenvalue and the largest, on the same scale. Chebyshev's interior minima fall with the
     interval's lower end, so a near-exact probe pulls them down to the smallest eigenvalue's level.

Usage, from the repository root (torch and scipy; CPU, 32 GB for parabolic_fem):
  python tools/check_long_probe.py > ~/autospec_project/t47_long_probe.txt
"""
import glob
import os
import subprocess
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    build_model_input_from_probe, compute_spectral_probe, infer_coefficients_from_model_input, load_autospec_model)
from evaluation.evaluation_python.precond.Jacobi import Jacobi  # noqa: E402
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402
from evaluation.evaluation_python.precond.Chebyshev import Chebyshev  # noqa: E402
from evaluation.evaluation_python.utils import load_suitesparse  # noqa: E402

LOC = os.path.join(ROOT, "data", "SuiteSparse", "ssget", "mat")
MATRICES = ["Schmid/thermal1", "AMD/G2_circuit", "Wissgott/parabolic_fem", "UTEP/Dubcova2"]
PROBES = [(200, False), (500, True), (1000, True)]
KS, KL = 10, 5


def model_path(loss):
    for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints/randnla/**/model.pth"), recursive=True)):
        q = p.replace(os.sep, "/")
        if all(s in q for s in ("/relu_mlp_norm/", "/shift_0.0/", "nlayers_10/", "epochs_1300/", f"/loss_{loss}/",
                                "/input_dim_5/hid_dim_16/seed_6000/embedding/", "head_epochs_500/",
                                "/head_shift_0.0/", "/seed_42/model.pth")):
            return p
    return None


def diag_op(values):
    n = values.numel()
    return torch.sparse_csc_tensor(torch.arange(n + 1), torch.arange(n), values.to(torch.float64),
                                   size=(n, n), dtype=torch.float64)


def on(cls, lam, **kw):
    x = torch.as_tensor(lam, dtype=torch.float64)
    return cls(diag_op(x), **kw).apply(torch.ones(x.numel(), dtype=torch.float64)).numpy()


def embedding_estimates(model, model_input):
    """The 5 + 5 values the backbone reads, rescaled back to the matrix's units (MATLAB scale 1.0)."""
    s = float(model_input[0])
    x = model_input.clone().to(torch.float64)
    h = x.numel() // 4
    x[:h] /= s; x[2 * h:3 * h] /= s; x[3 * h:] /= s          # our models' convention (not the legacy one)
    with torch.no_grad():
        al, asm = model.combinator(x.unsqueeze(0).float())
    al = np.sort(np.abs(al.numpy().ravel()))[::-1] * s
    asm = np.sort(np.abs(asm.numpy().ravel()))[::-1] * s
    return al, asm


def fmt(v, w=10):
    return " ".join(f"{x:{w}.3e}" for x in v)


def main():
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "0"
    models = [(lab, model_path(loss)) for lab, loss in (("no L_struct", "log_ratio_exp"), ("paper's term", "log_ratio_exp_cond_8"))]
    for lab, p in models:
        print(f"model {lab}: {p.split('/checkpoints/randnla/')[-1] if p else 'NOT FOUND'}")
    loaded = {lab: load_autospec_model(checkpoint_path=p, device="cpu") for lab, p in models if p}

    for prob in MATRICES:
        A = load_suitesparse(LOC, prob, "cpu")
        B = Jacobi(A)
        c = A.to("cpu")
        Asp = sp.csc_matrix((c.values().numpy(), c.row_indices().numpy(), c.ccol_indices().numpy()), shape=tuple(A.shape))
        d = 1.0 / np.sqrt(Asp.diagonal())
        T = (sp.diags(d) @ Asp @ sp.diags(d)).tocsc()
        small = np.sort(spla.eigsh(T, k=KS + 10, sigma=0.0, which="LM", return_eigenvectors=False))[:KS]
        large = np.sort(spla.eigsh(T, k=KL, which="LA", return_eigenvectors=False))[::-1]
        grid = np.concatenate([np.geomspace(small[0], large[0], 20000), small])
        bulk = np.linspace(small[-1], large[0], 20001)   # above the 10 smallest, where Chebyshev's interior minima sit
        print(f"\n=================== {prob}  n={A.shape[0]}")
        print(f"true smallest   : {fmt(small)}")
        print(f"true largest    : {fmt(large)}")
        for P, reorth in PROBES:
            os.environ["AUTOSPEC_PROBE_REORTH"] = "1" if reorth else "0"
            pr = compute_spectral_probe(A, m=P, k=20, seed=42, B=B)
            ts = np.sort(pr.theta_small.numpy())[:KS]
            rs = pr.res_small.numpy()[np.argsort(pr.theta_small.numpy())][:KS]
            tl = np.sort(pr.theta_large.numpy())[::-1][:KL]
            mi = build_model_input_from_probe(pr)
            print(f"\n--- probe {P} steps{' (reorthogonalised)' if reorth else ''}")
            print(f"1. Ritz smallest : {fmt(ts)}")
            print(f"   rel. error    : {fmt((ts - small) / small)}")
            print(f"   residual est. : {fmt(rs)}")
            print(f"   Ritz largest  : {fmt(tl)}   rel. error {fmt((tl - large) / large)}")
            lo, hi = float(pr.theta_small[0]), float(pr.theta_large[0])
            Pc = on(Chebyshev, grid, degree=11, lambda_min=lo, lambda_max=hi, B=None)
            muc = grid * Pc; muc_small = muc[-KS:] / np.max(np.abs(muc))
            fc = np.min(bulk * on(Chebyshev, bulk, degree=11, lambda_min=lo, lambda_max=hi, B=None)) / np.max(np.abs(muc))
            for lab, p in models:
                if not p:
                    continue
                al, asm = embedding_estimates(loaded[lab], mi)
                r = infer_coefficients_from_model_input(mi, checkpoint_path=p, degree=None, backbone_input_dim=None,
                                                        num_coeffs=None, model_device="cpu")
                cf = torch.tensor(np.asarray(r.coeffs, dtype=float), dtype=torch.float64)
                Pa = on(AutoSpec, grid / r.scaling_factor, coeffs=cf, B=None)
                mua = grid * Pa; mua_small = mua[-KS:] / np.max(np.abs(mua))
                fa = np.min(bulk * on(AutoSpec, bulk / r.scaling_factor, coeffs=cf, B=None)) / np.max(np.abs(mua))
                print(f"2. {lab:13s} embedding, small estimates : {fmt(np.sort(asm))}")
                print(f"   {lab:13s} embedding, large estimates : {fmt(al)}")
                print(f"4. {lab:13s} lowest mu above them      : {fa:10.5f}")
                print(f"3. {lab:13s} mu at the 10 smallest     : {' '.join(f'{x:10.4f}' for x in mua_small)}")
            print(f"3. {'Chebyshev 11':13s} mu at the 10 smallest     : {' '.join(f'{x:10.4f}' for x in muc_small)}")
            print(f"4. {'Chebyshev 11':13s} lowest mu above them      : {fc:10.5f}")
            print(f"   Chebyshev interval [{lo:.3e}, {hi:.3e}]")


if __name__ == "__main__":
    main()
