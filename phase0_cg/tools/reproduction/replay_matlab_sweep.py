"""Replay the authors' MATLAB solves stage by stage with our Python pipeline (worklist C-23).

The authors' demo, run on NERSC with Matlab_Oleg_Octobre_2026/evaluation_matlab_simple/run_sweep.m,
loses about 5% between a 200- and a 50-step probe on thermal1 (153.5 -> 162.1 iterations, as in
the paper's Table 2a); our evaluation of the same released model does not. run_sweep.m saves, for
every solve, the probe's 80 values, the scale, the coefficients, b and the residual history. This
script feeds each stage of MATLAB's solve to the matching stage of ours, so the stage where the two
part ways is the one whose output disagrees:

  1. probe      our Lanczos started from MATLAB's own start vector, against MATLAB's 80 values.
                In the demo the start vector is b itself: rng(seed) is called before b is drawn and
                again inside build_polynomial_accelerator before the probe draws randn(n, 1).
  2. inference  MATLAB's 80 values through our network, against MATLAB's coefficients, with the
                whole input divided by the scale (AUTOSPEC_LEGACY_INPUT_SCALING=1, as MATLAB does)
                and with the large residuals left undivided (our default, =0).
  3. solver     MATLAB's coefficients in our preconditioner and CG, against MATLAB's count, with our
                restart at 1e-8 and without it (MATLAB's pcg does not restart).
  4. pipeline   our whole pipeline on MATLAB's b, probe started from b or from our own seeded
                random vector, both input scalings, our restart.

Usage, from the repository root (needs torch):
  python tools/replay_matlab_sweep.py --sweep sweep_20261014_180800.mat --matrix thermal1.mat
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
sys.path.insert(0, os.path.join(ROOT, "src"))

from evaluation.evaluation_python.autospec.compute_spectral_probe import lanczos_extremal_ritz  # noqa: E402
from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    build_model_input_from_probe, compute_spectral_probe, infer_coefficients_from_model_input)
from evaluation.evaluation_python.precond.Jacobi import Jacobi  # noqa: E402
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402
from evaluation.evaluation_python.run_suitesparse_evaluation import (  # noqa: E402
    first_iters_below_rel_res, run_scipy_cg)

TOL = 1e-10


def load_matlab_matrix(path):
    """Problem.A from a SuiteSparse .mat, symmetrised and shifted exactly as the demo does
    (makeSymmetricPositiveDefinite: (A + A')/2 + (max(0, -min diag) + 1e-12 * norm(A, 1)) * I)."""
    try:
        A = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["Problem"].A
    except NotImplementedError:
        import mat73
        A = mat73.loadmat(path)["Problem"]["A"]
    A = sp.csc_matrix(A, dtype=np.float64)
    A = ((A + A.T) / 2).tocsc()
    norm1 = abs(A).sum(axis=0).max()
    shift = max(0.0, -A.diagonal().min()) + 1e-12 * norm1
    A = (A + shift * sp.identity(A.shape[0], format="csc")).tocsc()
    A.sort_indices()
    return torch.sparse_csc_tensor(A.indptr, A.indices, A.data, A.shape, dtype=torch.float64), shift


def infer(model_input, ckpt, legacy):
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"            # MATLAB: scale = probeInput(1)
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = legacy
    r = infer_coefficients_from_model_input(
        torch.as_tensor(model_input, dtype=torch.float64), checkpoint_path=ckpt,
        degree=None, backbone_input_dim=None, num_coeffs=None, model_device="cpu")
    return np.asarray(r.coeffs, dtype=np.float64), r.scaling_factor


def solve(A, B, coeffs, scale, b, restart):
    M = AutoSpec(A * (1.0 / scale), coeffs, B=B)
    _, _, _, rel, _ = run_scipy_cg(A, torch.from_numpy(b), max_iters=5000, timeout=None,
                                   rtol=TOL, M=M.as_linear_operator(), cg_restart=restart)
    k = first_iters_below_rel_res(rel, TOL)
    return -1 if k is None else k


def rel_diff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-300)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help=".mat written by run_sweep.m")
    ap.add_argument("--matrix", required=True, help="the same SuiteSparse .mat the MATLAB run used")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "linsolve_model_10_layer.pth"))
    ap.add_argument("--seeds", default="", help="comma-separated subset of seeds, default all")
    ap.add_argument("--probes", default="", help="comma-separated subset of probe lengths, default all")
    args = ap.parse_args()

    recs = list(np.atleast_1d(sio.loadmat(args.sweep, squeeze_me=True, struct_as_record=False)["rec"]))
    if args.seeds:
        keep = {int(s) for s in args.seeds.split(",")}
        recs = [r for r in recs if int(r.seed) in keep]
    if args.probes:
        keep = {int(p) for p in args.probes.split(",")}
        recs = [r for r in recs if int(r.probe) in keep]
    A, shift = load_matlab_matrix(args.matrix)
    B = Jacobi(A)
    n = A.shape[0]
    print(f"matrix n={n}, diagonal shift {shift:.3e}, {len(recs)} MATLAB solves, checkpoint {args.ckpt}")

    rows = []
    for r in recs:
        P, seed, b = int(r.probe), int(r.seed), np.asarray(r.b, dtype=np.float64).ravel()
        b = b / np.linalg.norm(b)        # run_sweep saved b after normalisation; harmless if so
        mat_in = np.asarray(r.probeInput, float).ravel()
        mat_co = np.atleast_2d(np.asarray(r.coefficients, float))
        row = dict(probe=P, seed=seed, matlab=int(r.iter))

        # 1. probe, started from MATLAB's start vector (b, before normalisation: same direction)
        pr = lanczos_extremal_ritz(A, m=P, k=20, v0=torch.from_numpy(b), force_symmetrize=True,
                                   generalized=True, Binv=B.apply)
        ours_in = build_model_input_from_probe(pr).numpy()
        row["probe_theta"] = max(rel_diff(ours_in[:20], mat_in[:20]), rel_diff(ours_in[40:60], mat_in[40:60]))
        row["probe_res"] = max(rel_diff(ours_in[20:40], mat_in[20:40]), rel_diff(ours_in[60:], mat_in[60:]))

        # 2. inference on MATLAB's own 80 values
        for lg in ("1", "0"):
            co, sc = infer(mat_in, args.ckpt, lg)
            w = min(co.shape[1], mat_co.shape[1])
            row[f"coef_lg{lg}"] = rel_diff(co[:, :w], mat_co[:, :w])
        row["scale"] = rel_diff([sc], [float(r.scalingFactor)])

        # 3. MATLAB's coefficients in our solver
        row["solve_norestart"] = solve(A, B, mat_co, float(r.scalingFactor), b, None)
        row["solve_restart"] = solve(A, B, mat_co, float(r.scalingFactor), b, 1e-8)

        # 4. our whole pipeline on MATLAB's b
        own = compute_spectral_probe(A, m=P, k=20, seed=seed, B=B)
        for tag, inp in (("v0b", ours_in), ("v0own", build_model_input_from_probe(own).numpy())):
            for lg in ("1", "0"):
                co, sc = infer(inp, args.ckpt, lg)
                row[f"ours_{tag}_lg{lg}"] = solve(A, B, co, sc, b, 1e-8)
        rows.append(row)
        print("  " + " | ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)

    print("\nMeans by probe length (iterations to 1e-10; differences are the largest relative ones)")
    cols = ["matlab", "solve_norestart", "solve_restart", "ours_v0b_lg1", "ours_v0b_lg0", "ours_v0own_lg1", "ours_v0own_lg0"]
    print("probe | " + " | ".join(cols) + " | probe_theta probe_res coef_lg1 coef_lg0")
    for P in sorted({row["probe"] for row in rows}, reverse=True):
        sub = [row for row in rows if row["probe"] == P]
        its = " | ".join(f"{np.mean([s[c] for s in sub]):.1f}" for c in cols)
        dif = " ".join(f"{max(s[c] for s in sub):.1e}" for c in ("probe_theta", "probe_res", "coef_lg1", "coef_lg0"))
        print(f"{P:5d} | {its} | {dif}")


if __name__ == "__main__":
    main()
