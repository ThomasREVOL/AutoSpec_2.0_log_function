#!/usr/bin/env python
"""Count the small preconditioned eigenvalues each model leaves on the clustered test problems
(worklist T2: the first hypothesis of the 20 + 20 experiment, measured directly).

Hypothesis. A backbone that sees 20 + 20 eigenvalues instead of 5 + 5 places its polynomial
better around a cluster of small eigenvalues, so it leaves fewer of them small after
preconditioning. Iteration counts did not show it (the input-20 gain is the same with and
without a cluster); this measures the mechanism itself, which the counts only reflect.

How. The clustered test problems (tools/make_cluster_test_set.py) are diagonal, so their
spectrum is known exactly and P(A) is diagonal too: applying the preconditioner to the vector
of ones gives P(lambda_i) for every eigenvalue at once. For each model, problem, probe length
and probe seed this runs the evaluation's own probe (B = identity, as those problems are
evaluated), the network at the MATLAB scale (1.0), and then counts the preconditioned
eigenvalues mu_i = lambda_i P(lambda_i), scaled so the largest is 1, below 0.1 and 0.25. It also
gives kappa(AP) and the iteration count predicted from the sorted mu (F2's tool:
k(m) = m + 0.5 sqrt(mu_max / mu_(m+1)) ln(2 / 1e-10), minimised over m).

Models. Found automatically: every embedding without L_struct (loss log_ratio_exp), 10 layers,
1300 + 500 epochs, on clean or cluster-trained backbones (spike 0.5 or 0.9, cluster mode),
backbone input 5 or 20, that passes the acceptance test (tools/screen_models.py --check).

Usage, from the repository root (needs torch; CPU is enough):
  python tools/count_small_eigs.py --out ~/autospec_project/small_eigs.csv
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    build_model_input_from_probe, compute_spectral_probe, infer_coefficients_from_model_input)
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402

SHIFTS = ("shift_0.0", "shift_0.0_spike_0.5_cluster", "shift_0.0_spike_0.9_cluster")
PATH_RE = re.compile(r"/(shift_[^/]+)/.*/input_dim_(\d+)/hid_dim_16/seed_(\d+)/embedding/"
                     r".*/head_(shift_[^/]+)/lr_[^/]+/seed_(\d+)/model\.pth$")


def find_models():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints/randnla/**/model.pth"), recursive=True)):
        q = p.replace(os.sep, "/")
        if not all(s in q for s in ("/relu_mlp_norm/", "nlayers_10/", "epochs_1300/", "/loss_log_ratio_exp/", "head_epochs_500/")):
            continue
        m = PATH_RE.search(q)
        if not m or m.group(1) not in SHIFTS:
            continue
        shift, dim, bb, head, hd = m.groups()
        if head not in (shift, shift + "_wu20"):  # the embedding trained on the backbone's own spectra
            continue
        wu = "wu20" if head.endswith("_wu20") else "nowu"
        ok = subprocess.run([sys.executable, os.path.join(ROOT, "tools/screen_models.py"), "--check", os.path.dirname(p)],
                            cwd=ROOT, capture_output=True).returncode == 0
        label = f"in{dim}_{shift.replace('shift_0.0_spike_', 'clu').replace('_cluster', '').replace('shift_0.0', 'clean')}_{wu}_{bb}-{hd}"
        print(("  usable   " if ok else "  REFUSED  ") + label, flush=True)
        if ok:
            out.append((label, int(dim), p))
    return out


def load_diag(path):
    A = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["Problem"].A
    lam = np.asarray(sp.csc_matrix(A).diagonal(), dtype=np.float64)
    n = lam.size
    idx = np.arange(n)
    At = torch.sparse_csc_tensor(torch.from_numpy(np.arange(n + 1)), torch.from_numpy(idx), torch.from_numpy(lam),
                                 (n, n), dtype=torch.float64)
    return At, lam


def preconditioned(At, lam, ckpt, P, seed):
    probe = compute_spectral_probe(At, m=P, k=20, seed=seed, B=None)
    mi = build_model_input_from_probe(probe)
    r = infer_coefficients_from_model_input(mi, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                            num_coeffs=None, model_device="cpu")
    M = AutoSpec(At * (1.0 / r.scaling_factor), r.coeffs, B=None)
    p = M.apply(torch.ones(lam.size, dtype=torch.float64)).numpy()     # P(lambda_i), P(A) being diagonal
    mu = lam * p
    return mu / np.max(np.abs(mu))


def predicted_iters(mu, tol=1e-10, mmax=500):
    s = np.sort(mu)
    if s[0] <= 0:
        return float("nan")
    ms = np.arange(min(mmax, s.size - 1))
    return float(np.min(ms + 0.5 * np.sqrt(s[-1] / s[ms]) * np.log(2.0 / tol)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--location", default=os.path.join(ROOT, "data/SuiteSparse/ssget/mat/Synthetic"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", default="200,50")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"

    print("models:")
    models = find_models()
    probs = sorted(glob.glob(os.path.join(args.location, "clu_*.mat")))
    print(f"{len(models)} usable models, {len(probs)} problems", flush=True)
    rows = []
    with open(os.path.expanduser(args.out), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model", "input_dim", "problem", "probe", "seed", "below_0.1", "below_0.25", "min_mu", "kappa_AP", "predicted_iters"])
        for pp in probs:
            At, lam = load_diag(pp)
            name = os.path.basename(pp)[:-4]
            for label, dim, ckpt in models:
                for P in map(int, args.probes.split(",")):
                    for s in map(int, args.seeds.split(",")):
                        mu = preconditioned(At, lam, ckpt, P, s)
                        row = [label, dim, name, P, s, int(np.sum(mu < 0.1)), int(np.sum(mu < 0.25)), float(mu.min()),
                               float(mu.max() / mu.min()) if mu.min() > 0 else float("inf"), predicted_iters(mu)]
                        wr.writerow(row); fh.flush(); rows.append(row)
                print(f"  {name:22s} {label:34s} done", flush=True)

    print("\nMean over probe seeds: eigenvalues below 0.1 of the largest | below 0.25 | predicted iterations")
    keys = sorted({(r[2], r[3], r[0]) for r in rows})
    for prob, P, label in keys:
        sub = [r for r in rows if r[2] == prob and r[3] == P and r[0] == label]
        print(f"{prob:22s} probe {P:3d}  {label:34s} {np.mean([r[5] for r in sub]):8.1f} {np.mean([r[6] for r in sub]):8.1f} {np.mean([r[9] for r in sub]):8.1f}")


if __name__ == "__main__":
    main()
