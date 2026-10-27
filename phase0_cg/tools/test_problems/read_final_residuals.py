#!/usr/bin/env python
"""Where did the unconverged solves stop? (worklist T46)

On the high-contrast problems at contrast 1e6 (Contrast/hc_c1e6_m*), neither AutoSpec nor
Chebyshev reached a relative residual of 1e-10 within the sweep's 6,000 iterations, on any
right-hand side (D80). Two readings, which the residual histories separate:
  - a floor: the residual flattens well before 6,000 iterations at a level no solver can go below
    in double precision for these matrices, as on shipsec5 (D8). Then plain Jacobi CG, the
    baseline every run also records, stalls at the same level, and so does a direct solve;
  - a failure, or the iteration cap: the residual is still falling at 6,000 iterations, or
    stalls far above what a direct solve reaches.

What it prints, for every sweep tag and problem matching the patterns, per method (Jacobi CG,
AutoSpec, Chebyshev) and probe length, over the right-hand sides: the iterations run, the final
and the lowest relative residual (and where the lowest was reached), the residual at 1,000,
3,000 and 6,000 iterations, and the decades gained over the last 1,000 iterations. Then, per
problem, the attainable accuracy: the relative residual ||b - A x|| / ||b|| of a sparse direct
solve (SuperLU) on the same right-hand sides (b_randn, seeds 42 to 46, generated as the
evaluation does), and ||A||_1 ||x|| / ||b||, the factor by which rounding errors of size 1e-16
are amplified in the residual.

Usage, from the repository root (CPU, a minute; the matrices are 65,536 x 65,536):
  python tools/read_final_residuals.py                       # T5_HC_ tags, Contrast problems
  python tools/read_final_residuals.py --tags 'T5_HC_log_ratio_exp$' --problems 'c1e6|hc_m0'
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
LOC = os.path.join(ROOT, "data", "SuiteSparse", "ssget", "mat")
DIR_RE = re.compile(r"suitesparse_eval_(.+)_PROBE(\d+)_(\d+)_(\d+)_rhs(\d+)$")
METHODS = (("Jacobi CG", "hist_rel_res"), ("AutoSpec", "hist_rel_res_autospec"),
           ("Chebyshev", "hist_rel_res_chebyshev"))


def at(h, k):
    return h[k] if k < len(h) else np.nan


def e(x):
    return f"{x:8.1e}" if np.isfinite(x) else "       -"


def histories(tags, problems):
    out = collections.defaultdict(list)
    for d in sorted(glob.glob(os.path.join(ROOT, "checkpoints", "suitesparse_eval_*_PROBE*_rhs*"))):
        m = DIR_RE.search(os.path.basename(d))
        if not m or not re.search(tags, m.group(1)):
            continue
        for dp, _, fs in os.walk(d):
            for f in fs:
                if not f.endswith("summary.json"):
                    continue
                s = json.load(open(os.path.join(dp, f)))
                prob = s.get("problem") or ""
                if not re.search(problems, prob):
                    continue
                npz = s.get("stats_file")
                if not npz or not os.path.exists(npz):
                    cand = glob.glob(os.path.join(dp, "*stats.npz"))
                    npz = cand[0] if cand else None
                if npz is None:
                    continue
                z = np.load(npz)
                for lab, key in METHODS:
                    if key in z:
                        out[(m.group(1), prob, int(m.group(2)), lab)].append(np.asarray(z[key], dtype=float))
    return out


def attainable(prob, seeds=(42, 43, 44, 45, 46)):
    import torch
    A = sp.csc_matrix(sio.loadmat(os.path.join(LOC, prob + ".mat"))["Problem"]["A"][0][0])
    lu = spla.splu(A)
    nA = spla.norm(A, 1)
    res, amp = [], []
    for s in seeds:
        torch.manual_seed(s)                       # as set_global_seed, then gen_b_randn
        b = torch.normal(0, 1, size=(A.shape[0],), dtype=torch.float64).numpy()
        b /= np.linalg.norm(b)
        x = lu.solve(b)
        res.append(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
        amp.append(nA * np.linalg.norm(x) / np.linalg.norm(b))
    return np.array(res), np.array(amp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="T5_HC_")
    ap.add_argument("--problems", default="Contrast/")
    ap.add_argument("--no-direct", action="store_true", help="skip the direct solves")
    a = ap.parse_args()
    H = histories(a.tags, a.problems)
    if not H:
        print("no matching runs"); return
    print("relative residual ||b - A x_k|| / ||b||; medians over the right-hand sides, the lowest also as its range")
    last = None
    for (tag, prob, P, lab) in sorted(H, key=lambda k: (k[0], k[1], -k[2], k[3])):
        if (tag, prob) != last:
            print(f"\n== {tag}   {prob}")
            print(f"   {'method':10s} probe  rhs  iters   final      lowest [at iter]        r(1000)  r(3000)  r(6000)  decades in last 1000")
            last = (tag, prob)
        hs = H[(tag, prob, P, lab)]
        it = np.array([len(h) - 1 for h in hs])
        fin = np.array([h[-1] for h in hs])
        low = np.array([h.min() for h in hs]); arg = np.array([h.argmin() for h in hs])
        gain = np.array([np.log10(at(h, max(len(h) - 1001, 0)) / h[-1]) for h in hs])
        print(f"   {lab:10s} {P:5d} {len(hs):4d} {int(np.median(it)):6d}  {e(np.median(fin))}  "
              f"{e(np.median(low))} [{int(np.median(arg)):5d}]  ({e(low.min())} to {e(low.max())})  "
              f"{e(np.median([at(h, 1000) for h in hs]))} {e(np.median([at(h, 3000) for h in hs]))} "
              f"{e(np.median([at(h, 6000) for h in hs]))}   {np.median(gain):5.2f}")
    if a.no_direct:
        return
    print("\nattainable accuracy: sparse direct solve on the same right-hand sides")
    for prob in sorted({k[1] for k in H}):
        r, amp = attainable(prob)
        print(f"   {prob:28s} direct-solve residual {e(np.median(r))} ({e(r.min())} to {e(r.max())})   "
              f"||A||_1 ||x|| / ||b|| {e(np.median(amp))}   times 1.1e-16: {e(1.1e-16 * np.median(amp))}")


if __name__ == "__main__":
    main()
