#!/usr/bin/env python
"""Search varied spectra for ones where AutoSpec without L_struct creates a cluster of small
preconditioned eigenvalues inside the spectrum, as Chebyshev does (worklist T50, step 2).

The claim under test (F18): without L_struct, AutoSpec's dips in lambda P(lambda) stay well above its
value at the smallest eigenvalue, where Chebyshev's sink to it. Dubcova2 with a long probe already
bends it (D91, D99). Step 2 maps where and how badly it fails, and whether L_struct helps there.

Test matrices are diagonal (n eigenvalues, exact; B = identity, since Jacobi would solve a diagonal
matrix exactly), with deliberately varied structure, drawn at random per spectrum index:
  condition number   10^2 to 10^8
  bulk               power-law (denser at the bottom for eta > 1) or log-uniform
  bottom             none; a few isolated eigenvalues below the bulk; repeated pairs (as Dubcova2);
                     a tight cluster below the bulk
  middle             none; a cluster of a fraction of the bulk at one point; a gap
  top                none; a few isolated eigenvalues above the bulk
For each spectrum, 14 polynomials of degree 11, from the four clean models (no L_struct, the paper's
term, the log form, omega(P)) and Chebyshev:
  <model>|emb|p200, <model>|emb|p1000   AutoSpec as in use, from a 200-step plain and a 1,000-step
                                        reorthogonalised probe (seed 42), through the embedding
  <model>|exact                         the backbone fed the exact 5 + 5 extreme eigenvalues (D99)
  cheb|p200, cheb|p1000                 Chebyshev 11 on each probe's interval
and for each, with mu_i = lambda_i P(lambda_i) over its largest value on the eigenvalues:
  ratio      the deepest interior minimum of mu on a fine grid over [lambda_1, lambda_max] over
             mu(lambda_1): 1 for Chebyshev on the exact interval, 16 to 52 for AutoSpec on thermal1,
             G2_circuit and parabolic_fem, 3 on Dubcova2 with a long probe (T50)
  counts     eigenvalues with mu below 1e-3, 1e-2 and 1e-1, and below 2 and 5 times mu(lambda_1)
  deflation  F2's model on the exact sorted mu, the number of deflated eigenvalues left free:
             min over m of m + 0.5 sqrt(mu_max / mu_(m+1)) ln(2e10), and the best m
  PCG, GMRES iterations to a true relative residual of 1e-10 (one right-hand side per spectrum;
             GMRES full, right-preconditioned, the routine of tools/solve_exact_backbone_input.py, run
             only where PCG converged within 1,500 iterations, since step 1 found the two within 4%)
  negative   eigenvalues where P <= 0 (PCG then breaks down and is recorded as not converged)
One JSON line per spectrum is appended to the output as soon as it is done, so a run cut short by the
time limit keeps everything finished; --shard and --nshards split the indices across jobs.

Usage, from the repository root (CPU; about 10 to 30 seconds per spectrum at n = 10,000):
  python -u tools/search_cluster_spectra.py --count 800 --nshards 4 --shard 0 --out ~/autospec_project/t50_step2_0.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "why_autospec_wins"))
import quick_checks_batch1 as qc  # noqa: E402  (models, probe, polynomials; puts src/ on the path)
from solve_exact_backbone_input import gmres_right  # noqa: E402
from evaluation.evaluation_python.autospec.inference import load_autospec_model, obtain_coefficients  # noqa: E402

MODELS = [("noLs", "log_ratio_exp"), ("paper", "log_ratio_exp_cond_8"),
          ("log", "log_ratio_exp_logcond_8"), ("omega", "log_ratio_exp_omegap_24")]
PROBES = [(200, False), (1000, True)]
K = 5
TOL = 1e-10
LN = math.log(2.0 / TOL)


# ------------------------------------------------------------------ spectra
def make_spectrum(index, n, base_seed):
    rng = np.random.default_rng(base_seed + index)
    kappa = float(10 ** rng.uniform(2, 8))
    lmin, lmax = 1.0 / kappa, 1.0
    p = {"index": index, "kappa": kappa,
         "bulk": str(rng.choice(["power", "loguniform"])), "eta": float(rng.uniform(0.5, 4.0)),
         "bottom": str(rng.choice(["none", "isolated", "pairs", "cluster"])),
         "middle": str(rng.choice(["none", "cluster", "gap"], p=[0.4, 0.4, 0.2])),
         "top": str(rng.choice(["none", "outliers"], p=[0.7, 0.3]))}
    bottom_vals, top_vals = [], []
    b0, t0 = lmin, lmax
    if p["bottom"] != "none":
        gap = float(10 ** rng.uniform(math.log10(2.0), 3.0))
        b0 = min(lmin * gap, lmax / 10)
        p["bottom_gap"] = b0 / lmin
        if p["bottom"] == "isolated":
            m = int(rng.integers(1, 21)); p["bottom_m"] = m
            bottom_vals = [lmin] + list(np.exp(rng.uniform(math.log(lmin), math.log(b0 / 1.5), m - 1)))
        elif p["bottom"] == "pairs":
            levels = int(rng.integers(1, 11)); p["bottom_m"] = 2 * levels
            lv = np.geomspace(lmin, b0 / 1.5, levels) if levels > 1 else np.array([lmin])
            bottom_vals = list(np.repeat(lv, 2))
        else:
            m = int(rng.integers(10, 101)); p["bottom_m"] = m
            bottom_vals = list(lmin * (1.0 + 0.05 * rng.uniform(0, 1, m))); bottom_vals[0] = lmin
    if p["top"] == "outliers":
        g = float(10 ** rng.uniform(math.log10(1.2), 1.0))
        t0 = lmax / g; m = int(rng.integers(1, 21)); p["top_m"], p["top_gap"] = m, g
        top_vals = [lmax] + list(np.exp(rng.uniform(math.log(t0 * 1.05), math.log(lmax), m - 1)))
    nb = n - len(bottom_vals) - len(top_vals)
    u = np.sort(rng.uniform(0, 1, nb)); u[0], u[-1] = 0.0, 1.0
    if p["bulk"] == "power":
        bulk = b0 + (t0 - b0) * u ** p["eta"]
    else:
        bulk = np.exp(math.log(b0) + (math.log(t0) - math.log(b0)) * u)
    if p["middle"] != "none" and not (b0 * 12 < t0 * 0.9):     # too narrow a bulk for a middle structure
        p["middle"] = "none"
    if p["middle"] == "cluster":
        f = float(rng.uniform(0.01, 0.3)); c = float(np.exp(rng.uniform(math.log(b0 * 3), math.log(t0 * 0.9))))
        w = float(10 ** rng.uniform(-3, math.log10(3e-2)))
        idx = rng.choice(np.arange(1, nb - 1), size=int(f * nb), replace=False)
        bulk[idx] = c * (1.0 + w * rng.uniform(-1, 1, idx.size))
        p.update(middle_fraction=f, middle_at=c, middle_width=w)
    elif p["middle"] == "gap":
        lo = float(np.exp(rng.uniform(math.log(b0 * 2), math.log(t0 / 4)))); hi = lo * float(10 ** rng.uniform(0.3, 1.0))
        hi = min(hi, t0 * 0.9)
        inside = (bulk > lo) & (bulk < hi)
        bulk[inside] = np.where(rng.uniform(0, 1, inside.sum()) < 0.5, lo, hi) * (1.0 + 1e-3 * rng.uniform(-1, 1, inside.sum()))
        p.update(gap_lo=lo, gap_hi=hi)
    lam = np.sort(np.concatenate([bottom_vals, bulk, top_vals]))
    p["kappa_true"] = float(lam[-1] / lam[0])
    return lam, p


# ------------------------------------------------------------------ measures
def measures(lam, P, grid, Pg):
    mu = lam * P
    neg = int(np.sum(mu <= 0))
    top = float(np.max(np.abs(mu)))
    mu = mu / top
    mug = grid * Pg / top
    m1 = float(mu[0])
    dips = [j for j in range(1, len(mug) - 1) if mug[j] < mug[j - 1] and mug[j] <= mug[j + 1]]
    jd = min(dips, key=lambda k: mug[k]) if dips else None
    out = {"mu1": m1, "negative": neg,
           "dip": float(mug[jd]) if jd is not None else None,
           "dip_at": float(grid[jd] / lam[-1]) if jd is not None else None,
           "ratio": float(mug[jd] / m1) if jd is not None and m1 > 0 else None,
           "below_1e-3": int(np.sum(mu < 1e-3)), "below_1e-2": int(np.sum(mu < 1e-2)), "below_1e-1": int(np.sum(mu < 1e-1)),
           "below_2mu1": int(np.sum(mu < 2 * m1)), "below_5mu1": int(np.sum(mu < 5 * m1))}
    if neg == 0:
        s = np.sort(mu)
        ms = np.arange(min(3000, s.size - 1))
        k = ms + 0.5 * np.sqrt(s[-1] / s[ms]) * LN
        out["deflation_pred"], out["deflation_m"] = float(k.min()), int(ms[int(np.argmin(k))])
    else:
        out["deflation_pred"] = out["deflation_m"] = None
    return out


def pcg_diag(lam, p, b, maxit=20000):
    x = np.zeros_like(b); r = b.copy(); z = p * r; d = z.copy(); rz = float(r @ z); nb = np.linalg.norm(b)
    for k in range(1, maxit + 1):
        q = lam * d; dq = float(d @ q)
        if rz <= 0 or dq <= 0:
            return None
        a = rz / dq; x += a * d; r -= a * q
        if np.linalg.norm(b - lam * x) / nb <= TOL:
            return k
        z = p * r; rz_new = float(r @ z); d = z + (rz_new / rz) * d; rz = rz_new
    return None


def gmres_diag(lam, p, b, maxit):
    _, hist = gmres_right(lambda v: lam * v, lambda v: p * v, b, TOL, maxit)
    idx = np.nonzero(hist <= TOL)[0]
    return int(idx[0]) if idx.size else None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=800)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261024)
    ap.add_argument("--no-gmres", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    models = []
    for lab, loss in MODELS:
        path = qc.find(10, loss)
        print(f"  {lab:6s} {'NOT FOUND' if not path else path.split('/checkpoints/randnla/')[-1][:130]}", flush=True)
        if path:
            models.append((lab, path, load_autospec_model(checkpoint_path=path, device="cpu")))
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["params"]["index"])
            except Exception:
                pass
    print(f"shard {a.shard}/{a.nshards}: {len(done)} spectra already in {a.out}", flush=True)

    for index in range(a.shard, a.count, a.nshards):
        if index in done:
            continue
        t_start = time.time()
        lam, params = make_spectrum(index, a.n, a.seed)
        A = qc.diag_op(torch.as_tensor(lam))
        grid = np.unique(np.concatenate([np.geomspace(lam[0], lam[-1], 4001), np.linspace(lam[0], lam[-1], 4001), lam[:50]]))
        b = np.random.default_rng(a.seed + 10 ** 6 + index).standard_normal(lam.size); b /= np.linalg.norm(b)
        polys = {}
        mi_last = None
        for P_steps, reorth in PROBES:
            os.environ["AUTOSPEC_PROBE_REORTH"] = "1" if reorth else "0"
            pr = qc.compute_spectral_probe(A, m=P_steps, k=20, seed=42, B=None)
            mi = qc.build_model_input_from_probe(pr); mi_last = mi
            for lab, path, _ in models:
                co, s = qc.infer(mi, path)
                polys[f"{lab}|emb|p{P_steps}"] = (qc.P_autospec(lam, co, s), qc.P_autospec(grid, co, s))
            polys[f"cheb|p{P_steps}"] = (qc.P_cheb(lam, 11, pr), qc.P_cheb(grid, 11, pr))
        for lab, path, model in models:
            x = mi_last.detach().cpu().clone().to(torch.float64); h = x.numel() // 4
            x[:K] = torch.as_tensor(lam[::-1][:K].copy()); x[3 * h - K:3 * h] = torch.as_tensor(lam[:K][::-1].copy())
            s = float(x[0]); x[:h] /= s; x[2 * h:3 * h] /= s; x[3 * h:] /= s      # inference.py's normalisation
            with torch.no_grad():
                co = np.asarray(obtain_coefficients(model, x.to(torch.float32), approx_inference=False), dtype=float)
            polys[f"{lab}|exact"] = (qc.P_autospec(lam, co, s), qc.P_autospec(grid, co, s))
        res = {}
        for name, (P, Pg) in polys.items():
            r = measures(lam, P, grid, Pg)
            r["pcg"] = pcg_diag(lam, P, b) if r["negative"] == 0 else None
            # GMRES only where PCG converged in at most 1,500 iterations: step 1 found the two within 1 to 4%,
            # and full GMRES over thousands of iterations would take minutes per solve
            r["gmres"] = (gmres_diag(lam, P, b, min(3000, int(1.3 * r["pcg"]) + 50))
                          if not a.no_gmres and r["pcg"] is not None and r["pcg"] <= 1500 else None)
            res[name] = r
        with open(a.out, "a") as fh:
            fh.write(json.dumps({"params": params, "polys": res}) + "\n")
        q = lambda k: res.get(k, {})
        print(f"[{index:4d}] kappa {params['kappa_true']:8.1e} {params['bulk'][:5]:5s} bottom {params['bottom']:8s} middle {params['middle']:7s} top {params['top']:8s} | "
              f"ratio noLs p1000 {q('noLs|emb|p1000').get('ratio') or float('nan'):6.1f} exact {q('noLs|exact').get('ratio') or float('nan'):6.1f} | "
              f"PCG noLs {q('noLs|emb|p1000').get('pcg')} paper {q('paper|emb|p1000').get('pcg')} cheb {q('cheb|p1000').get('pcg')} | {time.time() - t_start:5.1f} s", flush=True)


if __name__ == "__main__":
    main()
