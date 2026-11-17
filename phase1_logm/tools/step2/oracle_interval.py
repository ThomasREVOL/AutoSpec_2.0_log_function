#!/usr/bin/env python
"""Part 3 of the oracle check (sessions/tasks/2026-11-15_oracle.md; results phase1_logm/results/step2_oracle.md): the best
coefficients given the interval only.

For each realistic test matrix (T94's 25, the 13 held-out), its exact scaled interval [lambda_min, lambda_max] (the
interval WK reads) defines a training problem: --n_fit spectra of the WK mix (half generate_linsolve, half
realistic_spectra.realistic_spectrum, dimension 1000), each set to that kappa exactly (realistic_spectra_matched.set_kappa:
a ridge, or a power) and scaled to that lambda_max. One coefficient set is optimized on them (mean over the spectra of the
log squared relative error, float64; Adam from WK's coefficients for that interval, seeds 8000 and 8100, then L-BFGS
from the better). That is the best function of lambda_min and lambda_max for this recurrence on the training
distribution, without the network's approximation error. A DIAGNOSTIC, NOT A MODEL.

Reported per matrix:
  - on the matrix itself: the interval optimum's error (float32 dense, as every arm; float64 diagonal too), against WK's
    and against Part 1's oracle (job_summary/2026-11-15/oracle/oracle_<set>.json);
  - on --n_val fresh spectra of the same construction (in distribution): the median error of WK and of the interval
    optimum, so WK / interval optimum there is the network's own loss.

    python phase1_logm/tools/step2/oracle_interval.py [--n_fit 128] [--n_val 128]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle_coeffs as O  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.realistic_spectra import realistic_spectrum  # noqa: E402
from utils.realistic_spectra_matched import set_kappa  # noqa: E402

F64 = torch.float64
device = O.device
DIM = 1000


def shape_pool(n, seed):
    """n spectra of dimension DIM, descending, lambda_max 1: half generator, half realistic shapes."""
    gen = torch.Generator().manual_seed(seed)
    g = generate_linsolve(num_batches=1, batch_size=n // 2, dim=DIM, dtype=F64)[0]
    r = torch.stack([realistic_spectrum(DIM, gen) for _ in range(n - n // 2)])
    return torch.cat([g, r])


def at_interval(pool, kappa, lam_max):
    return torch.stack([set_kappa(p, kappa) for p in pool]) * lam_max


def mean_obj(c, lam, logn):
    """Mean over the spectra of the log squared relative error, for one coefficient set c (1, T, 13) or one per row."""
    C = c.expand(lam.shape[0], -1, -1) if c.shape[0] == 1 else c
    return (O.objective(C, lam) - 2 * torch.log(logn)).mean()


def fit(starts, lam, logn, adam_steps, lr, lbfgs_rounds, lbfgs_iters):
    best = None
    for c0 in starts:
        c = c0.clone().requires_grad_(True)
        opt = torch.optim.Adam([c], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_steps, eta_min=lr / 100)
        with torch.no_grad():
            bv, bc = mean_obj(c0, lam, logn).item(), c0.clone()
        for _ in range(adam_steps):
            opt.zero_grad()
            v = mean_obj(c, lam, logn)
            if not torch.isfinite(v):
                with torch.no_grad():
                    c.copy_(bc)
                continue
            if v.item() < bv:
                bv, bc = v.item(), c.detach().clone()
            v.backward()
            opt.step()
            sched.step()
        if best is None or bv < best[0]:
            best = (bv, bc)
    c = best[1].clone().requires_grad_(True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=lbfgs_iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = mean_obj(c, lam, logn)
        if torch.isfinite(v):
            v.backward()
        return v

    bv, bc, hist = best[0], best[1], [best[0]]
    for _ in range(lbfgs_rounds):
        try:
            opt.step(closure)
        except RuntimeError:
            break
        with torch.no_grad():
            v = mean_obj(c, lam, logn).item()
        if not math.isfinite(v):
            break
        hist.append(v)
        if v < bv:
            bv, bc = v, c.detach().clone()
    return bc, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_fit', type=int, default=128)
    ap.add_argument('--n_val', type=int, default=128)
    ap.add_argument('--adam_steps', type=int, default=600)
    ap.add_argument('--adam_lr', type=float, default=3e-3)
    ap.add_argument('--lbfgs_rounds', type=int, default=5)
    ap.add_argument('--lbfgs_iters', type=int, default=50)
    ap.add_argument('--out', default=O.OUT)
    a = ap.parse_args()
    models = O.load_models()
    wk_tags = ['WK s8000', 'WK s8100']
    fit_pool, val_pool = shape_pool(a.n_fit, 11), shape_pool(a.n_val, 12)
    out = []
    for ts, work, matrices in (('T94', O.RD.WORK, O.RD.matrices), ('held-out', O.HD.WORK, O.HD.matrices)):
        cache = {}
        for name, base, lam_r in matrices(work):
            t0 = time.time()
            if base not in cache:
                Cm = np.load(os.path.join(work, base + '.npy'))
                Cm = (Cm + Cm.T) / 2
                w, V = np.linalg.eigh(Cm)
                cache = {base: (Cm, np.clip(w, 0, None), V)}
            Cm, w, V = cache[base]
            n = Cm.shape[0]
            top = w.max() + lam_r
            lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
            kappa = (lam_n[0] / lam_n[-1]).item()
            scale = O.RD.u_scale(name, 1.0)
            lam_s = lam_n / scale
            # WK's coefficients for this interval (they depend only on lambda_min and lambda_max)
            st = O.starts({t: models[t] for t in wk_tags}, lam_s[None])
            lam_fit = at_interval(fit_pool, kappa, lam_s[0].item()).to(device)
            logn_fit = torch.log(lam_fit / lam_fit[:, :1]).norm(dim=1)
            c_int, hist = fit([st[t].to(device) for t in wk_tags], lam_fit, logn_fit, a.adam_steps, a.adam_lr,
                              a.lbfgs_rounds, a.lbfgs_iters)
            # in distribution: fresh spectra at the same interval
            lam_val = at_interval(val_pool, kappa, lam_s[0].item()).to(device)
            logn_val = torch.log(lam_val / lam_val[:, :1]).norm(dim=1)
            with torch.no_grad():
                rel = lambda c: torch.exp(0.5 * O.objective(c.to(device).expand(lam_val.shape[0], -1, -1), lam_val)) / logn_val  # noqa: E731
                val_int = rel(c_int).median().item()
                val_wk = float(np.median([rel(st[t]).median().item() for t in wk_tags]))
            # on the matrix itself
            A32 = torch.tensor((Cm + lam_r * np.eye(n)) / top / scale, device=device, dtype=torch.float32)
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            err_int = O.dense_error(A32, c_int.cpu(), scale, L_ref, nref)
            wk = float(np.median([O.dense_error(A32, st[t], scale, L_ref, nref) for t in wk_tags]))
            with torch.no_grad():
                e64 = math.exp(0.5 * O.objective(c_int.to(device), lam_s[None].to(device)).item()) / torch.log(lam_n).norm().item()
            rec = dict(set=ts, name=name, kappa=kappa, interval_opt=err_int, interval_opt_f64=e64, WK=wk,
                       val_WK=val_wk, val_interval_opt=val_int, fit_hist=hist)   # the oracle is joined in oracle_report.py
            out.append(rec)
            print('%s %-22s kappa %.2g | on the matrix: WK %.1e, interval optimum %.1e | in distribution: WK %.1e, '
                  'interval optimum %.1e | %.0f s' % (ts, name, kappa, wk, err_int, val_wk, val_int, time.time() - t0), flush=True)
            json.dump(dict(args=vars(a), records=out), open(os.path.join(a.out, 'interval_opt.json'), 'w'), indent=1)
    json.dump(dict(args=vars(a), records=out), open(os.path.join(a.out, 'interval_opt.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
