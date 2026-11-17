#!/usr/bin/env python
"""Oracle check (task sessions/tasks/2026-11-15_oracle.md; results phase1_logm/results/step2_oracle.md).

A DIAGNOSTIC, NOT A MODEL: the step coefficients are fitted on each test matrix's own eigenvalues, so the oracle is an
upper bound on what any input could give this recurrence.

Stage part1, per-matrix oracle coefficients:
  - parameters: the T x 13 coefficients of QuadraticBackbone's recurrence, run exactly as WK runs it (run_exact, exact
    state rescaling), on the same scaled eigenvalues as every evaluation;
  - objective: log of the squared error of the recurrence's polynomial at the eigenvalues (log_rec_error), float64;
  - starts: the coefficients WK (seeds 8000, 8100) and method 1 (s2int, seeds 8000, 8100) output for the matrix; Adam on
    the 4 starts together, then L-BFGS (strong Wolfe) from the best; the oracle is the best of the starts and the
    optimized set by the float64 diagonal error, so it is never worse than WK there;
  - evaluation: realistic matrices with the float32 dense recurrence (as step2r_eval.realistic), built spectra with the
    float32 diagonal recurrence (as fixed_accuracy.model_errors); the float64 diagonal value too;
  - test sets: T94's 25 matrices, heldout_dense.py's 13, and a built sample (up to --per_band spectra per kappa band of
    kappa_bands.py's set, chosen with numpy seed 1);
  - per matrix: the products Chebyshev-PS (true extremes) and ISS-NS need for the oracle, WK and s2int errors
    (realistic_dense.products); below kappa = 1e2 on the built sample, the comparison with s_1024 (floored, as
    kappa_bands.py).
Stage report: the markdown tables and the CSV rows (arm "oracle", methods_by_kappa.csv's columns).

    python phase1_logm/tools/step2/oracle_coeffs.py --stage part1 [--sets t94 heldout built] [--per_band 60]
    python phase1_logm/tools/step2/oracle_coeffs.py --stage report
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
import step2w_eval as W  # noqa: E402,F401  (arm names incl. WK)
import step2r_eval as E  # noqa: E402
import realistic_dense as RD  # noqa: E402
import heldout_dense as HD  # noqa: E402
import kappa_bands as KB  # noqa: E402
from condition_number import draw  # noqa: E402
from model.logm_model import run_exact  # noqa: E402
from utils.logm_loss import DELTA_F, log_rec_error  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402

F64 = torch.float64
device = KB.device
OUT = os.path.join(E.ROOT, 'job_summary', '2026-11-15', 'oracle')
START_TAGS = ['WK s8000', 'WK s8100', 's2int s8000', 's2int s8100']
LN10 = math.log(10)


def load_models():
    models = E.load([os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first')], seeds=[8000, 8100], baseline=True)
    models.update(E.load([os.path.join(E.ROOT, 'job_summary', '2026-11-12', 's2k_WK')], seeds=[8000, 8100]))
    return {t: models[t] for t in START_TAGS}


def starts(models, lam_s):
    """{tag: (B, T, 13) float64} for scaled eigenvalues lam_s (B, n)."""
    out = {}
    with torch.no_grad():
        for tag, (m, dt, _, _) in models.items():
            cf = m(lam_s.to(device=device, dtype=dt), coeff_only=True)[1]
            out[tag] = torch.stack(cf, dim=1).to(F64)
    return out


def objective(C, lam):
    """log of the squared error at the eigenvalues, (B,); C (B, T, 13), lam (B, n), same dtype."""
    q1, l1, _ = run_exact(lam, [C[:, t] for t in range(C.shape[1])], torch.ones_like(lam))
    return log_rec_error(q1, l1, lam, torch.ones_like(lam))


def adam(C0, lam, steps, lr):
    """Adam on every row at once (the objective is separable); keeps each row's best. Returns (best C, best value)."""
    C = C0.clone().requires_grad_(True)
    opt = torch.optim.Adam([C], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    with torch.no_grad():
        best_v = objective(C0, lam)
    best_v = torch.where(torch.isfinite(best_v), best_v, torch.full_like(best_v, float('inf')))
    best_C = C0.clone()
    for _ in range(steps):
        opt.zero_grad()
        v = objective(C, lam)
        ok = torch.isfinite(v)
        v[ok].sum().backward()
        if C.grad is not None:
            C.grad[~ok] = 0
        with torch.no_grad():
            better = ok & (v < best_v)
            best_v = torch.where(better, v.detach(), best_v)
            best_C[better] = C.detach()[better]
        opt.step()
        sched.step()
        with torch.no_grad():                                   # a row that went non-finite restarts from its best
            if (~ok).any():
                C[~ok] = best_C[~ok]
    return best_C, best_v


def lbfgs(c0, lam, rounds, iters):
    """L-BFGS on one matrix (c0 (1, T, 13)); returns (best c, best value, loss after each round)."""
    c = c0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = objective(c, lam).sum()
        if torch.isfinite(v):
            v.backward()
        return v

    with torch.no_grad():
        best_v = objective(c0, lam).sum().item()
    best_c, hist = c0.clone(), [best_v]
    for _ in range(rounds):
        try:
            opt.step(closure)
        except RuntimeError:
            break
        with torch.no_grad():
            v = objective(c, lam).sum().item()
        if not math.isfinite(v):
            break
        hist.append(v)
        if v < best_v:
            best_v, best_c = v, c.detach().clone()
    return best_c, best_v, hist


def lbfgs_joint(C0, lam, rounds, iters):
    """L-BFGS on the summed objective of B matrices at once (separable, so a valid descent on each; used for the built
    sample, where one evaluation costs the same for 1 or 64 matrices). Each matrix keeps its own best.
    Returns (best C (B, T, 13), best values (B,), per-matrix history (B lists))."""
    c = C0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, history_size=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        v = objective(c, lam).sum()
        if torch.isfinite(v):
            v.backward()
        return v

    with torch.no_grad():
        best_v = objective(C0, lam)
    best_C, hist = C0.clone(), [[x] for x in best_v.tolist()]
    for _ in range(rounds):
        try:
            opt.step(closure)
        except RuntimeError:
            break
        with torch.no_grad():
            v = objective(c, lam)
        if not torch.isfinite(v).all():
            break
        better = v < best_v
        best_v = torch.where(better, v, best_v)
        best_C[better] = c.detach()[better]
        for i, x in enumerate(best_v.tolist()):
            hist[i].append(x)
    return best_C, best_v, hist


def oracle(models, lam_s, args, joint=False):
    """Per matrix of lam_s (B, n) float64: the oracle coefficients and the starts. Returns a list of dicts.
    joint: L-BFGS on all B matrices at once (lbfgs_joint); otherwise one matrix at a time (lbfgs)."""
    st = starts(models, lam_s)
    B = lam_s.shape[0]
    lam = lam_s.to(device=device, dtype=F64)
    C0 = torch.cat([st[t].to(device) for t in START_TAGS], dim=0)            # (4B, T, 13), start-major
    lam4 = lam.repeat(len(START_TAGS), 1)
    Ca, va = adam(C0, lam4, args.adam_steps, args.adam_lr)
    with torch.no_grad():
        v0 = objective(C0, lam4)
    pick = [min([k * B + i for k in range(len(START_TAGS))], key=lambda r: va[r].item()) for i in range(B)]
    if joint:
        Cj, vj, hj = lbfgs_joint(Ca[pick], lam, args.lbfgs_rounds, args.lbfgs_iters)
    out = []
    for i in range(B):
        rows = [k * B + i for k in range(len(START_TAGS))]
        j = pick[i]
        if joint:
            c, v, hist = Cj[i:i + 1], vj[i].item(), hj[i]
        else:
            c, v, hist = lbfgs(Ca[j:j + 1], lam[i:i + 1], args.lbfgs_rounds, args.lbfgs_iters)
        cands = [(v0[r].item(), C0[r:r + 1], 'start ' + START_TAGS[k]) for k, r in enumerate(rows)] + [(v, c, 'optimized')]
        best = min(cands, key=lambda x: x[0] if math.isfinite(x[0]) else float('inf'))
        tail = max(1, len(hist) // 5)
        out.append(dict(C=best[1].detach().cpu(), log_e64=best[0], source=best[2], hist=hist,
                        last_fifth_digits=(hist[-tail - 1] - hist[-1]) / (2 * LN10) if len(hist) > tail else float('nan'),
                        starts={t: st[t][i:i + 1].cpu() for t in START_TAGS}, start_log_e64=[v0[r].item() for r in rows]))
    return out


def dense_error(A32, C, scale, L_ref, nref):
    with torch.no_grad():
        X, l1, _ = apply_quadratic_dense(A32, [c for c in C[0].to(device=device, dtype=torch.float32)], state_norm='exact',
                                         return_scale=True)
        L = (X.double() * torch.exp(l1.double())).cpu().numpy() + math.log(scale) * np.eye(A32.shape[0])
    return float(np.linalg.norm(L - L_ref) / nref) if np.isfinite(L).all() else float('inf')


def run_realistic(models, work, matrices, cfg_i, args, tag):
    """The matrices of one base share n, so their Adam runs go together; L-BFGS is per matrix."""
    recs, by_base = [], {}
    for name, base, lam_r in matrices(work):
        by_base.setdefault(base, []).append((name, lam_r))
    for base, items in by_base.items():
        t0 = time.time()
        Cm = np.load(os.path.join(work, base + '.npy'))
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        n = Cm.shape[0]
        lam_s_all, info = [], []
        for name, lam_r in items:
            top = w.max() + lam_r
            lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
            scale = RD.u_scale(name, 1.0)
            lam_s_all.append(lam_n / scale)
            info.append((name, lam_r, top, lam_n, scale))
        outs = oracle(models, torch.stack(lam_s_all), args)
        print('%s %s: oracle fitted for %d matrices in %.0f s' % (tag, base, len(items), time.time() - t0), flush=True)
        for (name, lam_r, top, lam_n, scale), o in zip(info, outs):
            recs.append(evaluate_realistic(name, n, Cm, w, V, lam_r, top, lam_n, scale, o, cfg_i, tag))
    return recs


def evaluate_realistic(name, n, Cm, w, V, lam_r, top, lam_n, scale, o, cfg_i, tag):
    if True:
        A = (Cm + lam_r * np.eye(n)) / top
        kappa = (lam_n[0] / lam_n[-1]).item()
        L_ref = (V * np.log((w + lam_r) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        logn = torch.log(lam_n).norm().item()
        lam_s = lam_n / scale
        A32 = torch.tensor(A / scale, device=device, dtype=torch.float32)
        err = {t: dense_error(A32, o['starts'][t], scale, L_ref, nref) for t in START_TAGS}
        err['oracle'] = dense_error(A32, o['C'], scale, L_ref, nref)
        err64 = {'oracle': math.exp(0.5 * o['log_e64']) / logn}
        err64.update({t: math.exp(0.5 * v) / logn for t, v in zip(START_TAGS, o['start_log_e64'])})
        wk, s2 = float(np.median([err['WK s8000'], err['WK s8100']])), float(np.median([err['s2int s8000'], err['s2int s8100']]))
        prods = RD.products(lam_s, lam_n, logn, cfg_i, [err['oracle'], wk, s2])
        rec = dict(name=name, n=n, kappa=kappa, err32=err, err64=err64, WK=wk, s2int=s2, source=o['source'],
                   last_fifth_digits=o['last_fifth_digits'], hist=o['hist'],
                   products={'oracle': prods[0][:2], 'WK': prods[1][:2], 's2int': prods[2][:2]}, C=o['C'][0].tolist())
        print('%s %-22s kappa %.2g | oracle %.1e (f64 %.1e) | WK %.1e | s2int %.1e | oracle/WK %.2f | %s | last fifth %.2g digits' % (
            tag, name, kappa, err['oracle'], err64['oracle'], wk, s2, err['oracle'] / wk, o['source'], o['last_fifth_digits']),
            flush=True)
    return rec


def run_built(models, cfg_i, args):
    lam_raw = draw(KB.SEED, KB.LARGE, 1000)
    lam_s_all = KB.scaled(lam_raw)
    kap = lam_s_all[:, 0] / lam_s_all[:, -1]
    g = np.random.default_rng(1)
    idx = []
    for lo, hi in KB.BANDS:
        sel = np.where(((kap >= lo) & (kap < hi)).numpy())[0]
        idx += sorted(g.choice(sel, min(args.per_band, len(sel)), replace=False).tolist())
    lam_raw, lam_s_all = lam_raw[idx], lam_s_all[idx]
    floor = math.log(1000 * DELTA_F ** 2)
    ser = KB.series_log_e(lam_s_all, 1024)
    recs = []
    for b0 in range(0, len(idx), args.chunk):
        t0 = time.time()
        lam_s = lam_s_all[b0:b0 + args.chunk].to(F64)
        outs = oracle(models, lam_s, args, joint=True)
        lam32 = lam_s.to(device=device, dtype=torch.float32)
        for i, o in enumerate(outs):
            j = b0 + i
            logn = torch.log(lam_raw[j]).norm().item()
            with torch.no_grad():
                le32 = {t: objective(c.to(device=device, dtype=torch.float32), lam32[i:i + 1]).item()
                        for t, c in list(o['starts'].items()) + [('oracle', o['C'])]}
            err = {t: math.exp(0.5 * v) / logn for t, v in le32.items()}
            err64 = {'oracle': math.exp(0.5 * o['log_e64']) / logn}
            err64.update({t: math.exp(0.5 * v) / logn for t, v in zip(START_TAGS, o['start_log_e64'])})
            wk, s2 = float(np.median([err['WK s8000'], err['WK s8100']])), float(np.median([err['s2int s8000'], err['s2int s8100']]))
            prods = RD.products(lam_s[i].cpu(), lam_raw[j].to(F64), logn, cfg_i, [err['oracle'], wk, s2])
            worse = {'oracle f32': max(le32['oracle'], floor) > ser[j].item(), 'oracle f64': max(o['log_e64'], floor) > ser[j].item(),
                     'WK f32': float(np.median([max(le32['WK s8000'], floor), max(le32['WK s8100'], floor)])) > ser[j].item()}
            recs.append(dict(index=int(idx[j]), kappa=float(kap[idx[j]]), err32=err, err64=err64, WK=wk, s2int=s2,
                             source=o['source'], last_fifth_digits=o['last_fifth_digits'], worse_than_s1024=worse,
                             products={'oracle': prods[0][:2], 'WK': prods[1][:2], 's2int': prods[2][:2]}))
        print('built %d to %d of %d: median oracle/WK %.2f | %.0f s' % (b0, b0 + len(outs), len(idx), float(np.median(
            [r['err32']['oracle'] / r['WK'] for r in recs[b0:]])), time.time() - t0), flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['part1'])
    ap.add_argument('--sets', nargs='+', default=['t94', 'heldout', 'built'])
    ap.add_argument('--per_band', type=int, default=60)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--adam_steps', type=int, default=2000)
    ap.add_argument('--adam_lr', type=float, default=3e-3)
    ap.add_argument('--lbfgs_rounds', type=int, default=10)
    ap.add_argument('--lbfgs_iters', type=int, default=50)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    models = load_models()
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    for s in a.sets:
        if s == 't94':
            recs = run_realistic(models, RD.WORK, RD.matrices, cfg_i, a, 'T94')
        elif s == 'heldout':
            recs = run_realistic(models, HD.WORK, HD.matrices, cfg_i, a, 'held-out')
        else:
            recs = run_built(models, cfg_i, a)
        with open(os.path.join(a.out, 'oracle_%s.json' % s), 'w') as f:
            json.dump(dict(args=vars(a), records=recs), f)


if __name__ == '__main__':
    main()
