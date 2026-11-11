#!/usr/bin/env python
"""Step 2 on real SPD matrices (task sessions/tasks/2026-11-10_fixed_accuracy.md, part 3; results and hypotheses in
phase1_logm/results/step2_fixed_accuracy.md, "Part 3").

Reads every Matrix Market file (*.mtx) in --dir (SuiteSparse matrices, fetched by hand; see the results file for the
list), or, with --stand_in, builds 5-point Laplacians on square grids (a check of the tool, not real matrices). For each
matrix (dense, symmetrised, n <= --max_n):
  - units: A is divided by its largest eigenvalue (lambda_max = 1, the generator's unit); the spectrum and Q come from
    eigh in float64, and kappa is measured;
  - the learned models (index.txt of --models, quadratic ones): A divided by 2 est, est = lambda_max u (u from Generator
    seed 12345 + k, as dense_check.py), the network reads the true 5 largest and 5 smallest eigenvalues (Q22), the
    recurrence runs on the dense matrix in float32 (apply_quadratic_dense, exact, return_scale); relative Frobenius error
    against scipy logm (float64); also the same at the eigenvalues (run_exact), as a check;
  - products each method needs to reach the learned models' error (median of the seeds) and 1e-2, 1e-3, 1e-4, at the
    eigenvalues in float64 (exact for A = Q diag(lambda) Q^T): ISS-NS (part A's configurations), Chebyshev on the exact
    interval (every product count up to 300), the series s_m (fixed_accuracy.LADDER);
  - wall time at the learned accuracy (unless --no_time): GPU float32 group (learned q 8200, Chebyshev, ISS-NS, torch
    eigh), then CPU float64 group (the same, numpy eigh, then logm last), each group timed on its own (median of
    --repeats after a warm-up, 3 runs above 20 s): a GPU case timed right after logm runs 4 to 13 times slower
    (part 2), so logm never precedes a GPU case.

    python phase1_logm/tools/step2/real_matrices.py [--dir job_summary/real_matrices] [--stand_in] [--no_time] [--out MD]
"""
import argparse
import copy
import glob
import math
import os
import sys

import numpy as np
import scipy.io
import scipy.linalg
import scipy.sparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import run_exact  # noqa: E402
from utils.logm_loss import log_rec_error  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
import kappa_bands as KB  # noqa: E402
import iss_ns as ISS  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import cheb_ps as CPS  # noqa: E402
import time_logm as TL  # noqa: E402

F64 = torch.float64
device = KB.device
TARGETS = [1e-2, 1e-3, 1e-4]


def laplacian_2d(m):
    T = scipy.sparse.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    I = scipy.sparse.identity(m)
    return (scipy.sparse.kron(T, I) + scipy.sparse.kron(I, T)).toarray()


def matrices(a):
    if a.stand_in:
        return [('stand-in: 2D Laplacian %d x %d' % (m, m), laplacian_2d(m)) for m in (30, 60)]
    # SuiteSparse or NIST Matrix Market files, plain or gzipped (mmread mirrors a "symmetric" file's stored triangle);
    # whatever is in the folder is read, so a missing name is simply absent
    out = []
    paths = glob.glob(os.path.join(a.dir, '**', '*.mtx'), recursive=True) + glob.glob(os.path.join(a.dir, '**', '*.mtx.gz'), recursive=True)
    for path in sorted(paths):
        name = os.path.basename(path)[:-len('.mtx.gz')] if path.endswith('.gz') else os.path.basename(path)[:-len('.mtx')]
        if any(n == name for n, _ in out):
            continue                                            # both forms present: read once
        M = scipy.io.mmread(path)
        A = M.toarray() if scipy.sparse.issparse(M) else np.asarray(M)
        out.append((name, np.asarray(A, dtype=np.float64)))
    return out


def first_hit(errs, costs, t):
    for e, c in zip(errs, costs):
        if e <= t:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(ROOT, 'job_summary', 'real_matrices'))
    ap.add_argument('--stand_in', action='store_true')
    ap.add_argument('--max_n', type=int, default=4000)
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--timing_model', default='q 8200')
    ap.add_argument('--iss_configs', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))
    ap.add_argument('--no_time', action='store_true')
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_real_matrices.md'))
    a = ap.parse_args()
    models = {k: v for k, v in KB.load_models(a.models).items() if k.startswith('q')}
    names = list(models)
    cpu_model = {k: copy.deepcopy(m).cpu() for k, (m, _) in models.items()}
    cfg_i = torch.load(a.iss_configs)['cfg_i']
    budgets = sorted(cfg_i)
    lines_a, lines_b, lines_c, skipped = [], [], [], []
    for k, (name, A) in enumerate(matrices(a)):
        n = A.shape[0]
        if A.shape[0] != A.shape[1] or n > a.max_n:
            skipped.append('%s (shape %s)' % (name, A.shape))
            continue
        asym = np.abs(A - A.T).max() / np.abs(A).max()
        A = (A + A.T) / 2
        w, V = np.linalg.eigh(A)
        if w[0] <= 0:
            skipped.append('%s (lambda_min = %.2e: not positive definite in float64)' % (name, w[0]))
            continue
        A = A / w[-1]
        lam = torch.tensor(w[::-1].copy() / w[-1], dtype=F64)                 # descending, lambda_max = 1
        kappa = (lam[0] / lam[-1]).item()
        logn = torch.log(lam).norm().item()
        L_ref = np.real(scipy.linalg.logm(A))
        L_eig = (V * np.log(w / w[-1])) @ V.T
        ref_check = np.linalg.norm(L_ref - L_eig) / np.linalg.norm(L_eig)
        nref = np.linalg.norm(L_ref)
        scale = KB.scale_factor(lam[:1].unsqueeze(0), 0.5, torch.Generator().manual_seed(12345 + k)).item()
        lam_s = lam / scale
        x10 = torch.cat([lam_s[:5], lam_s[-5:]]).unsqueeze(0)
        # the learned models: dense (float32, GPU) and at the eigenvalues (float32)
        e_dense, e_eig = {}, {}
        for mk, (m, mdt) in models.items():
            with torch.no_grad():
                _, coeffs, _ = m(x10.to(device=device, dtype=mdt), coeff_only=True)
                X, l1, _ = apply_quadratic_dense(torch.tensor(A / scale, device=device, dtype=torch.float32),
                                                 [c[0] for c in coeffs], state_norm='exact', return_scale=True)
                # torch.exp: an extrapolating model may give a huge l1, which then reads as an infinite error
                L = (X.double() * torch.exp(l1.double())).cpu().numpy() + math.log(scale) * np.eye(n)
                e_dense[mk] = float(np.linalg.norm(L - L_ref) / nref) if np.isfinite(L).all() else float('inf')
                c = lam_s[None].to(device=device, dtype=mdt)
                _, cf, _ = m(c, coeff_only=True)
                q1, l1e, _ = run_exact(c, cf, torch.ones_like(c))
                e_eig[mk] = torch.exp(0.5 * log_rec_error(q1, l1e, c, torch.ones_like(c)).double()).item() / logn
        t_L = float(np.median(list(e_dense.values())))
        # products to reach each target, at the eigenvalues, float64
        iss_err = []
        for b in budgets:
            seq, m_ = cfg_i[b]
            X = ISS.iss_eig(lam_s[None], seq, m_, F64).cpu()[0]
            iss_err.append(((X - torch.log(lam_s)) ** 2).sum().sqrt().item() / logn)
        iss_cost = [ISS.cost(*cfg_i[b]) for b in budgets]
        cheb_err, cheb_cost = [], list(range(2, FA.CHEB_MAX_P + 1))
        cd = lam[None].to(device)
        for p in cheb_cost:
            Xc = FA.clenshaw(cd, cd[:, -1:], cd[:, :1], FA.cheb_coeffs(cd[:, -1:], cd[:, :1], FA.deg_max(p)))
            e = ((Xc - torch.log(cd)) ** 2).sum().sqrt().item() / logn
            cheb_err.append(e)
            if e <= min(TARGETS + [t_L]) / 2:                     # every target met
                break
        cheb_cost = cheb_cost[:len(cheb_err)]
        ser_err = [FA.series_tail_sq_sum(lam_s[None], FA.deg_max(p)).sqrt().item() / logn for p in FA.LADDER]
        fmt = lambda c, cap: ('> %d' % cap) if c is None else str(c)  # noqa: E731
        cells = []
        for t in [t_L] + TARGETS:
            cells.append('%s / %s / %s' % (fmt(first_hit(iss_err, iss_cost, t), 160),
                                           fmt(first_hit(cheb_err, cheb_cost, t), cheb_cost[-1]),
                                           fmt(first_hit(ser_err, FA.LADDER, t), FA.LADDER[-1])))
        lines_a.append('| %s | %d | %.3g | %s | %s | %.0e, %.0e |' % (
            name, n, kappa, ' | '.join('%.1e' % e_dense[mk] for mk in names),
            ' | '.join('%.1e' % e_eig[mk] for mk in names), asym, ref_check))
        lines_b.append('| %s | %.3g | %.1e | %s |' % (name, kappa, t_L, ' | '.join(cells)))
        print(lines_a[-1], flush=True)
        print(lines_b[-1], flush=True)
        if a.no_time:
            continue
        # wall time at the learned accuracy: GPU group, then CPU group with logm last
        p_c = first_hit(cheb_err, cheb_cost, t_L)
        b_i = next((b for b, e in zip(budgets, iss_err) if e <= t_L), None)
        tm = a.timing_model
        mm, mdt = models[tm]
        lo, hi = lam[-1].item(), lam[0].item()
        e_tm = e_dense[tm]
        for dname, dev, dt in ([('GPU, float32', TL.GPU, torch.float32)] if TL.GPU else []) + [('CPU, float64', torch.device('cpu'), F64)]:
            Ad = torch.tensor(A, device=dev, dtype=dt)
            model_dev = mm if dev.type == 'cuda' else cpu_model[tm]
            cases = [('learned (%s)' % tm, '10', lambda Ad=Ad, md=model_dev: TL.learned(md, mdt, Ad, x10, scale))]
            if p_c is not None:
                cases.append(('Chebyshev, true extremes', str(p_c), lambda Ad=Ad: CPS.log_cheb_matrix(Ad, lo, hi, p_c)))
            if b_i is not None:
                cases.append(('ISS-NS', str(ISS.cost(*cfg_i[b_i])), lambda Ad=Ad: TL.iss(Ad, cfg_i[b_i], scale)))
            if dev.type == 'cuda':
                cases.append(('eigh (torch)', '-', lambda Ad=Ad: TL.eigh_torch(Ad)))
            else:
                cases.append(('eigh (numpy)', '-', lambda: TL.eigh_numpy(A)))
                cases.append(('logm (scipy, reference)', '-', lambda: scipy.linalg.logm(A)))
            errs = []
            for c in cases:
                L = c[2]()
                L = L.detach().cpu().double().numpy() if torch.is_tensor(L) else np.real(np.asarray(L, dtype=np.complex128))
                errs.append(np.linalg.norm(L - L_ref) / nref)
            times, reps = TL.timed([c[2] for c in cases], a.repeats, [dev if dev.type == 'cuda' else None] * len(cases))
            for c, t, r, e in zip(cases, times, reps, errs):
                row = '| %s | %d | %.3g | %s | %s | %s | %s | %.1e |' % (name, n, kappa, dname, c[0], c[1],
                                                                       TL.fmt_t(t) + ('' if r == a.repeats else ' (%d runs)' % r), e)
                lines_c.append(row)
                print(row, flush=True)
        if TL.GPU:
            torch.cuda.empty_cache()
    head = ('Stand-ins (2D Laplacians), a check of the tool: NOT real matrices.' if a.stand_in else
            'Matrices from %s.' % os.path.relpath(a.dir, ROOT).replace('\\', '/'))
    out = ['# Step 2 on real matrices (part 3)', '', 'Tool: `phase1_logm/tools/step2/real_matrices.py`. ' + head +
           ' Each matrix divided by its largest eigenvalue. Relative Frobenius error of log A against scipy logm.', '',
           '## The learned models (10 products): relative error, dense (float32) | at the eigenvalues', '',
           '| matrix | n | kappa | ' + ' | '.join('%s dense' % k for k in names) + ' | ' + ' | '.join('%s eig' % k for k in names) +
           ' | asymmetry, logm vs eigh |', '|---|---|---|' + '---|' * (2 * len(names) + 1)] + lines_a + [
           '', '## Products to reach a target: ISS-NS / Chebyshev (true extremes) / series', '',
           '| matrix | kappa | learned error (median of seeds) | at the learned error | 1e-2 | 1e-3 | 1e-4 |',
           '|---|---|---|---|---|---|---|'] + lines_b
    if lines_c:
        out += ['', '## Wall time at the learned accuracy (GPU and CPU groups timed separately; logm last)', '',
                '| matrix | n | kappa | device | method | products | time | relative error vs logm |',
                '|---|---|---|---|---|---|---|---|'] + lines_c
    if skipped:
        out += ['', 'Skipped: ' + '; '.join(skipped)]
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
