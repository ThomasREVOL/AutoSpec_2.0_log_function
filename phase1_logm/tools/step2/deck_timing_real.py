#!/usr/bin/env python
"""Tuesday deck: timing on the real test matrices (T94, held-out, validation family), each at its native size, normalized
to lambda_max = 1 as in the evaluations (so the error is the main plot's: relative Frobenius error of log A against the
float64 eigendecomposition).

Methods, GPU float32 unless stated: the selector table, the table, WK (network forward pass for the coefficients, then
the recurrence), Chebyshev-PS and ISS at 10 products, torch eigh (GPU float32; CPU float64), scipy logm (CPU, n <= 2048).
Each of ours, Chebyshev-PS and ISS runs twice:
  true   with the true lambda_min and lambda_max (as every evaluation so far), the estimation not timed;
  est    with lambda_min and lambda_max from a 30-step Lanczos run (GPU float32, full reorthogonalization, fixed start
         vector), timed inside: lambda_max is isolated on these matrices and converges in about 10 steps; lambda_min sits
         at the bottom of a dense bulk, which 30 steps approach at the cost of 30 matrix-vector products. The selector
         also needs the trace (timed in both variants). A first look at Q22 (estimated interval), not a study.
Scalings as in the evaluations: table and selector A / (2 lambda_max); WK and ISS by the norm-estimate scale u_scale
(true variant) or 2 lambda_max_est (est variant). Median of 7 runs after a warm-up (time_logm.timed).

Stages:
  --bundle DIR   (local) copies what the cluster lacks (git-ignored): the matrices' bases, the tables (table, RT, G,
                 theta), WK's two models; DIR is then copied to the cluster with scp.
  --run DIR      (cluster) times everything, writes job_summary/2026-11-24/timing_real_<tag>.csv.
  --report       (local) figure timing_real.png (error against time per matrix) and medians per kappa.

    python phase1_logm/tools/step2/deck_timing_real.py --bundle job_summary/2026-11-24/timing_bundle
    python phase1_logm/tools/step2/deck_timing_real.py --run ~/autospec_project/timing_bundle --tag 3090
    python phase1_logm/tools/step2/deck_timing_real.py --report --tag 3090
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import time_logm as TL  # noqa: E402
import cheb_ps as CP  # noqa: E402
import iss_ns as ISS  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import deck_timing as DT  # noqa: E402
import coeff_table as T  # noqa: E402
import step2r_eval as E  # noqa: E402
import realistic_dense as RD  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(ROOT, 'job_summary', '2026-11-24')
F64, F32 = torch.float64, torch.float32
K_LANCZOS = 30
ISS10 = ((3,), 9)


def bundle(d):
    import heldout_dense as HD
    import valfam_dense as VF
    os.makedirs(os.path.join(d, 'bases'), exist_ok=True)
    mats = []
    for tag, work, ms in (('T94', RD.WORK, RD.matrices(RD.WORK)), ('held-out', HD.WORK, HD.matrices(HD.WORK)), ('validation', VF.WORK, VF.matrices(VF.WORK))):
        for name, base, lam_r in ms:
            src = os.path.join(work, base + '.npy')
            dst = os.path.join(d, 'bases', '%s__%s.npy' % (tag, base))
            if not os.path.exists(dst):
                shutil.copy(src, dst)
            mats.append(dict(set=tag, name=name, base=os.path.basename(dst), lam_r=lam_r, u_scale=RD.u_scale(name, 1.0)))
    json.dump(mats, open(os.path.join(d, 'matrices.json'), 'w'), indent=1)
    rt = os.path.join(ROOT, 'job_summary', '2026-11-18', 'realistic_table')
    for src, dst in ((os.path.join(T.OUT, 'table.json'), 'table.json'), (os.path.join(rt, 'table_R.json'), 'table_R.json'),
                     (os.path.join(rt, 'table_G.json'), 'table_G.json'), (os.path.join(rt, 'threshold.json'), 'threshold.json')):
        shutil.copy(src, os.path.join(d, dst))
    shutil.copytree(os.path.join(ROOT, 'job_summary', '2026-11-12', 's2k_WK'), os.path.join(d, 'wk'), dirs_exist_ok=True)
    print('bundle in %s: %d matrices; %.0f MB' % (d, len(mats), sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs) / 1e6))


def lanczos_extremes(A, k=K_LANCZOS):
    """(lambda_min, lambda_max) estimates: the extreme Ritz values of k Lanczos steps, full reorthogonalization, float32."""
    n = A.shape[0]
    g = torch.Generator(device='cpu').manual_seed(777)
    q = torch.randn(n, generator=g, dtype=F32).to(A.device)
    q = q / q.norm()
    Q = torch.zeros((k, n), device=A.device, dtype=A.dtype)
    al, be = [], []
    for j in range(k):
        Q[j] = q
        w = A @ q
        al.append(q @ w)
        w = w - Q[:j + 1].T @ (Q[:j + 1] @ w)
        w = w - Q[:j + 1].T @ (Q[:j + 1] @ w)
        b = w.norm()
        if j < k - 1:
            be.append(b)
            q = w / b
    Tm = torch.diag(torch.stack(al)) + torch.diag(torch.stack(be), 1) + torch.diag(torch.stack(be), -1)
    th = torch.linalg.eigvalsh(Tm.double())
    return th[0].item(), th[-1].item()


class Selector:
    def __init__(self, d):
        self.R, self.G, self.tab = T.Table(os.path.join(d, 'table_R.json')), T.Table(os.path.join(d, 'table_G.json')), T.Table(os.path.join(d, 'table.json'))
        th = json.load(open(os.path.join(d, 'threshold.json')))
        self.lk, self.th = np.array([r['lk'] for r in th]), np.array([r['theta'] for r in th])

    def coeffs(self, trace_over_n, lmax, kappa):
        phi1 = -math.log(trace_over_n / lmax) / max(math.log(kappa), math.log(1.2))
        k = torch.tensor([kappa], dtype=F64)
        real = phi1 >= np.interp(math.log10(kappa), self.lk, self.th)
        return (self.R if real else self.G)(k)[0]


def run(d, tag, limit=0):
    dev = TL.GPU
    mats = json.load(open(os.path.join(d, 'matrices.json')))
    mats = mats[:limit] if limit else mats
    sel = Selector(d)
    wk = [(m.to(dev), dt) for _, (m, dt, _, s) in E.load([os.path.join(d, 'wk')], seeds=[8000, 8100]).items()]
    rows, cache = [], {}

    def rec(A, C, scale):
        """log A from the recurrence on A / scale (coefficients C (T, 13) float64): ours, float32."""
        Ct = C.to(dev, F32)
        L = DT.ours((A / (scale / 2))[None], Ct, F32)[0]           # DT.ours divides by 2 itself
        return L + math.log(scale / 2) * torch.eye(A.shape[0], device=dev, dtype=F32)

    def wk_coeffs(m, dt, lmin, lmax, scale):
        lam = torch.tensor([[lmax] * 5 + [lmin] * 5], device=dev, dtype=dt) / scale
        with torch.no_grad():
            return torch.stack(m(lam, coeff_only=True)[1], 1)[0].double()

    for mrec in mats:
        if mrec['base'] not in cache:
            Cm = np.load(os.path.join(d, 'bases', mrec['base']))
            Cm = (Cm + Cm.T) / 2
            w, V = np.linalg.eigh(Cm)
            cache = {mrec['base']: (Cm, np.clip(w, 0, None), V)}
        Cm, w, V = cache[mrec['base']]
        n = Cm.shape[0]
        top = w.max() + mrec['lam_r']
        lmin_t, lmax_t = float((w.min() + mrec['lam_r']) / top), 1.0
        A64 = (Cm + mrec['lam_r'] * np.eye(n)) / top
        L_ref = (V * np.log((w + mrec['lam_r']) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        A = torch.tensor(A64, device=dev, dtype=F32)
        err = lambda L: float(np.linalg.norm(L.double().cpu().numpy() - L_ref) / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
        s_u = mrec['u_scale']
        with torch.no_grad():
            est = lanczos_extremes(A)
        cases = {}

        def extremes(variant):
            return (lmin_t, lmax_t) if variant == 'true' else lanczos_extremes(A)

        for variant in ('true', 'est'):
            def f_sel(variant=variant):
                lmin, lmax = extremes(variant)
                C = sel.coeffs((torch.trace(A) / n).item(), lmax, lmax / lmin)
                return rec(A, C, 2 * lmax)

            def f_tab(variant=variant):
                lmin, lmax = extremes(variant)
                return rec(A, sel.tab(torch.tensor([lmax / lmin], dtype=F64))[0], 2 * lmax)

            def f_wk(variant=variant, i=0):
                lmin, lmax = extremes(variant)
                s = s_u if variant == 'true' else 2 * lmax
                m, dt = wk[i]
                return rec(A, wk_coeffs(m, dt, lmin, lmax, s), s)

            def f_cheb(variant=variant):
                lmin, lmax = extremes(variant)
                return CP.log_cheb_matrix(A, lmin, lmax, 10)

            def f_iss(variant=variant):
                lmin, lmax = extremes(variant)
                s = s_u if variant == 'true' else 2 * lmax
                eye = torch.eye(n, device=dev, dtype=F32)
                return ISS.iss_apply(A / s, *ISS10, lambda a, b: a @ b, eye) + math.log(s) * eye

            for name, f in (('selector table', f_sel), ('table', f_tab), ('WK s8000', f_wk), ('WK s8100', lambda variant=variant: f_wk(variant, 1)),
                            ('Chebyshev-PS (10)', f_cheb), ('ISS (10)', f_iss)):
                cases[(name, variant)] = (f, dev)
        cases[('eigh GPU float32', '-')] = (lambda: DT.eigh_log(A[None])[0], dev)
        Ac = torch.tensor(A64, dtype=F64)
        cases[('eigh CPU float64', '-')] = (lambda: DT.eigh_log(Ac[None])[0], torch.device('cpu'))
        if n <= 2048:
            cases[('logm CPU float64', '-')] = (lambda: torch.tensor(np.real(scipy.linalg.logm(A64))), torch.device('cpu'))
        for (name, variant), (f, dv) in cases.items():
            with torch.no_grad():
                (t,), (r,) = TL.timed([f], 7, [dv])
                e = err(f())
            rows.append(dict(set=mrec['set'], matrix=mrec['name'], n=n, kappa=1 / lmin_t, method=name, extremes=variant, time_s=t, runs=r, error=e,
                             lmin_est_rel_err=est[0] / lmin_t - 1, lmax_est_rel_err=est[1] - 1))
            print('%-10s %-24s n %4d κ %.0e | %-18s %-4s %.4g s, error %.2e' % (mrec['set'], mrec['name'], n, 1 / lmin_t, name, variant, t, e), flush=True)
        print('  Lanczos (k = %d): lambda_min est / true - 1 = %.2e, lambda_max %.2e' % (K_LANCZOS, est[0] / lmin_t - 1, est[1] - 1), flush=True)
        del A
        torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'timing_real_%s.csv' % tag), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print('GPU:', torch.cuda.get_device_name(0))


def report(tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(OUT, 'timing_real_%s.csv' % tag))))
    for r in rows:
        r['time_s'], r['error'], r['kappa'] = float(r['time_s']), float(r['error']), float(r['kappa'])
    # WK: the median of the two seeds per matrix and variant
    wk = {}
    for r in rows:
        if r['method'].startswith('WK'):
            wk.setdefault((r['set'], r['matrix'], r['extremes']), []).append(r)
    rows = [r for r in rows if not r['method'].startswith('WK')] + [dict(g[0], method='WK', time_s=float(np.median([x['time_s'] for x in g])),
                                                                        error=float(np.median([x['error'] for x in g]))) for g in wk.values()]
    STY = {'selector table': ('#2a78d6', 'o'), 'table': ('#1baf7a', 's'), 'WK': ('#6250d6', 'D'), 'Chebyshev-PS (10)': ('#eb6834', '^'),
           'ISS (10)': ('#eda100', 'v'), 'eigh GPU float32': ('#e34948', 'P'), 'eigh CPU float64': ('#555555', 'X'), 'logm CPU float64': ('#999999', '*')}
    FLOOR = 1e-7                                   # float64 methods (errors 1e-15 to 1e-12) drawn at the bottom edge
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True, sharey=True)
    for a, variants, title in ((ax[0], ('true', '-'), 'True λmin, λmax (estimation not timed)'),
                               (ax[1], ('est', '-'), 'λmin, λmax from 30 Lanczos steps (timed inside)')):
        for m, (c, mk) in STY.items():
            xs = [r for r in rows if r['method'] == m and r['extremes'] in variants]
            if xs:
                a.scatter([r['time_s'] for r in xs], [max(r['error'], FLOOR) for r in xs], color=c, marker=mk, s=36, alpha=0.85, edgecolors='white', linewidths=0.5,
                          label=m + (' (error 1e-15 to 1e-12, drawn at the bottom)' if 'float64' in m else ''))
        a.set_xscale('log')
        a.set_yscale('log')
        a.set_ylim(FLOOR / 2, 2)
        a.set_xlabel('wall time per matrix (s), RTX 3090 / CPU')
        a.set_title(title)
        a.grid(alpha=0.25, lw=0.5)
    ax[0].set_ylabel('relative error of log A')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle('Real test matrices (T94, held-out, validation family; n = 512 to 3072): error against time', fontsize=13)
    fig.savefig(os.path.join(OUT, 'timing_real.png'), dpi=130, bbox_inches='tight')
    KAPS = [1e2, 1e3, 1e4, 1e5, 1e6]
    L = ['# Timing on the real test matrices (%s): medians per κ over all three families' % tag, '',
         '| method | extremes | ' + ' | '.join('time %.0e' % k for k in KAPS) + ' | ' + ' | '.join('error %.0e' % k for k in KAPS) + ' |', '|---|---|' + '---|' * 10]
    for m in STY:
        for v in ('true', 'est', '-'):
            xs = [r for r in rows if r['method'] == m and r['extremes'] == v]
            if not xs:
                continue
            near = lambda r, k: abs(math.log10(r['kappa'] / k)) < 0.1  # noqa: E731
            L.append('| %s | %s | %s | %s |' % (m, v, ' | '.join('%.3g' % np.median([r['time_s'] for r in xs if near(r, k)]) if any(near(r, k) for r in xs) else '' for k in KAPS),
                                               ' | '.join('%.2e' % np.median([r['error'] for r in xs if near(r, k)]) if any(near(r, k) for r in xs) else '' for k in KAPS)))
    est = [r for r in rows if r['method'] == 'table' and r['extremes'] == 'est']
    L += ['', 'Lanczos (30 steps) estimates, relative error, median (max) over matrices: λmin %.2e (%.2e), λmax %.2e (%.2e)' % (
        np.median([abs(float(r['lmin_est_rel_err'])) for r in est]), max(abs(float(r['lmin_est_rel_err'])) for r in est),
        np.median([abs(float(r['lmax_est_rel_err'])) for r in est]), max(abs(float(r['lmax_est_rel_err'])) for r in est))]
    open(os.path.join(OUT, 'timing_real.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle')
    ap.add_argument('--run')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--tag', default='local')
    ap.add_argument('--limit', type=int, default=0, help='first N matrices only (smoke test)')
    a = ap.parse_args()
    if a.bundle:
        bundle(a.bundle)
    elif a.run:
        run(os.path.expanduser(a.run), a.tag, a.limit)
    else:
        report(a.tag)


if __name__ == '__main__':
    main()
