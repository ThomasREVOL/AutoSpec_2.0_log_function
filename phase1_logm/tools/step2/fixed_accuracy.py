#!/usr/bin/env python
"""Products needed to reach a given accuracy, by condition-number band (Oleg, meeting of 10 November; task
sessions/tasks/2026-11-10_fixed_accuracy.md, part 1; results in phase1_logm/results/step2_fixed_accuracy.md).

Accuracy: the relative Frobenius error ||X - log A||_F / ||log A||_F of the original matrix's logarithm, computed at the
eigenvalues: sqrt(sum_i (X(lambda_i / c) + log c - log lambda_i)^2) / sqrt(sum_i (log lambda_i)^2), c = 2 est.
The generator's spectra have lambda_max = 1.

Methods (the classical ones in float64, the learned ones in their training dtype, float32):
  - ISS-NS: iss_ns.py's configurations (i) at budgets 10 to 160 (job_summary/2026-11-10/step2_iss_ns_configs.pt);
  - series s_m: its truncation error, the tail sum_{i>m} b^i / i = b^{m+1}/(m+1) int_0^inf e^{-z} / (1 - b e^{-z/(m+1)})
    dz by Gauss-Laguerre (checked against direct sums at start);
  - Chebyshev interpolation of log on the exact interval: coefficients by FFT (DCT-II), Clenshaw at the eigenvalues;
    a matrix is no longer evaluated once its error is below the smallest target (its later errors are taken as that
    value, Chebyshev interpolation of log converging monotonically in practice);
  - least squares at the eigenvalues (an oracle, the whole spectrum): the residual of log after projection on the
    polynomials of degree d (Householder QR of the Chebyshev-basis Vandermonde), on --ls_per_band matrices per band;
    degree n - 1 or more interpolates, error 0;
  - the learned quadratic models (index.txt of --models, names starting with "q").
Products: a polynomial of degree d costs min(d - 1, Paterson-Stockmeyer); with p products the largest degree is
max_s s (p - s + 2). The series, Chebyshev and least squares are evaluated on LADDER of product counts.
Criterion: per band, the smallest count at which at least half of the band's matrices reach the target; over the set,
the smallest at which at least 99.9% do.

    python phase1_logm/tools/step2/fixed_accuracy.py [--models DIR] [--out MD]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import run_exact  # noqa: E402
from utils.logm_loss import log_rec_error, series_sq_error  # noqa: E402
from condition_number import draw  # noqa: E402
import kappa_bands as KB  # noqa: E402
import iss_ns as ISS  # noqa: E402

device = KB.device
F64 = torch.float64
TARGETS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
LADDER = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100, 120, 140,
          160, 200, 250, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]
CHEB_MAX_P = 300
LAG_Z, LAG_W = np.polynomial.laguerre.laggauss(64)


def deg_max(p):
    return max(s * (p - s + 2) for s in range(1, p + 2))


# --------------------------------------------------------------------------------------------- per-method errors

def series_tail_sq_sum(lam, m, chunk=256):
    """sum_i tail_m(lambda_i)^2 per matrix, float64, the exact truncation error of s_m (Gauss-Laguerre)."""
    out = []
    for c in lam.split(chunk):
        c = c.to(device=device, dtype=F64)
        pref = torch.exp((m + 1) * torch.log1p(-c)) / (m + 1)
        g = torch.zeros_like(c)
        for z, w in zip(LAG_Z, LAG_W):
            y = z / (m + 1)
            g += w / (-math.expm1(-y) + c * math.exp(-y))          # 1 - b e^{-y}, b = 1 - lambda, without cancellation
        out.append(((pref * g) ** 2).sum(1).cpu())
    return torch.cat(out)


def check_series():
    """The quadrature against the tabulated direct sums (logm_loss.series_sq_error) at m = 11, 36, 1024."""
    lam = torch.logspace(-6, 0, 2001, dtype=F64)[:-1].unsqueeze(0)
    worst = 0.0
    for m in (11, 36, 1024):
        t_q = series_tail_sq_sum(lam.T.contiguous(), m).sqrt()                 # one eigenvalue per "matrix"
        t_d = series_sq_error(lam[0], m).sqrt()
        ok = (t_d > 1e-12) & ((m + 1) * lam[0] >= 1.0)
        worst = max(worst, ((t_q[ok] - t_d[ok]).abs() / t_d[ok]).max().item())
    return worst


def cheb_coeffs(lo, hi, d):
    """Chebyshev interpolant of log on [lo, hi] of degree d (d + 1 first-kind nodes), by DCT-II via the FFT. (B, d+1)."""
    N = d + 1
    j = torch.arange(N, dtype=F64, device=lo.device)
    t = lo + (hi - lo) * (torch.cos(math.pi * (j + 0.5) / N) + 1) / 2
    f = torch.log(t)
    V = torch.fft.fft(torch.cat([f, f.flip(1)], dim=1), dim=1)[:, :N]
    k = torch.arange(N, dtype=F64, device=lo.device)
    c = (torch.exp(-1j * math.pi * k / (2 * N)) * V).real / N
    c[:, 0] = c[:, 0] / 2
    return c


def clenshaw(lam, lo, hi, c):
    x = (2 * lam - lo - hi) / (hi - lo)
    b1 = torch.zeros_like(lam)
    b2 = torch.zeros_like(lam)
    for k in range(c.shape[1] - 1, 0, -1):
        b1, b2 = 2 * x * b1 - b2 + c[:, k:k + 1], b1
    return x * b1 - b2 + c[:, :1]


def chebyshev_errors(lam, logn, ladder, chunk=2048):
    """Relative error per ladder point and matrix, (len(ladder), matrices), with early stopping below min(TARGETS)."""
    nm = lam.shape[0]
    err = torch.full((len(ladder), nm), float('nan'), dtype=F64)
    active = torch.ones(nm, dtype=torch.bool)
    last = torch.full((nm,), float('inf'), dtype=F64)
    for li, p in enumerate(ladder):
        d = deg_max(p)
        idx = torch.nonzero(active).squeeze(1)
        for part in idx.split(chunk):
            c = lam[part].to(device=device, dtype=F64)
            lo, hi = c[:, -1:], c[:, :1]
            X = clenshaw(c, lo, hi, cheb_coeffs(lo, hi, d))
            e = ((X - torch.log(c)) ** 2).sum(1).sqrt().cpu() / logn[part]
            last[part] = e
        err[li] = last
        active &= ~(last < min(TARGETS) / 2)
        if not active.any():
            err[li + 1:] = last
            break
    return err


def ls_errors(lam, logn, ladder):
    """Least-squares relative error per ladder point and matrix (oracle), monotone in the degree; 0 from degree n - 1."""
    nm, n = lam.shape
    err = torch.zeros((len(ladder), nm), dtype=F64)
    for i in range(nm):
        c = lam[i].to(device=device, dtype=F64)
        lo, hi = c[-1], c[0]
        x = (2 * c - lo - hi) / (hi - lo)
        y = torch.log(c)
        for li, p in enumerate(ladder):
            d = deg_max(p)
            if d + 1 >= n:
                err[li:, i] = 0.0
                break
            V = [torch.ones_like(x), x]
            for _ in range(2, d + 1):
                V.append(2 * x * V[-1] - V[-2])
            Q, _ = torch.linalg.qr(torch.stack(V[:d + 1], dim=1))
            r = y - Q @ (Q.T @ y)
            err[li, i] = r.norm().item() / logn[i].item()
            if err[li, i] < min(TARGETS) / 2:
                err[li:, i] = err[li, i]
                break
    return err


def iss_errors(lam, logn, cfg_i):
    out = []
    for b in sorted(cfg_i):
        seq, m = cfg_i[b]
        e = []
        for c in lam.split(512):
            X = ISS.iss_eig(c, seq, m, F64)
            e.append(((X - torch.log(c.to(device=device, dtype=F64))) ** 2).sum(1).sqrt().cpu())
        out.append(torch.cat(e) / logn)
    return torch.stack(out)


def model_errors(model, dtype, lam, logn, chunk=512):
    out = []
    with torch.no_grad():
        for c in lam.split(chunk):
            c = c.to(device=device, dtype=dtype)
            mask = torch.ones_like(c)
            _, coeffs, _ = model(c, coeff_only=True)
            q1, l1, _ = run_exact(c, coeffs, mask)
            out.append(torch.exp(0.5 * log_rec_error(q1, l1, c, mask).double()).cpu())
    return torch.cat(out) / logn


# --------------------------------------------------------------------------------------------- tables

def needed(err, costs, sel, share):
    """The smallest cost whose share of matrices (in sel) with error <= target is >= share, per target."""
    out = []
    for t in TARGETS:
        hit = None
        for li, c in enumerate(costs):
            if (err[li, sel] <= t).double().mean().item() >= share:
                hit = c
                break
        out.append(hit)
    return out


def fmt_cost(c, cap):
    return '> %d' % cap if c is None else '%d' % c


def evaluate_set(lam_raw, models, cfg_i, ls_per_band, ladder):
    lam = KB.scaled(lam_raw)
    scale = lam_raw[:, 0] / lam[:, 0]                                  # 2 est
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    res = {'kappa': kappa, 'n': lam.shape[1]}
    t0 = time.time()
    res['iss'] = iss_errors(lam, logn, cfg_i)
    print('  ISS %.0f s' % (time.time() - t0), flush=True)
    t0 = time.time()
    res['series'] = torch.stack([series_tail_sq_sum(lam, deg_max(p)).sqrt() / logn for p in ladder])
    print('  series %.0f s' % (time.time() - t0), flush=True)
    t0 = time.time()
    cl = [p for p in ladder if p <= CHEB_MAX_P]
    res['cheb'] = chebyshev_errors(lam, logn, cl)
    print('  Chebyshev %.0f s' % (time.time() - t0), flush=True)
    # least squares: a subsample per band
    g = torch.Generator().manual_seed(5)
    sub = []
    for lo, hi in KB.BANDS:
        idx = torch.nonzero((kappa >= lo) & (kappa < hi)).squeeze(1)
        sub.append(idx[torch.randperm(idx.numel(), generator=g)[:ls_per_band]])
    sub = torch.cat(sub)
    t0 = time.time()
    res['ls_idx'] = sub
    res['ls'] = ls_errors(lam[sub], logn[sub], cl)
    print('  least squares %.0f s (%d matrices)' % (time.time() - t0, sub.numel()), flush=True)
    res['models'] = {k: model_errors(m, dt, lam, logn) for k, (m, dt) in models.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--iss_configs', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_fixed_accuracy.md'))
    ap.add_argument('--ls_per_band', type=int, default=32)
    ap.add_argument('--large', type=int, default=KB.LARGE)
    ap.add_argument('--per_size', type=int, default=KB.PER_SIZE)
    a = ap.parse_args()

    worst = check_series()
    # the FFT coefficients against kappa_bands' (direct) Chebyshev at degree 36
    lam_c = KB.scaled(draw(KB.SEED + 7, 8, 300)).to(device)
    lo, hi = lam_c[:, -1:], lam_c[:, :1]
    d_fft = (clenshaw(lam_c, lo, hi, cheb_coeffs(lo, hi, 36)) - KB.chebyshev_log(lam_c, lo, hi, 36)).abs().max().item()
    print('series quadrature vs direct sums: worst relative error %.1e; Chebyshev FFT vs direct: %.1e' % (worst, d_fft))

    cfg_i = torch.load(a.iss_configs)['cfg_i']
    iss_costs = [ISS.cost(*cfg_i[b]) for b in sorted(cfg_i)]
    models = {k: v for k, v in KB.load_models(a.models).items() if k.startswith('q')}
    names = list(models)
    sets = {'dimension 1000, %d spectra (seed %d)' % (a.large, KB.SEED): draw(KB.SEED, a.large, 1000),
            'training sizes, %d each (seeds %d + size)' % (a.per_size, KB.SEED): [draw(KB.SEED + d, a.per_size, d) for d in KB.SIZES]}
    lines = ['# Step 2 at fixed accuracy: products needed per method', '',
             'Tool: `phase1_logm/tools/step2/fixed_accuracy.py`. Relative Frobenius error of log A (lambda_max = 1). Series '
             'quadrature against direct sums: worst relative error %.1e; Chebyshev by FFT against the direct sum: %.1e. '
             'Classical methods in float64, learned models in float32.' % (worst, d_fft), '']
    cl = [p for p in LADDER if p <= CHEB_MAX_P]
    for set_name, raw in sets.items():
        print('set:', set_name, flush=True)
        parts = raw if isinstance(raw, list) else [raw]
        R = [evaluate_set(p, models, cfg_i, a.ls_per_band if len(parts) == 1 else max(4, a.ls_per_band // 4), LADDER) for p in parts]
        kappa = torch.cat([r['kappa'] for r in R])
        offs = np.cumsum([0] + [r['kappa'].numel() for r in R])
        iss = torch.cat([r['iss'] for r in R], dim=1)
        ser = torch.cat([r['series'] for r in R], dim=1)
        cheb = torch.cat([r['cheb'] for r in R], dim=1)
        ls = torch.cat([r['ls'] for r in R], dim=1)
        ls_kappa = torch.cat([r['kappa'][r['ls_idx']] for r in R])
        mods = {k: torch.cat([r['models'][k] for r in R]) for k in names}
        groups = [(KB.band_name(lo, hi), (kappa >= lo) & (kappa < hi), (ls_kappa >= lo) & (ls_kappa < hi)) for lo, hi in KB.BANDS]
        tg = ' | '.join('%g' % t for t in TARGETS)
        lines += ['## %s' % set_name, '']
        for title, err, costs, cap, which in [('ISS-NS (configurations of part A)', iss, iss_costs, 160, 0),
                                              ('Truncated series s_m (Paterson-Stockmeyer)', ser, LADDER, LADDER[-1], 0),
                                              ('Chebyshev on the exact interval (true lambda_min, lambda_max)', cheb, cl, CHEB_MAX_P, 0),
                                              ('Least squares at the eigenvalues (oracle: whole spectrum; %d per band)' % a.ls_per_band, ls, cl, CHEB_MAX_P, 1)]:
            lines += ['### %s: products for the median matrix of the band' % title, '',
                      '| kappa band | matrices | ' + tg + ' |', '|---|---|' + '---|' * len(TARGETS)]
            for g, sel, lsel in groups:
                s = lsel if which else sel
                if int(s.sum()) == 0:
                    continue
                lines.append('| %s | %d | %s |' % (g, int(s.sum()), ' | '.join(fmt_cost(c, cap) for c in needed(err, costs, s, 0.5))))
            if not which:
                allsel = torch.ones_like(kappa, dtype=torch.bool)
                lines.append('| **all but 0.1%%** | %d | %s |' % (kappa.numel(), ' | '.join(fmt_cost(c, cap) for c in needed(err, costs, allsel, 0.999))))
            lines.append('')
        lines += ['### Learned quadratic models (10 products): median relative error per band, and the targets met', '',
                  '| kappa band | matrices | ' + ' | '.join(names) + ' | targets met by all 4 (median matrix) |',
                  '|---|---|' + '---|' * (len(names) + 1)]
        for g, sel, _ in groups:
            if int(sel.sum()) == 0:
                continue
            meds = [mods[k][sel].median().item() for k in names]
            met = [t for t in TARGETS if max(meds) <= t]
            lines.append('| %s | %d | %s | %s |' % (g, int(sel.sum()), ' | '.join('%.1e' % v for v in meds),
                                                    ', '.join('%g' % t for t in met) or 'none'))
        q999 = [torch.quantile(mods[k], 0.999).item() for k in names]
        lines.append('| **99.9th percentile, all** | %d | %s | %s |' % (kappa.numel(), ' | '.join('%.1e' % v for v in q999),
                                                                        ', '.join('%g' % t for t in TARGETS if max(q999) <= t) or 'none'))
        lines.append('')
        # the products each method needs to reach the learned models' own accuracy in each band (target = the median over
        # the 4 seeds of their band medians)
        lines += ['### Products needed to reach the learned models\' own accuracy (median matrix of the band)', '',
                  '| kappa band | learned error (10 products) | ISS-NS | Chebyshev, exact interval | least squares (oracle) | series s_m |',
                  '|---|---|---|---|---|---|']
        for g, sel, lsel in groups:
            if int(sel.sum()) == 0:
                continue
            t = float(np.median([mods[k][sel].median().item() for k in names]))
            cells = []
            for err, costs, cap, s in [(iss, iss_costs, 160, sel), (cheb, cl, CHEB_MAX_P, sel), (ls, cl, CHEB_MAX_P, lsel),
                                       (ser, LADDER, LADDER[-1], sel)]:
                hit = None
                if int(s.sum()):
                    for li, c in enumerate(costs):
                        if (err[li, s] <= t).double().mean().item() >= 0.5:
                            hit = c
                            break
                cells.append(fmt_cost(hit, cap) if int(s.sum()) else '-')
            lines.append('| %s | %.1e | %s |' % (g, t, ' | '.join(cells)))
        lines.append('')
        print('\n'.join(lines[-60:]), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
