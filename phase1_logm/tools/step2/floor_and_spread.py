#!/usr/bin/env python
"""Two measurements before step 2's first runs (head, 9 November; DESIGN_STEP2_draft section 3):

1. delta_f, the float32 floor of the reference: per eigenvalue, the root-mean-square error a polynomial approximation of
   log reaches in float32 when it is as accurate as float64 allows. Measured as step 1's NEU_FLOOR was: a high-degree
   Chebyshev interpolant of log on each spectrum's exact interval, coefficients in float64, evaluated in float32
   (Clenshaw), on easy spectra (small kappa), against log in float64. Also shown: the error of log lambda itself
   rounded to float32 (the target's own rounding), and the s_1024 error by kappa band, to see where the floor acts.
2. The spread of r = e_rec / e_ser (the reference s_1024, floored) over training-like spectra, for methods of known
   quality: the series s_11, Chebyshev interpolants of degree 11 and 36 on the exact interval, and the untrained step 2
   network (seeds 8000 to 8300, log input, exact). If log10 r spans many decades across matrices, a loss linear in r
   would be dominated by a few matrices: this bears on log r against r in the loss.

Spectra: generate_linsolve at the five training sizes, scaled as in training (src/utils/logm_loss.py, scale_factor).

    python phase1_logm/tools/step2/floor_and_spread.py [--per_size 256] [--out MD]
"""
import argparse
import math
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.logm_loss import (MATCHED_TERMS, REFERENCE_TERMS, log_reference_error, scale_factor,  # noqa: E402
                             series_sq_error)
from model.logm_model import QuadraticBackbone, run_exact  # noqa: E402

SIZES = [100, 200, 500, 1000, 2000]
BANDS = [1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e7]


def cheb_coeffs(lo, hi, deg):
    """Chebyshev interpolation coefficients of log on [lo, hi], float64, (batch, deg + 1)."""
    j = torch.arange(deg + 1, dtype=torch.float64)
    nodes = torch.cos(math.pi * (j + 0.5) / (deg + 1))
    t = lo + (hi - lo) * (nodes + 1) / 2
    basis = torch.cos(j.unsqueeze(1) * math.pi * (j + 0.5) / (deg + 1))
    c = 2.0 / (deg + 1) * torch.log(t) @ basis.T
    c[:, 0] = c[:, 0] / 2
    return c


def clenshaw(c, lam, lo, hi):
    """Evaluate the Chebyshev series c at lam, in lam's dtype."""
    c = c.to(lam.dtype)
    x = (2 * lam - lo - hi) / (hi - lo)
    b1, b2 = torch.zeros_like(lam), torch.zeros_like(lam)
    for k in range(c.shape[1] - 1, 0, -1):
        b1, b2 = 2 * x * b1 - b2 + c[:, k:k + 1], b1
    return x * b1 - b2 + c[:, :1]


def spectra(per_size, seed=20261109):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    out = []
    for n in SIZES:
        s = generate_linsolve(num_batches=1, batch_size=per_size, dim=n, dtype=torch.float64).reshape(-1, n)
        lam = s / scale_factor(s[:, :1], generator=gen)
        out.append(lam)
    return out


def band_of(kappa):
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        if lo <= kappa < hi:
            return '%g to %g' % (lo, hi)
    return '%g and above' % BANDS[-1]


def quant(x, qs=(0.0, 0.1, 0.5, 0.9, 1.0)):
    x = torch.as_tensor(x, dtype=torch.float64)
    return ['%.3g' % v for v in torch.quantile(x, torch.tensor(qs, dtype=torch.float64)).tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_size', type=int, default=256)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step2_floor_measured.md'))
    a = ap.parse_args()
    sets = spectra(a.per_size)
    lines = ['# Step 2: the float32 floor delta_f and the spread of r (measured by floor_and_spread.py)', '',
             '%d spectra per training size (%s), scaled as in training (largest eigenvalue in [1/3, 1]).' % (
                 a.per_size, ', '.join(map(str, SIZES))), '']

    # ---------------------------------------------------------------- 1. delta_f
    rows = {}
    for lam in sets:
        lo, hi = lam[:, -1:], lam[:, :1]
        kappa = (hi / lo).squeeze(1)
        y = torch.log(lam)
        target32 = torch.log(lam.float()).double()
        ser = series_sq_error(lam, REFERENCE_TERMS)
        for i in range(lam.shape[0]):
            b = band_of(kappa[i].item())
            rows.setdefault(b, {'cheb32': [], 'cheb64': [], 'target32': [], 's1024': [], 'n': 0})
            rows[b]['n'] += 1
        for deg in (60,):
            c = cheb_coeffs(lo, hi, deg)
            e32 = ((clenshaw(c, lam.float(), lo.float(), hi.float()).double() - y) ** 2).mean(dim=1).sqrt()
            e64 = ((clenshaw(c, lam, lo, hi) - y) ** 2).mean(dim=1).sqrt()
        et = ((target32 - y) ** 2).mean(dim=1).sqrt()
        es = ser.mean(dim=1).sqrt()
        for i in range(lam.shape[0]):
            b = band_of(kappa[i].item())
            rows[b]['cheb32'].append(e32[i].item())
            rows[b]['cheb64'].append(e64[i].item())
            rows[b]['target32'].append(et[i].item())
            rows[b]['s1024'].append(es[i].item())
    lines += ['## 1. The floor', '',
              'Per spectrum, the root-mean-square error per eigenvalue against log in float64. Chebyshev of degree 60 on '
              'the exact interval: in float64 it shows whether the degree suffices (the band is "easy" where it is far '
              'below float32\'s); in float32 it is the floor. Median (and 90th percentile) per band.', '',
              '| kappa band | spectra | Chebyshev 60, float64 | Chebyshev 60, float32 | log lambda rounded to float32 | s_1024 |',
              '|---|---|---|---|---|---|']
    order = sorted(rows, key=lambda b: float(b.split()[0]))
    for b in order:
        r = rows[b]
        med = lambda v: '%.2e (%.2e)' % tuple(torch.quantile(torch.tensor(v, dtype=torch.float64), torch.tensor([0.5, 0.9], dtype=torch.float64)).tolist())  # noqa: E731
        lines.append('| %s | %d | %s | %s | %s | %s |' % (b, r['n'], med(r['cheb64']), med(r['cheb32']), med(r['target32']), med(r['s1024'])))
    lines.append('')

    # ---------------------------------------------------------------- 2. the spread of r
    models = []
    for seed in (8000, 8100, 8200, 8300):
        torch.manual_seed(seed)
        m = QuadraticBackbone(T=10, hid_dim=16, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic',
                              state_norm='exact', input_transform='log').double()
        models.append(('untrained network, seed %d' % seed, m))
    methods = {'s_11': [], 'Chebyshev 11': [], 'Chebyshev 36': []}
    methods.update({name: [] for name, _ in models})
    kappas = []
    for lam in sets:
        mask = torch.ones_like(lam)
        log_e_ser = log_reference_error(lam, mask, REFERENCE_TERMS)
        lo, hi = lam[:, -1:], lam[:, :1]
        y = torch.log(lam)
        kappas += (hi / lo).squeeze(1).tolist()
        floor = mask.sum(1) * 0.0
        e11 = series_sq_error(lam, MATCHED_TERMS).sum(1)
        methods['s_11'] += ((torch.log(e11) - log_e_ser) / math.log(10)).tolist()
        for deg in (11, 36):
            x = clenshaw(cheb_coeffs(lo, hi, deg), lam, lo, hi)
            e = ((x - y) ** 2).sum(1)
            methods['Chebyshev %d' % deg] += ((torch.log(e.clamp_min(1e-300)) - log_e_ser) / math.log(10)).tolist()
        for name, m in models:
            with torch.no_grad():
                _, coeffs, _ = m(lam, coeff_only=True)
                q1, l1, _ = run_exact(lam, coeffs, mask)
            from utils.logm_loss import log_rec_error
            methods[name] += ((log_rec_error(q1, l1, lam, mask) - log_e_ser) / math.log(10)).tolist()
        del floor
    lines += ['## 2. The spread of log10 r over the spectra', '',
              'r = e_rec / e_ser against s_1024 floored at delta_f = 2^%d. Quantiles over the %d spectra (min, 10%%, median, '
              '90%%, max), then the median by kappa band.' % (round(math.log2(__import__('utils.logm_loss', fromlist=['DELTA_F']).DELTA_F)), len(kappas)), '',
              '| method | min | 10% | median | 90% | max |', '|---|---|---|---|---|---|']
    for name, v in methods.items():
        lines.append('| %s | %s |' % (name, ' | '.join(quant(v))))
    lines += ['', '| method | ' + ' | '.join(sorted({band_of(k) for k in kappas}, key=lambda b: float(b.split()[0]))) + ' |']
    bands = sorted({band_of(k) for k in kappas}, key=lambda b: float(b.split()[0]))
    lines.append('|---|' + '---|' * len(bands))
    lines.append('| (spectra) | ' + ' | '.join(str(sum(band_of(k) == b for k in kappas)) for b in bands) + ' |')
    for name, v in methods.items():
        cells = []
        for b in bands:
            sel = [x for x, k in zip(v, kappas) if band_of(k) == b]
            cells.append('%.3g' % torch.tensor(sel, dtype=torch.float64).median().item() if sel else '-')
        lines.append('| %s | %s |' % (name, ' | '.join(cells)))
    lines.append('')
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
