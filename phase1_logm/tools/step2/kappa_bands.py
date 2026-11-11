#!/usr/bin/env python
"""Step 2's first runs by condition-number band and by size (head's requests 1 and 2, 10 November).

Each model is a step 2 plateau model (src/train_logm_step2.py), loaded from a folder with index.txt ("<model file>
<cluster run dir>/plateau_model.pth") and <name>_stdout.log beside it (its "Arguments" line gives the architecture).
It is scored as the trainer's held-out evaluation does, at the eigenvalue level:
  - spectra divided by 2 est, est = lambda_max u, u uniform in [0.5, 1.5] drawn with Generator seed 12345;
  - X = q1 exp(l1) from run_exact, in the training dtype (float32);
  - digits over s_1024 = -log10 r, r = e_rec / e_ser, both floored at n delta_f^2 (delta_f = 2^-20), as in the loss.
References on the same matrices, with the same floor, in float64: s_11 (the take-off and collapse line), and the
Chebyshev interpolant of log on the exact interval at degrees 11 and 36. A matrix is "worse than s_1024" when log r > 0
and "worse than s_11" when its floored error exceeds s_11's.

Chebyshev-equivalent degree: per matrix, the degree at which Chebyshev on the exact interval reaches the model's floored
error (interpolated in log degree between 11, 16, 23, 32, 45, 64, 90, 128, 181, 256; ">256" beyond), on up to 256
matrices per band of the dimension-1000 set. Where the model sits at the floor, it is the degree at which Chebyshev
reaches the floor.

Two sets, as step 1's Part D (condition_number.draw, both random sources reseeded, so no training draw repeats):
10,240 spectra of dimension 1000 (seed 20261110) and 2,048 at each training size (seeds 20261110 + size).

    python phase1_logm/tools/step2/kappa_bands.py [--models DIR] [--out MD] [--csv CSV]
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import QuadraticBackbone, run_exact  # noqa: E402
from utils.logm_loss import (DELTA_F, chebyshev_log, log_rec_error, log_reference_error, scale_factor)  # noqa: E402
from condition_number import draw  # noqa: E402

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LN10 = math.log(10)
BANDS = [(0, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, math.inf)]
SIZES = [100, 200, 500, 1000, 2000]
LARGE, PER_SIZE, SEED = 10240, 2048, 20261110
DEGREES = [11, 16, 23, 32, 45, 64, 90, 128, 181, 256]


def band_name(lo, hi):
    f = lambda x: ('%.0e' % x).replace('e+0', 'e')  # noqa: E731
    return 'below %s' % f(hi) if lo == 0 else ('above %s' % f(lo) if hi == math.inf else '%s to %s' % (f(lo), f(hi)))


def load_models(folder):
    """{short name: (model, dtype)} for every *_plateau_model.pth listed in index.txt."""
    listed = {}
    with open(os.path.join(folder, 'index.txt')) as f:
        for line in f:
            if line.strip():
                name, path = line.split(maxsplit=1)
                listed[name] = path.strip()
    models = {}
    for name in sorted(listed):
        stem = name[:-len('_plateau_model.pth')]
        with open(os.path.join(folder, stem + '_stdout.log')) as f:
            head = [next(f) for _ in range(3)]
        if not head[0].startswith('=====> Step 2 trainer'):
            raise SystemExit('%s is not a step 2 log' % stem)
        a = json.loads(re.search(r'Arguments: (\{.*\})', head[1]).group(1))
        dtype = torch.float32 if a['dtype'] == 'single' else torch.float64
        m = QuadraticBackbone(T=a['T'], hid_dim=a['hid_dim'], input_dim=a['input_dim'], mlp_block=a['mlp_block'],
                              transition=a['transition'], state_norm='exact', input_transform=a['input_transform'])
        m.load_state_dict(torch.load(os.path.join(folder, name), map_location='cpu'))
        short = '%s %d' % (a['transition'][0], a['seed'])        # "q 8000", "l 6000"
        models[short] = (m.to(device=device, dtype=dtype).eval(), dtype)
    return models


def scaled(lam):
    """As the trainer's test set: divided by 2 lambda_max u, u from Generator seed 12345."""
    return lam / scale_factor(lam[:, :1].cpu(), 0.5, torch.Generator().manual_seed(12345))


def model_log_e(model, dtype, lam, chunk=512):
    """log of the model's floored error per matrix (natural log), and the per-eigenvalue X (float64), in chunks."""
    out = []
    with torch.no_grad():
        for c in lam.split(chunk):
            c = c.to(device=device, dtype=dtype)
            mask = torch.ones_like(c)
            _, coeffs, _ = model(c, coeff_only=True)
            q1, l1, _ = run_exact(c, coeffs, mask)
            le = log_rec_error(q1, l1, c, mask).double()
            out.append(torch.maximum(le, torch.full_like(le, math.log(c.shape[1] * DELTA_F ** 2))).cpu())
    return torch.cat(out)


def cheb_log_e(lam, deg, chunk=1024):
    out = []
    for c in lam.split(chunk):
        c = c.to(device=device, dtype=torch.float64)
        e = ((chebyshev_log(c, c[:, -1:], c[:, :1], deg) - torch.log(c)) ** 2).sum(1)
        out.append(torch.log(torch.maximum(e, torch.full_like(e, c.shape[1] * DELTA_F ** 2))).cpu())
    return torch.cat(out)


def ls_log_e(lam, deg, chunk=256):
    """The discrete least-squares polynomial of degree deg fitted to log at the matrix's own eigenvalues, with equal
    weights as in e_rec: the smallest e_rec any polynomial of that degree reaches on that matrix (float64, Chebyshev
    basis on the exact interval; floored as the others)."""
    out = []
    for c in lam.split(chunk):
        c = c.to(device=device, dtype=torch.float64)
        lo, hi = c[:, -1:], c[:, :1]
        x = (2 * c - lo - hi) / (hi - lo)
        V = [torch.ones_like(x), x]
        for _ in range(2, deg + 1):
            V.append(2 * x * V[-1] - V[-2])
        V = torch.stack(V[:deg + 1], dim=2)                                  # (batch, n, deg+1)
        y = torch.log(c).unsqueeze(2)
        coef = torch.linalg.lstsq(V, y).solution
        e = ((V @ coef - y) ** 2).sum((1, 2))
        out.append(torch.log(torch.maximum(e, torch.full_like(e, c.shape[1] * DELTA_F ** 2))).cpu())
    return torch.cat(out)


def series_log_e(lam, m, chunk=1024):
    return torch.cat([log_reference_error(c.to(device), torch.ones_like(c, device=device), m).cpu() for c in lam.split(chunk)])


def cheb_equivalent(lam, log_e_model):
    """Per matrix, the Chebyshev degree on the exact interval that reaches the model's error (log-degree interpolation);
    inf beyond the last degree."""
    E = torch.stack([cheb_log_e(lam, d) for d in DEGREES], dim=1)          # (n, degrees), decreasing in degree mostly
    out = []
    for i in range(lam.shape[0]):
        target, row, deg = log_e_model[i].item(), E[i].tolist(), float('inf')
        for j, v in enumerate(row):
            if v <= target + 1e-9:
                if j == 0:
                    deg = DEGREES[0] if v >= target - 1e-9 else float('nan')    # nan: worse than degree 11
                else:
                    t = (row[j - 1] - target) / (row[j - 1] - v)
                    deg = math.exp(math.log(DEGREES[j - 1]) + t * (math.log(DEGREES[j]) - math.log(DEGREES[j - 1])))
                break
        out.append(deg)
    return torch.tensor(out, dtype=torch.float64)


def evaluate(lam_raw, models):
    """Per matrix: kappa, size, and log e for every method and model (natural log)."""
    lam = scaled(lam_raw)
    rows = {'kappa': (lam[:, 0] / lam[:, -1]), 'size': torch.full((lam.shape[0],), float(lam.shape[1]))}
    rows['ser'] = series_log_e(lam, 1024)
    rows['s_11'] = series_log_e(lam, 11)
    for d in (11, 36):
        rows['Chebyshev %d' % d] = cheb_log_e(lam, d)
    for d in (11, 36):
        rows['LS %d' % d] = ls_log_e(lam, d)
    for name, (m, dt) in models.items():
        rows[name] = model_log_e(m, dt, lam)
    return lam, rows


def fmt(x, nd=2):
    return '-' if x != x else ('%.*f' % (nd, x))


def pct(k, n):
    return '-' if n == 0 else ('%d (%.1f%%)' % (k, 100.0 * k / n) if k else '0')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_kappa_bands.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_kappa_bands.csv'))
    ap.add_argument('--large', type=int, default=LARGE)
    ap.add_argument('--per_size', type=int, default=PER_SIZE)
    a = ap.parse_args()
    torch.manual_seed(0)
    models = load_models(a.models)
    names = list(models)
    refs = ['s_11', 'Chebyshev 11', 'Chebyshev 36', 'LS 11', 'LS 36']
    lines = ['# Step 2, first runs: by condition-number band and by size', '',
             'LS d: the least-squares polynomial of degree d fitted to log at each matrix\'s own eigenvalues, equal weights '
             '(the smallest e_rec of any polynomial of degree d on that matrix; it uses the whole spectrum).', '',
             'Tool: `phase1_logm/tools/step2/kappa_bands.py`. Models: `%s` (%s). Digits over s_1024 = -log10 r, both '
             'errors floored at n delta_f^2 (delta_f = 2^-20); references in float64 on the exact interval, models in '
             'their training dtype. Bands of the condition number kappa.' % (os.path.relpath(a.models, ROOT).replace('\\', '/'),
                                                                               ', '.join(names)), '']
    sets = {'dimension 1000, %d spectra (seed %d)' % (a.large, SEED): [draw(SEED, a.large, 1000)],
            'training sizes, %d each (seeds %d + size)' % (a.per_size, SEED): [draw(SEED + d, a.per_size, d) for d in SIZES]}
    csv_rows = []
    for set_name, parts in sets.items():
        print('set:', set_name, flush=True)
        R, lams = {}, []
        for lam_raw in parts:
            lam, rows = evaluate(lam_raw, models)
            lams.append(lam)
            for k, v in rows.items():
                R.setdefault(k, []).append(v)
        R = {k: torch.cat(v) for k, v in R.items()}
        kappa, size, ser = R['kappa'], R['size'], R['ser']
        digits = {k: (-(R[k] - ser) / LN10) for k in refs + names}
        for i in range(kappa.numel()):
            csv_rows.append([set_name.split(',')[0], int(size[i]), '%.6g' % kappa[i]] + ['%.6g' % digits[k][i] for k in refs + names])
        groups = [(band_name(lo, hi), (kappa >= lo) & (kappa < hi)) for lo, hi in BANDS] + [('all', torch.ones_like(kappa, dtype=torch.bool))]

        lines += ['## %s' % set_name, '', '### Digits over s_1024, mean / median', '',
                  '| kappa band | matrices | ' + ' | '.join(refs + names) + ' |', '|---|---|' + '---|' * len(refs + names)]
        for g, sel in groups:
            n = int(sel.sum())
            cells = ['%s / %s' % (fmt(digits[k][sel].mean().item()), fmt(digits[k][sel].median().item())) if n else '-' for k in refs + names]
            lines.append('| %s | %d | %s |' % (g, n, ' | '.join(cells)))
        lines += ['', '### Worse than s_1024 (log r > 0), and worse than s_11 (models)', '',
                  '| kappa band | matrices | ' + ' | '.join('%s, s_1024' % k for k in refs + names) + ' | ' +
                  ' | '.join('%s, s_11' % k for k in names) + ' |', '|---|---|' + '---|' * (len(refs) + 2 * len(names))]
        for g, sel in groups:
            n = int(sel.sum())
            c1 = [pct(int((digits[k][sel] < 0).sum()), n) for k in refs + names]
            c2 = [pct(int((R[k][sel] > R['s_11'][sel]).sum()), n) for k in names]
            lines.append('| %s | %d | %s |' % (g, n, ' | '.join(c1 + c2)))
        if len(parts) > 1:
            lines += ['', '### Worse than s_1024, by size (all bands)', '',
                      '| size | matrices | ' + ' | '.join(refs + names) + ' |', '|---|---|' + '---|' * len(refs + names)]
            for d in SIZES:
                sel = size == d
                n = int(sel.sum())
                lines.append('| %d | %d | %s |' % (d, n, ' | '.join(pct(int((digits[k][sel] < 0).sum()), n) for k in refs + names)))
            lines += ['', '### Worse than s_1024, by size and band (models: the range over seeds)', '',
                      '| size | ' + ' | '.join(band_name(lo, hi) for lo, hi in BANDS) + ' |', '|---|' + '---|' * len(BANDS)]
            for d in SIZES:
                cells = []
                for lo, hi in BANDS:
                    sel = (size == d) & (kappa >= lo) & (kappa < hi)
                    n = int(sel.sum())
                    if n == 0:
                        cells.append('-')
                        continue
                    sh = [100.0 * int((digits[k][sel] < 0).sum()) / n for k in names]
                    cells.append('%.1f to %.1f%% of %d' % (min(sh), max(sh), n))
                lines.append('| %d | %s |' % (d, ' | '.join(cells)))
        else:
            lam = lams[0]
            lines += ['', '### Chebyshev-equivalent degree, median (up to 256 matrices per band)', '',
                      '| kappa band | matrices | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
            g = torch.Generator().manual_seed(1)
            for lo, hi in BANDS:
                idx = torch.nonzero((kappa >= lo) & (kappa < hi)).squeeze(1)
                if idx.numel() == 0:
                    continue
                idx = idx[torch.randperm(idx.numel(), generator=g)[:256]]
                cells = []
                for k in names:
                    eq = cheb_equivalent(lam[idx], R[k][idx])
                    eq = torch.where(torch.isnan(eq), torch.zeros_like(eq), eq)       # worse than degree 11 counts low
                    med = eq.median().item()
                    cells.append('>256' if med == math.inf else ('<11' if med == 0 else '%.0f' % med))
                lines.append('| %s | %d | %s |' % (band_name(lo, hi), idx.numel(), ' | '.join(cells)))
        lines.append('')
        print('\n'.join(lines[-60:]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(a.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'size', 'kappa'] + ['digits ' + k for k in refs + names])
        w.writerows(csv_rows)
    print('wrote', a.out, 'and', a.csv)


if __name__ == '__main__':
    main()
