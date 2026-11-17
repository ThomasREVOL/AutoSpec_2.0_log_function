#!/usr/bin/env python
"""Part 2 of the oracle check (sessions/tasks/2026-11-15_oracle.md; results phase1_logm/results/step2_oracle.md): are the
realistic matrices' features inside the range training showed, at the same condition number?

Features, from the scaled eigenvalues lambda / (2 est) (descending):
  x10        the logs of the 5 largest and 5 smallest (the 5+5 input; its ends are the interval input);
  moments    log tr(A^k)/n, k = 1..4 (MomentBackbone.moments; C1, C2, WKM);
  quantiles  log lambda at the levels (j + 1/2)/8 (QuantileBackbone.moments; Q);
  ritz       the logs of the 8 Ritz values of 8 Lanczos steps, evaluation probe (RitzBackbone.moments, eval mode; R, and
             the first step of P and WKP).
Training reference: WK's mix, --per_size spectra per size (100, 200, 500, 1000, 2000) from the generator
(generate_linsolve) and as many from the kappa-matched realistic generator (realistic_spectra_matched), scaled by
2 lambda_max u, u uniform in [0.5, 1.5] (scale_factor, eps 0.5), as in training. CPU only.
Realistic matrices: T94's 25 (realistic_dense.py) and the 13 held-out (heldout_dense.py), scaled as in every evaluation
(u seeded by the name).
Per realistic matrix: its training neighbourhood |log10 kappa - log10 kappa_train| <= 0.25 (0.5, then 1.0, while fewer
than 200 spectra); per group, whether any feature lies outside the neighbourhood's 1st to 99th percentiles, and the share
of features outside; jointly, the nearest-neighbour distance in the 30 standardized features (neighbourhood mean and
standard deviation) against the neighbourhood's own leave-one-out nearest-neighbour distances: its percentile, and
whether it is above their 99th percentile.

    python phase1_logm/tools/step2/oracle_features.py [--per_size 600] [--out DIR]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
import realistic_dense as RD  # noqa: E402
import heldout_dense as HD  # noqa: E402
from model.logm_moments import MomentBackbone  # noqa: E402
from model.logm_features import QuantileBackbone, RitzBackbone  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.realistic_spectra_matched import generate_realistic_matched  # noqa: E402
from utils.logm_loss import scale_factor  # noqa: E402

F64 = torch.float64
GROUPS = {'x10': (0, 10), 'moments': (10, 14), 'quantiles': (14, 22), 'ritz': (22, 30)}
_MOM, _QUA, _RITZ = MomentBackbone(T=1, n_moments=4), QuantileBackbone(T=1, n_moments=8), RitzBackbone(T=1, n_moments=8).eval()


def features(lam):
    """(B, 30) features of scaled eigenvalues lam (B, n), float64, descending."""
    with torch.no_grad():
        x10 = torch.log(torch.cat([lam[:, :5], lam[:, -5:]], dim=1))
        return torch.cat([x10, _MOM.moments(lam), _QUA.moments(lam), _RITZ.moments(lam)], dim=1).double()


def training_reference(per_size, seed=20261115):
    gen_r, gen_u = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)
    feats, kaps, src = [], [], []
    for dim in (100, 200, 500, 1000, 2000):
        for name, lam in (('generator', generate_linsolve(num_batches=1, batch_size=per_size, dim=dim, dtype=F64)[0]),
                          ('realistic', generate_realistic_matched(1, per_size, dim, gen_r, dtype=F64)[0])):
            lam = lam / scale_factor(lam[:, :1], 0.5, gen_u)
            feats.append(features(lam))
            kaps.append(lam[:, 0] / lam[:, -1])
            src += [name] * lam.shape[0]
        print('training reference: size %d done' % dim, flush=True)
    return torch.cat(feats).numpy(), torch.log10(torch.cat(kaps)).numpy(), src


def realistic_set(work, matrices):
    out, cache = [], {}
    for name, base, lam_r in matrices(work):
        if base not in cache:
            cache = {base: np.clip(np.linalg.eigvalsh(np.load(os.path.join(work, base + '.npy'))), 0, None)}
        w = cache[base]
        lam_n = torch.tensor(np.sort((w + lam_r) / (w.max() + lam_r))[::-1].copy(), dtype=F64)
        lam_s = lam_n / RD.u_scale(name, 1.0)
        out.append((name, base, float(lam_n[0] / lam_n[-1]), features(lam_s[None])[0].numpy()))
    return out


def nn_dist(X, Y=None):
    """Nearest-neighbour distances: of each row of Y to X, or leave-one-out within X."""
    Xt = torch.tensor(X, dtype=F64)
    if Y is None:
        D = torch.cdist(Xt, Xt)
        D.fill_diagonal_(float('inf'))
        return D.min(1).values.numpy()
    return torch.cdist(torch.tensor(Y, dtype=F64), Xt).min(1).values.numpy()


def compare(F, LK, mats):
    recs = []
    for name, base, kappa, f in mats:
        lk = math.log10(kappa)
        for width in (0.25, 0.5, 1.0, 2.0):
            sel = np.abs(LK - lk) <= width
            if sel.sum() >= 200:
                break
        N = F[sel]
        lo, hi = np.percentile(N, 1, axis=0), np.percentile(N, 99, axis=0)
        out = (f < lo) | (f > hi)
        groups = {g: dict(any=bool(out[a:b].any()), share=float(out[a:b].mean())) for g, (a, b) in GROUPS.items()}
        mu, sd = N.mean(0), N.std(0) + 1e-12
        Z, z = (N - mu) / sd, (f - mu) / sd
        own = nn_dist(Z)
        d = float(nn_dist(Z, z[None])[0])
        recs.append(dict(name=name, base=base, kappa=kappa, neighbours=int(sel.sum()), width=width, groups=groups,
                         nn=d, nn_percentile=float((own < d).mean() * 100), nn_flag=bool(d > np.percentile(own, 99))))
    return recs


def report(recs, out_md):
    kaps = [1e2, 1e3, 1e4, 1e5, 1e6]
    L = ['# Oracle check, Part 2: realistic matrices\' features against the training range (WK\'s mix) at the same κ', '',
         'Tool: `phase1_logm/tools/step2/oracle_features.py`. A matrix is "outside" for a group when any of its features in '
         'that group is outside the 1st to 99th percentiles of the training spectra within ±0.25 decade of its κ (widened '
         'when fewer than 200). Joint: nearest-neighbour distance in the 30 standardized features, flagged above the '
         'neighbourhood\'s own 99th percentile.', '',
         '| test set | κ | matrices | x10 outside | moments outside | quantiles outside | Ritz outside | joint flagged | joint NN percentile (median) |',
         '|---|---|---|---|---|---|---|---|---|']
    for ts in ('T94', 'held-out'):
        for k in kaps + ['all']:
            s = [r for r in recs if r['set'] == ts and (k == 'all' or abs(r['kappa'] / k - 1) < 0.5)]
            if not s:
                continue
            cell = lambda g: '%d of %d' % (sum(r['groups'][g]['any'] for r in s), len(s))  # noqa: E731
            L.append('| %s | %s | %d | %s | %s | %s | %s | %d of %d | %.0f |' % (
                ts, k if k == 'all' else '%.0e' % k, len(s), cell('x10'), cell('moments'), cell('quantiles'), cell('ritz'),
                sum(r['nn_flag'] for r in s), len(s), float(np.median([r['nn_percentile'] for r in s]))))
    L += ['', '## Per matrix', '', '| matrix | κ | neighbours (width) | x10 | moments | quantiles | Ritz | NN percentile |',
          '|---|---|---|---|---|---|---|---|']
    for r in recs:
        g = r['groups']
        L.append('| %s | %.2g | %d (±%.2g) | %.0f%% | %.0f%% | %.0f%% | %.0f%% | %.0f%s |' % (
            r['name'], r['kappa'], r['neighbours'], r['width'], 100 * g['x10']['share'], 100 * g['moments']['share'],
            100 * g['quantiles']['share'], 100 * g['ritz']['share'], r['nn_percentile'], ' (flag)' if r['nn_flag'] else ''))
    open(out_md, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L[:20]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_size', type=int, default=600)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-15', 'oracle'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F, LK, src = training_reference(a.per_size)
    recs = []
    for ts, work, mats in (('T94', RD.WORK, RD.matrices), ('held-out', HD.WORK, HD.matrices)):
        for r in compare(F, LK, realistic_set(work, mats)):
            r['set'] = ts
            recs.append(r)
    # calibration: the same test on fresh spectra from the training mix itself (another seed), so the "outside" rates
    # of the realistic matrices can be read against the rate an in-distribution spectrum gets by chance
    Fc, LKc, srcc = training_reference(max(40, a.per_size // 10), seed=777)
    calib = compare(F, LK, [('calib %d' % i, srcc[i], float(10 ** LKc[i]), Fc[i]) for i in range(len(LKc))])
    for r in calib:
        r['set'] = 'calibration (training mix, fresh draw)'
    json.dump(dict(per_size=a.per_size, records=recs, calibration=calib), open(os.path.join(a.out, 'features.json'), 'w'),
              indent=1)
    report(recs, os.path.join(a.out, 'features.md'))
    L = ['', '## Calibration: the same test on %d fresh spectra of the training mix (half generator, half κ-matched realistic)' % len(calib),
         '', '| x10 outside | moments outside | quantiles outside | Ritz outside | joint flagged | joint NN percentile (median) |',
         '|---|---|---|---|---|---|',
         '| %s | %.0f |' % (' | '.join('%.0f%%' % (100 * np.mean([r['groups'][g]['any'] for r in calib])) for g in GROUPS)
                          + ' | %.0f%%' % (100 * np.mean([r['nn_flag'] for r in calib])),
                          float(np.median([r['nn_percentile'] for r in calib])))]
    for s in ('generator', 'realistic'):
        c = [r for r in calib if r['base'] == s]
        L.append('| %s only: %s | %.0f |' % (s, ' | '.join('%.0f%%' % (100 * np.mean([r['groups'][g]['any'] for r in c])) for g in GROUPS)
                                             + ' | %.0f%%' % (100 * np.mean([r['nn_flag'] for r in c])),
                                             float(np.median([r['nn_percentile'] for r in c]))))
    with open(os.path.join(a.out, 'features.md'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
