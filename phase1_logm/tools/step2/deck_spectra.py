#!/usr/bin/env python
"""Tuesday deck, item 2: normalized spectra of the training mix against the real test matrices.

Sources: the training mix's generator half (generate_linsolve) and κ-matched realistic half (generate_realistic_matched),
4,096 each at dimension 1000; T94 (25), held-out (13), validation family (12). Row 1, per κ group (1e2 to 1e6; training
spectra within 0.25 decade): sorted λ / λmax against the fraction i / n of the spectrum, median and 10 to 90% band per
source (log scale). Row 2: λ5 / λmax against the bulk position φ1 = −log(mean λ / λmax) / ln κ, every spectrum.
Ratios to λmax do not depend on the scaling.

    python phase1_logm/tools/step2/deck_spectra.py
Writes job_summary/2026-11-24/spectra.png and spectra.json (the medians).
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realistic_dense as RD  # noqa: E402
import heldout_dense as HD  # noqa: E402
import valfam_dense as VF  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.realistic_spectra_matched import generate_realistic_matched  # noqa: E402
from model.logm_stage3 import moment_features  # noqa: E402

OUT = os.path.join(RD.ROOT, 'job_summary', '2026-11-24')
KAPS = [1e2, 1e3, 1e4, 1e5, 1e6]
COL = {'training: generator': '#2a78d6', 'training: realistic shapes': '#eb6834', 'T94': '#1baf7a', 'held-out': '#6250d6', 'validation': '#e34948'}
GRID = np.linspace(0, 1, 200)


def real(work, mats):
    out, cache = [], {}
    for name, base, lam_r in mats:
        if base not in cache:
            cache = {base: np.clip(np.linalg.eigvalsh(np.load(os.path.join(work, base + '.npy'))), 0, None)}
        w = cache[base]
        out.append(np.sort(w + lam_r)[::-1] / (w.max() + lam_r))
    return out


def summary(spectra):
    """(phi1, lambda5 / lambda_max, kappa, curve on GRID) per spectrum."""
    rows = []
    for s in spectra:
        s = np.asarray(s, dtype=float)
        t = torch.tensor(s[None])
        rows.append((float(moment_features(t, None)[0, 0]), s[4] / s[0], s[0] / s[-1], np.interp(GRID, np.linspace(0, 1, len(s)), s / s[0])))
    return rows


def main():
    gen = generate_linsolve(num_batches=1, batch_size=4096, dim=1000, dtype=torch.float64)[0]
    rea = generate_realistic_matched(1, 4096, 1000, torch.Generator().manual_seed(5252), device='cpu', dtype=torch.float64)[0]
    src = {'training: generator': summary(gen.numpy()), 'training: realistic shapes': summary(rea.numpy()),
           'T94': summary(real(RD.WORK, RD.matrices(RD.WORK))), 'held-out': summary(real(HD.WORK, HD.matrices(HD.WORK))),
           'validation': summary(real(VF.WORK, VF.matrices(VF.WORK)))}
    fig, ax = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    med = {}
    for j, k in enumerate(KAPS):
        a, b = ax[0, j], ax[1, j]
        for name, rows in src.items():
            sel = [r for r in rows if abs(np.log10(r[2] / k)) < 0.25]
            if not sel:
                continue
            C = np.array([r[3] for r in sel])
            m = np.median(C, 0)
            med.setdefault(name, {})['%.0e' % k] = dict(n=len(sel), median_phi1=float(np.median([r[0] for r in sel])),
                                                        median_l5=float(np.median([r[1] for r in sel])))
            a.plot(GRID, m, color=COL[name], lw=2, label='%s (%d)' % (name, len(sel)))
            if len(sel) > 2:
                a.fill_between(GRID, np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0), color=COL[name], alpha=0.15, lw=0)
            b.scatter([r[0] for r in sel], [r[1] for r in sel], s=8 if 'training' in name else 40, color=COL[name], alpha=0.25 if 'training' in name else 0.9,
                      edgecolors='white', linewidths=0.5, label=name)
        a.set_yscale('log')
        a.set_title('κ = %.0e' % k)
        a.set_xlabel('fraction of the spectrum (i / n)')
        b.set_yscale('log')
        b.set_xlabel('bulk position φ1')
        for x in (a, b):
            x.grid(alpha=0.25, lw=0.5)
        if j == 0:
            a.set_ylabel('λ_i / λmax (median, 10 to 90%)')
            b.set_ylabel('λ5 / λmax')
    ax[0, 0].legend(fontsize=8, frameon=False)
    ax[1, 0].legend(fontsize=8, frameon=False, markerscale=1.5)
    fig.suptitle('Normalized spectra: training mix against the real test matrices', fontsize=14)
    fig.savefig(os.path.join(OUT, 'spectra.png'), dpi=130)
    json.dump(med, open(os.path.join(OUT, 'spectra.json'), 'w'), indent=1)
    print(json.dumps(med, indent=1))


if __name__ == '__main__':
    main()
