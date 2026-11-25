#!/usr/bin/env python
"""Main-plot data on all 12 kappa values (on-grid 1e2 to 1e5 and off-grid 10^(k + 0.22), 10^(k + 0.48)), dataset matrices
(T94, held-out, validation family bases; ridge shift as before), dense float32, every method in one run:
the selector table with nearest rows (the default) and interpolated, the table (interpolated), WK (median of seeds 8000
and 8100; norm-estimate scale seeded by the matrix's name, as in training), the 1024-term series, Chebyshev-PS and ISS at
10 products, float32 eigh. Error: relative Frobenius error of log A against the float64 eigendecomposition.

    python phase1_logm/tools/step2/offgrid_mainplot.py
Writes job_summary/2026-11-24/mainplot_12k.csv and mainplot_12k.md (medians per kappa, T94 + held-out and validation family).
"""
import csv
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offgrid_check as OG  # noqa: E402
import ft_eval as FE  # noqa: E402
import cheb_ps as CP  # noqa: E402
import iss_ns as ISS  # noqa: E402

FT, T, O, RD, RTB = OG.FT, OG.T, OG.O, OG.RD, OG.RTB
F64, F32 = torch.float64, torch.float32
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24')


def main():
    R, G = T.Table(os.path.join(OG.RT, 'table_R.json')), T.Table(os.path.join(OG.RT, 'table_G.json'))
    th = RTB.Theta()
    sel_n, sel_i = RTB.TabModel(OG.Nearest(R), OG.Nearest(G), th), RTB.TabModel(R, G, th)
    tab = T.Table()
    wk = [(m, dt) for _, (m, dt, _, s) in FE.E.load([os.path.join(O.E.ROOT, 'job_summary', '2026-11-12', 's2k_WK')], seeds=[8000, 8100]).items()]
    cfg10 = torch.load(RD.ISS_CONFIGS)['cfg_i'][10]
    rows = []
    for fam, b, path in OG.families():
        Cm = np.load(path)
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        for kap in [10 ** (k + d) for k in OG.DECADES for d in OG.OFFSETS]:
            lam_r = (w.max() - kap * w.min()) / (kap - 1)
            if lam_r <= 0:
                continue
            n = Cm.shape[0]
            top = w.max() + lam_r
            lam_n = np.sort((w + lam_r) / top)[::-1].copy()
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A = torch.tensor((Cm + lam_r * np.eye(n)) / top, device=dev, dtype=F32)
            A_s = A / 2
            l = torch.tensor(lam_n / 2.0)[None]
            e = {'selector table, nearest rows': O.dense_error(A_s, torch.stack(sel_n(l, coeff_only=True)[1], 1).double().cpu(), 2.0, L_ref, nref),
                 'selector table, interpolated': O.dense_error(A_s, torch.stack(sel_i(l, coeff_only=True)[1], 1).double().cpu(), 2.0, L_ref, nref),
                 'table, interpolated': O.dense_error(A_s, tab(torch.tensor([kap], dtype=F64)), 2.0, L_ref, nref)}
            on = abs(math.log10(kap) - round(math.log10(kap))) < 1e-9
            # the norm-estimate scale is seeded by the matrix's name: on-grid, the evaluations' own names (realistic_dense.matrices)
            name = ('%s_k%.0e' % (b, kap)) if on else ('%s_k%.3g' % (b, kap))
            s = RD.u_scale(name, 1.0)
            A_w = A / s
            lam_s = torch.tensor(lam_n.copy())[None] / s
            e['WK'] = float(np.median([O.dense_error(A_w, FE.coeffs(md, lam_s), s, L_ref, nref) for md in wk]))
            eye = torch.eye(n, device=dev, dtype=F32)
            rel = lambda L: float(np.linalg.norm(L.double().cpu().numpy() - L_ref) / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
            with torch.no_grad():
                e['series (1024 terms)'] = rel(ISS.series(eye - A_s, 1024, lambda x, y: x @ y, eye) + math.log(2.0) * eye)
                e['Chebyshev-PS (10)'] = rel(CP.log_cheb_matrix(A, float(lam_n[-1]), 1.0, 10))
                e['ISS (10)'] = rel(ISS.iss_apply(A_w, *cfg10, lambda x, y: x @ y, eye) + math.log(s) * eye)
                ww, VV = torch.linalg.eigh(A)
                e['eigh float32'] = rel((VV * torch.log(ww.clamp_min(1e-38))) @ VV.T)
            on = abs(math.log10(kap) - round(math.log10(kap))) < 1e-9
            for m, v in e.items():
                rows.append(dict(set=fam, base=b, kappa='%.4g' % kap, grid='on' if on else 'off', method=m, error='%.4e' % v))
            print('%-18s %-16s κ %.3g | %s' % (fam, b, kap, ' '.join('%s %.2e' % kv for kv in e.items())), flush=True)
            del A, A_s, A_w, eye
    with open(os.path.join(OUT, 'mainplot_12k.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    methods = list(dict.fromkeys(r['method'] for r in rows))
    kaps = sorted({float(r['kappa']) for r in rows})
    L = ['# Main-plot data on 12 κ (dataset matrices, dense float32): median relative error of log A', '',
         'Tool `phase1_logm/tools/step2/offgrid_mainplot.py`; per matrix `mainplot_12k.csv`. On-grid κ = 1e2 to 1e5 are table rows.', '']
    for g, fams in (('T94 + held-out', ('T94', 'held-out')), ('validation family', ('validation family',))):
        L += ['## %s' % g, '', '| κ | grid | matrices | ' + ' | '.join(methods) + ' |', '|---|---|---|' + '---|' * len(methods)]
        for k in kaps:
            x = [r for r in rows if r['set'] in fams and abs(float(r['kappa']) / k - 1) < 1e-6]
            if not x:
                continue
            nm = len({r['base'] + r['set'] for r in x})
            L.append('| %.3g | %s | %d | %s |' % (k, x[0]['grid'], nm, ' | '.join('%.2e' % np.median([float(r['error']) for r in x if r['method'] == m]) for m in methods)))
        L.append('')
    open(os.path.join(OUT, 'mainplot_12k.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
