#!/usr/bin/env python
"""Off-grid check on the dataset matrices (design and hypotheses: phase1_logm/results/step2_pool.md, "Off-grid check").

The dataset matrices (T94, held-out, validation family bases; ridge shift as realistic_dense.matrices) rebuilt at
kappa = 10^(k + d), k = 2 to 5, d in {0 (on-grid, a table row), 0.22, 0.48 (0.02 from the nearest row)}. Methods, dense
float32, A rescaled to lambda_max 0.5 with its true lambda_max: the table interpolated and its nearest row; the selector
table (SEL-G) interpolated and with nearest rows; a table row fitted at that kappa (off-grid only: 128 mix spectra,
oracle_interval.shape_pool seed 111, from the interpolated coefficients, feature_table.fit_groups); Chebyshev-PS at 10
products (true interval); float32 eigh.

    python phase1_logm/tools/step2/offgrid_check.py
Writes job_summary/2026-11-24/offgrid.json and offgrid.md.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feature_table as FT  # noqa: E402
import realistic_table as RTB  # noqa: E402
import cheb_ps as CP  # noqa: E402

F64, F32 = torch.float64, torch.float32
T, I, O, VF, RD, HD = FT.T, FT.I, FT.O, FT.VF, FT.RD, FT.HD
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24')
OFFSETS = [0.0, 0.22, 0.48]
DECADES = [2, 3, 4, 5]
RT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-18', 'realistic_table')


class Nearest:
    """A table used at its nearest row (no interpolation)."""

    def __init__(self, tab):
        self.tab = tab

    def __call__(self, kappa):
        lk = torch.log10(torch.as_tensor(kappa, dtype=F64))
        j = torch.argmin((lk[:, None] - self.tab.lk[None]).abs(), 1)
        return self.tab(10 ** self.tab.lk[j])


def families():
    out = []
    for fam, work, bases in (('T94', RD.WORK, ['mnist_cov', 'cifar_cov', 'mnist_rbf', 'shampoo_L', 'shampoo_R']), ('held-out', HD.WORK, HD.BASES),
                             ('validation family', VF.WORK, VF.BASES)):
        for b in bases:
            p = os.path.join(work, b + '.npy')
            if os.path.exists(p):
                out.append((fam, b, p))
    return out


def main():
    tab = T.Table()
    R, G = T.Table(os.path.join(RT, 'table_R.json')), T.Table(os.path.join(RT, 'table_G.json'))
    th = RTB.Theta.__new__(RTB.Theta)
    rows = json.load(open(os.path.join(RT, 'threshold.json')))
    th.lk, th.th = np.array([r['lk'] for r in rows]), np.array([r['theta'] for r in rows])
    sel_i, sel_n = RTB.TabModel(R, G, th), RTB.TabModel(Nearest(R), Nearest(G), th)
    kappas = [10 ** (k + d) for k in DECADES for d in OFFSETS]
    fitted = {}
    for kap in [10 ** (k + d) for k in DECADES for d in OFFSETS if d > 0]:
        torch.manual_seed(111)
        lam = I.at_interval(I.shape_pool(128, 111), kap, 0.5).double()
        C, v0, v1 = FT.fit_groups(tab(torch.tensor([kap], dtype=F64)).double(), lam, 1)
        fitted[kap] = C
        print('row fitted at kappa %.3g: %.3f -> %.3f' % (kap, v0[0], v1[0]), flush=True)
    res = []
    for fam, b, path in families():
        Cm = np.load(path)
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        for kap in kappas:
            lam_r = (w.max() - kap * w.min()) / (kap - 1)
            if lam_r <= 0:
                continue
            top = w.max() + lam_r
            lam_n = np.sort((w + lam_r) / top)[::-1].copy()
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A_s = torch.tensor((Cm + lam_r * np.eye(Cm.shape[0])) / top / 2.0, device=dev, dtype=F32)
            l = torch.tensor(lam_n / 2.0)[None]
            k_t = torch.tensor([kap], dtype=F64)
            cs = {'table, interpolated': tab(k_t), 'table, nearest row': Nearest(tab)(k_t),
                  'selector, interpolated': torch.stack(sel_i(l, coeff_only=True)[1], 1).double().cpu(),
                  'selector, nearest rows': torch.stack(sel_n(l, coeff_only=True)[1], 1).double().cpu()}
            if kap in fitted:
                cs['table, row fitted at this κ'] = fitted[kap]
            e = {m: O.dense_error(A_s, C, 2.0, L_ref, nref) for m, C in cs.items()}
            A = (A_s * 2)
            rel = lambda L: float(np.linalg.norm(L.double().cpu().numpy() - L_ref) / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
            with torch.no_grad():
                e['Chebyshev-PS (10)'] = rel(CP.log_cheb_matrix(A, float(lam_n[-1]), 1.0, 10))
                ww, VV = torch.linalg.eigh(A)
                e['eigh float32'] = rel((VV * torch.log(ww.clamp_min(1e-38))) @ VV.T)
            res.append(dict(family=fam, base=b, kappa=kap, err=e))
            print('%-18s %-16s κ %.3g | %s' % (fam, b, kap, ' '.join('%s %.2e' % kv for kv in e.items())), flush=True)
            del A_s, A
    json.dump(res, open(os.path.join(OUT, 'offgrid.json'), 'w'), indent=1)
    methods = ['table, interpolated', 'table, nearest row', 'table, row fitted at this κ', 'selector, interpolated', 'selector, nearest rows',
               'Chebyshev-PS (10)', 'eigh float32']
    L = ['# Off-grid check: dataset matrices at κ on and between table rows (dense float32)', '', 'Tool `phase1_logm/tools/step2/offgrid_check.py`.', '']
    for group, fams in (('T94 + held-out', ('T94', 'held-out')), ('validation family', ('validation family',))):
        L += ['## %s: median error' % group, '', '| κ | matrices | ' + ' | '.join(methods) + ' |', '|---|---|' + '---|' * len(methods)]
        for kap in kappas:
            rs = [r for r in res if r['family'] in fams and abs(r['kappa'] / kap - 1) < 1e-9]
            if rs:
                L.append('| %.3g | %d | %s |' % (kap, len(rs), ' | '.join('%.2e' % np.median([r['err'][m] for r in rs]) if m in rs[0]['err'] else '' for m in methods)))
        L += ['', 'Ratios, median of per-matrix ratios (off-grid κ only): ']
        off = [r for r in res if r['family'] in fams and 'table, row fitted at this κ' in r['err']]
        for num, den in (('table, interpolated', 'table, row fitted at this κ'), ('table, nearest row', 'table, interpolated'), ('table, nearest row', 'table, row fitted at this κ'),
                         ('selector, nearest rows', 'selector, interpolated'), ('Chebyshev-PS (10)', 'table, interpolated'), ('eigh float32', 'table, interpolated')):
            q = [r['err'][num] / r['err'][den] for r in off]
            per = {k: float(np.median([r['err'][num] / r['err'][den] for r in off if 10 ** k <= r['kappa'] < 10 ** (k + 1)])) for k in DECADES}
            L.append('- %s / %s: %.2f (per decade %s; worst matrix %.2f)' % (num, den, np.median(q), ', '.join('%.2f' % v for v in per.values()), max(q)))
        L.append('')
    open(os.path.join(OUT, 'offgrid.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
