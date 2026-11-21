#!/usr/bin/env python
"""Tuesday deck, test 2 (item 12): kappa = 1e7 and 1e8, beyond the table's last row (1.6e6).

Matrices, 5 per kappa, defined in float64 with lambda_max 1: the validation family's Shampoo factors L and R (ridge
shift to the target kappa, as valfam_dense), its Laplacian kernel by a power of its spectrum (same eigenvectors), and two
spectra with random orthogonal eigenvectors (n = 1000, torch seed 13): one of the generator (shape_pool seed 91), one
realistic shape (realistic_spectrum seed 92), set to the target kappa.
Methods, dense float32: the selector table and the table (rows clamped at kappa = 1.6e6), the table with a row fitted at
that kappa (diagnostic: 128 mix spectra, oracle_interval.shape_pool seed 93, from the 1.6e6 row, Adam 600 at 3e-3 and
batched L-BFGS 250, as the table rows), WK (seeds 8000 and 8100, median; norm-estimate scale u_scale), Chebyshev-PS at 10
products (true interval), ISS at 10 products, float32 eigh (non-positive eigenvalues counted).
Error: relative Frobenius error of log A against the float64 eigendecomposition.

    python phase1_logm/tools/step2/deck_highk.py
Writes job_summary/2026-11-24/highk.json and highk.md.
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
import ft_eval as FE  # noqa: E402
import cheb_ps as CP  # noqa: E402
import iss_ns as ISS  # noqa: E402
from utils.realistic_spectra import realistic_spectrum  # noqa: E402

F64, F32 = torch.float64, torch.float32
O, T, I, VF, RD = FT.O, FT.T, FT.I, FT.VF, FT.RD
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24')
KS = [1e7, 1e8]


def matrices(k):
    out = []
    for base in ('cmlp_shampoo_L', 'cmlp_shampoo_R'):
        Cm = np.load(os.path.join(VF.WORK, base + '.npy'))
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        lam_r = (w.max() - k * w.min()) / (k - 1)
        if lam_r <= 0:
            print('%s cannot reach kappa %g by a ridge' % (base, k))
            continue
        out.append(('%s_k%.0e' % (base, k), (w + lam_r) / (w.max() + lam_r), V))
    Cm = np.load(os.path.join(VF.WORK, 'cifar_lap.npy'))
    w, V = np.linalg.eigh((Cm + Cm.T) / 2)
    w = np.clip(w, w.max() * 1e-14, None) / w.max()
    p = math.log(k) / math.log(1 / w.min())
    out.append(('cifar_lap_power_k%.0e' % k, w ** p, V))
    g = torch.Generator().manual_seed(13)
    Q = torch.linalg.qr(torch.randn((2, 1000, 1000), generator=g, dtype=F64))[0].numpy()
    torch.manual_seed(91)
    gen = I.shape_pool(2, 91)[0].double()
    rea = realistic_spectrum(1000, torch.Generator().manual_seed(92)).double()
    for i, (name, s) in enumerate((('generator', gen), ('realistic_shape', rea))):
        lam = I.at_interval(s[None], k, 1.0)[0].numpy()
        out.append(('%s_k%.0e' % (name, k), lam[::-1].copy(), Q[i]))
    return out


def fitted_row(k):
    torch.manual_seed(93)
    lam = I.at_interval(I.shape_pool(128, 93), k, 0.5).double()
    C0 = T.Table()(torch.tensor([k], dtype=F64)).double()
    C, v0, v1 = FT.fit_groups(C0, lam, 1)
    print('row fitted at kappa %g: mean log e_rel^2 %.3f -> %.3f' % (k, v0[0], v1[0]), flush=True)
    return C


def main():
    ms = RTB.models()
    sel = ms['SEL-G'] if 'SEL-G' in ms else ms['SEL-T']
    wk = [(m, dt) for _, (m, dt, _, s) in FE.E.load([os.path.join(O.E.ROOT, 'job_summary', '2026-11-12', 's2k_WK')], seeds=[8000, 8100]).items()]
    cfg10 = torch.load(RD.ISS_CONFIGS)['cfg_i'][10]
    res = []
    for k in KS:
        Crow = fitted_row(k)
        for name, w, V in matrices(k):
            n = len(w)
            order = np.argsort(w)[::-1]
            w, V = w[order], V[:, order]
            A64 = (V * w) @ V.T
            L_ref = (V * np.log(w)) @ V.T
            nref = np.linalg.norm(L_ref)
            lam_n = torch.tensor(w.copy(), dtype=F64)
            kap = float(w[0] / w[-1])
            A_half = torch.tensor(A64 / 2, device=dev, dtype=F32)
            e = {}
            for mname, m in (('selector table', sel), ('table (clamped at 1.6e6)', ms['TAB'])):
                C = torch.stack(m.to(dev)((lam_n / 2)[None].to(dev), coeff_only=True)[1], 1).double().cpu()
                e[mname] = O.dense_error(A_half, C, 2.0, L_ref, nref)
            e['table, row fitted at this κ'] = O.dense_error(A_half, Crow, 2.0, L_ref, nref)
            s = RD.u_scale(name, 1.0)
            A_s = torch.tensor(A64 / s, device=dev, dtype=F32)
            e['WK'] = float(np.median([O.dense_error(A_s, FE.coeffs(md, (lam_n / s)[None]), s, L_ref, nref) for md in wk]))
            A = torch.tensor(A64, device=dev, dtype=F32)
            eye = torch.eye(n, device=dev, dtype=F32)
            rel = lambda L: float(np.linalg.norm(L.double().cpu().numpy() - L_ref) / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
            with torch.no_grad():
                e['Chebyshev-PS (10)'] = rel(CP.log_cheb_matrix(A, float(w[-1]), float(w[0]), 10))
                e['ISS (10)'] = rel(ISS.iss_apply(A / s, *cfg10, lambda a, b: a @ b, eye) + math.log(s) * eye)
                ww, VV = torch.linalg.eigh(A)
                bad = int((ww <= 0).sum())
                e['eigh float32'] = rel((VV * torch.log(ww.clamp_min(1e-38))) @ VV.T)
            res.append(dict(name=name, kappa=kap, n=n, err=e, eigh32_nonpositive=bad))
            print('%-28s κ %.1e n %d | %s | eigh32 non-positive %d' % (name, kap, n, ' '.join('%s %.2e' % kv for kv in e.items()), bad), flush=True)
            del A_half, A_s, A, eye
    json.dump(res, open(os.path.join(OUT, 'highk.json'), 'w'), indent=1)
    methods = list(res[0]['err'])
    L = ['# Test 2: κ = 1e7 and 1e8 (dense float32; relative error of log A)', '', '| matrix | κ | ' + ' | '.join(methods) + ' | eigh32 λ ≤ 0 |',
         '|---|---|' + '---|' * (len(methods) + 1)]
    for r in res:
        L.append('| %s | %.0e | %s | %d |' % (r['name'], r['kappa'], ' | '.join('%.2e' % r['err'][m] for m in methods), r['eigh32_nonpositive']))
    for k in KS:
        rs = [r for r in res if abs(math.log10(r['kappa'] / k)) < 0.1]
        L.append('| median | %.0e | %s | %d |' % (k, ' | '.join('%.2e' % np.median([r['err'][m] for r in rs]) for m in methods), sum(r['eigh32_nonpositive'] for r in rs)))
    open(os.path.join(OUT, 'highk.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
