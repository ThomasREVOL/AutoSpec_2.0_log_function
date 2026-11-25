#!/usr/bin/env python
"""Error against coefficient precision (design and hypotheses: phase1_logm/results/step2_pool.md, "Error against
coefficient precision"). Relative noise c -> c (1 + eps z) on the selector table's nearest rows and the plain table's
nearest row; error / unperturbed error at the eigenvalues (float32 recurrence); all steps at once (panel 1) or one step
at a time at eps = 1e-3 (panel 2).

    python phase1_logm/tools/step2/coeff_precision.py
Writes job_summary/2026-11-24/coeff_precision.png, .json, .md.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offgrid_check as OG  # noqa: E402

FT, T, I, RTB = OG.FT, OG.T, OG.I, OG.RTB
F64 = torch.float64
OUT = os.path.join(OG.O.E.ROOT, 'job_summary', '2026-11-24')
EPS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
DRAWS, EPS_STEP = 20, 1e-3
N = 512
BANDS = [(2, 3, '1e2 to 1e3'), (3, 4, '1e3 to 1e4'), (4, 5, '1e4 to 1e5'), (5, 6.01, '1e5 to 1e6')]
COL = {'isolated-top spectra': '#eb6834', 'original-generator spectra': '#2a78d6', 'dataset matrices, on table rows': '#1baf7a',
       'dataset matrices, between rows': '#6250d6'}


def groups():
    out = {}
    lk = np.random.default_rng(403).uniform(2.0, 6.0, N)
    iso = RTB.real_base(N, 401)
    torch.manual_seed(402)
    gen = I.shape_pool(2 * N, 402)[:N].double()
    for name, base in (('isolated-top spectra', iso), ('original-generator spectra', gen)):
        out[name] = [(torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5).double()]
    on, off = [], []
    for fam, b, path in OG.families():
        Cm = np.load(path)
        w = np.clip(np.linalg.eigvalsh((Cm + Cm.T) / 2), 0, None)
        for kap in [10 ** (k + d) for k in OG.DECADES for d in OG.OFFSETS]:
            lam_r = (w.max() - kap * w.min()) / (kap - 1)
            if lam_r <= 0:
                continue
            lam = torch.tensor(np.sort((w + lam_r) / (w.max() + lam_r))[::-1].copy() / 2.0)
            (on if abs(math.log10(kap) - round(math.log10(kap))) < 1e-9 else off).append(lam)
    out['dataset matrices, on table rows'] = on
    out['dataset matrices, between rows'] = off
    return out


def coeffs(lams):
    R, G = T.Table(os.path.join(OG.RT, 'table_R.json')), T.Table(os.path.join(OG.RT, 'table_G.json'))
    sel = RTB.TabModel(OG.Nearest(R), OG.Nearest(G), RTB.Theta())
    tab = OG.Nearest(T.Table())
    cs = {'selector table, nearest rows': [], 'table, nearest row': []}
    for l in lams:
        l2 = l if l.dim() == 2 else l[None]
        cs['selector table, nearest rows'].append(torch.stack(sel(l2, coeff_only=True)[1], 1).double().cpu())
        cs['table, nearest row'].append(tab(l2[:, 0] / l2[:, -1]))
    return cs


def le(C, lams):
    return torch.cat([FT.le32(c, l if l.dim() == 2 else l[None]) for c, l in zip(C, lams)])


def main():
    gs = groups()
    g = torch.Generator().manual_seed(7)
    res = {}
    for gname, lams in gs.items():
        kap = torch.cat([(l if l.dim() == 2 else l[None])[:, 0] / (l if l.dim() == 2 else l[None])[:, -1] for l in lams]).numpy()
        for cname, C0 in coeffs(lams).items():
            le0 = le(C0, lams)
            r = {'kappa': kap.tolist(), 'all': {}, 'step': {}}
            for eps in EPS:
                x = []
                for _ in range(DRAWS):
                    C = [c * (1 + eps * torch.randn(c.shape, generator=g, dtype=F64)) for c in C0]
                    x.append(torch.exp(0.5 * (le(C, lams) - le0)).numpy())
                r['all'][eps] = np.stack(x)                        # (draws, matrices)
            for t in range(C0[0].shape[1]):
                x = []
                for _ in range(DRAWS):
                    C = []
                    for c in C0:
                        z = torch.zeros_like(c)
                        z[:, t] = torch.randn(c[:, t].shape, generator=g, dtype=F64)
                        C.append(c * (1 + EPS_STEP * z))
                    x.append(torch.exp(0.5 * (le(C, lams) - le0)).numpy())
                r['step'][t + 1] = np.stack(x)
            res[(gname, cname)] = r
            print(gname, cname, 'done', flush=True)
    q = lambda a, p: float(np.nanpercentile(np.where(np.isfinite(a), a, 1e30), p))  # noqa: E731
    summ = {}
    for (gname, cname), r in res.items():
        k = np.array(r['kappa'])
        s = summ.setdefault(gname, {}).setdefault(cname, {})
        s['all'] = {str(e): (q(a, 50), q(a, 90)) for e, a in r['all'].items()}
        s['step'] = {str(t): (q(a, 50), q(a, 90)) for t, a in r['step'].items()}
        s['bands'] = {b: {str(e): q(a[:, (np.log10(k) >= lo) & (np.log10(k) < hi)], 50) for e, a in r['all'].items()} for lo, hi, b in BANDS
                      if ((np.log10(k) >= lo) & (np.log10(k) < hi)).any()}
    json.dump(summ, open(os.path.join(OUT, 'coeff_precision.json'), 'w'), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    for gname, c in COL.items():
        for cname, ls in (('selector table, nearest rows', '-'), ('table, nearest row', '--')):
            s = summ[gname][cname]
            med = [s['all'][str(e)][0] for e in EPS]
            ax[0].plot(EPS, med, ls, color=c, marker='o', ms=4, lw=2 if ls == '-' else 1.2, label='%s (%s)' % (gname, cname))
            if ls == '-':
                ax[0].fill_between(EPS, med, [s['all'][str(e)][1] for e in EPS], color=c, alpha=0.12, lw=0)
        s = summ[gname]['selector table, nearest rows']
        steps = list(range(1, 11))
        ax[1].errorbar(steps, [s['step'][str(t)][0] for t in steps], yerr=[[0] * 10, [s['step'][str(t)][1] - s['step'][str(t)][0] for t in steps]],
                       color=c, marker='o', ms=5, lw=1.5, capsize=3, label=gname)
    for a in ax:
        a.set_yscale('log')
        a.grid(alpha=0.25, lw=0.5)
        a.axhline(1, color='#888888', lw=0.8)
    ax[0].set_xscale('log')
    ax[0].set_ylim(0.8, 1e4)
    ax[0].set_xlabel('relative perturbation of every coefficient, ε (c → c(1 + εz))')
    ax[0].set_ylabel('error / unperturbed error (median; band to 90th percentile)')
    ax[0].set_title('All 130 coefficients perturbed (solid: selector table; dashed: table)')
    ax[0].legend(fontsize=7, frameon=False, loc='upper left')
    ax[1].set_xticks(range(1, 11))
    ax[1].set_xlabel('step whose 13 coefficients are perturbed (ε = 1e-3)')
    ax[1].set_ylabel('error / unperturbed error (median; bar to 90th percentile)')
    ax[1].set_title('One step at a time, selector table')
    ax[1].legend(fontsize=8, frameon=False)
    fig.suptitle('How precise must the coefficients be? Error of log A under random coefficient perturbations (float32, at the eigenvalues)', fontsize=12)
    fig.savefig(os.path.join(OUT, 'coeff_precision.png'), dpi=130)
    L = ['# Error against coefficient precision: median (90th percentile) of error / unperturbed error', '', 'Tool `phase1_logm/tools/step2/coeff_precision.py`.', '',
         '| matrices | coefficients | ' + ' | '.join('ε %.0e' % e for e in EPS) + ' |', '|---|---|' + '---|' * len(EPS)]
    for gname in COL:
        for cname in ('selector table, nearest rows', 'table, nearest row'):
            s = summ[gname][cname]['all']
            L.append('| %s | %s | %s |' % (gname, cname, ' | '.join('%.3g (%.3g)' % tuple(s[str(e)]) for e in EPS)))
    L += ['', '## Per κ band (median), selector table', '', '| matrices | band | ' + ' | '.join('ε %.0e' % e for e in EPS) + ' |', '|---|---|' + '---|' * len(EPS)]
    for gname in COL:
        for b, v in summ[gname]['selector table, nearest rows']['bands'].items():
            L.append('| %s | %s | %s |' % (gname, b, ' | '.join('%.3g' % v[str(e)] for e in EPS)))
    L += ['', '## One step at a time (ε = 1e-3), selector table: median (90th percentile)', '', '| matrices | ' + ' | '.join('step %d' % t for t in range(1, 11)) + ' |',
          '|---|' + '---|' * 10]
    for gname in COL:
        s = summ[gname]['selector table, nearest rows']['step']
        L.append('| %s | %s |' % (gname, ' | '.join('%.3g (%.3g)' % tuple(s[str(t)]) for t in range(1, 11))))
    open(os.path.join(OUT, 'coeff_precision.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
