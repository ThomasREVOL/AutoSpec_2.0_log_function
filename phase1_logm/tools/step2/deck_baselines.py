#!/usr/bin/env python
"""Tuesday 24 November deck, items 7 to 9 and 13 of sessions/tasks/2026-11-24_deck_structure.md, section 6.

Main plot data (item 7): per matrix of T94 (25), held-out (13) and the validation family (12), the relative Frobenius
error of log A against the float64 eigendecomposition of:
  series     the 1024-term Mercator series on A / (2 lambda_max) (62 products), dense float32 (iss_ns.series)
  cheb10     Chebyshev-PS at 10 products (degree cheb_ps.plan(10)) on the true interval, dense float32
  iss10      product-only ISS at 10 products (the selected configuration for budget 10), on A scaled as RD.products
             (norm-estimate scale u_scale), dense float32
  eigh32     torch.linalg.eigh in float32, log of the eigenvalues (non-positive eigenvalues counted and reported)
and, from the existing records, table, WK (median of seeds 8000 and 8100), method 1 (s2int), oracle, interval_opt
(job_summary/2026-11-16/plan_b/table_eval.json; T94 and held-out) and the selector table SEL-G and the table on the
validation family (job_summary/2026-11-18/realistic_table/eval.json). Products to match (Chebyshev-PS, ISS) as recorded.
Each method keeps the scaling it was built with (WK and method 1: the norm-estimate scale, as in training; table and
SEL-G: the true lambda_max, as built).

Cost (item 8): per kappa the median over matrices of the Chebyshev-PS products to match, then the mean over kappa = 1e2
to 1e6; T94 + held-out pooled and each set.
Reliability (item 9): the built set (kappa_bands: 10,240 spectra, dimension 1000, the training scaling): share with
kappa >= 1e2 worse than s_1024 (squared error floored at n delta_f^2, as in training): cheb10 and iss10 at the
eigenvalues in float32, and the recorded table, WK seeds and SEL-G.
Method 1's row (item 13): its products to match and errors, from table_eval.json.

    python phase1_logm/tools/step2/deck_baselines.py
Writes job_summary/2026-11-24/: per_matrix.csv, medians.md, deck_numbers.json.
"""
import csv
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_eval as FE  # noqa: E402
import cheb_ps as CP  # noqa: E402
import iss_ns as ISS  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
from condition_number import draw  # noqa: E402
from utils.logm_loss import DELTA_F  # noqa: E402

RD, HD, KB, E = FE.RD, FE.HD, FE.KB, FE.E
VF = __import__('valfam_dense')
F64, F32 = torch.float64, torch.float32
dev = FE.device
ROOT = E.ROOT
OUT = os.path.join(ROOT, 'job_summary', '2026-11-24')
KAPS = [1e2, 1e3, 1e4, 1e5, 1e6]


def rel(L, L_ref, nref):
    L = L.double().cpu().numpy()
    return float(np.linalg.norm(L - L_ref) / nref) if np.isfinite(L).all() else float('inf')


def baselines(work, mats, cfg10, tag):
    rows, cache = [], {}
    for name, base, lam_r in mats:
        if base not in cache:
            Cm = np.load(os.path.join(work, base + '.npy'))
            Cm = (Cm + Cm.T) / 2
            w, V = np.linalg.eigh(Cm)
            cache = {base: (Cm, np.clip(w, 0, None), V)}
        Cm, w, V = cache[base]
        n = Cm.shape[0]
        top = w.max() + lam_r
        lam_n = np.sort((w + lam_r) / top)[::-1]
        L_ref = (V * np.log((w + lam_r) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        A = torch.tensor((Cm + lam_r * np.eye(n)) / top, device=dev, dtype=F32)
        eye = torch.eye(n, device=dev, dtype=F32)
        mul = lambda a, b: a @ b  # noqa: E731
        e = {}
        with torch.no_grad():
            e['series'] = rel(ISS.series(eye - A / 2, 1024, mul, eye) + math.log(2.0) * eye, L_ref, nref)
            e['cheb10'] = rel(CP.log_cheb_matrix(A, float(lam_n[-1]), float(lam_n[0]), 10), L_ref, nref)
            s = RD.u_scale(name, 1.0)
            e['iss10'] = rel(ISS.iss_apply(A / s, *cfg10, mul, eye) + math.log(s) * eye, L_ref, nref)
            ww, VV = torch.linalg.eigh(A)
            bad = int((ww <= 0).sum())
            e['eigh32'] = rel((VV * torch.log(ww.clamp_min(1e-30))) @ VV.T, L_ref, nref)
        rows.append(dict(set=tag, name=name, kappa=float(lam_n[0] / lam_n[-1]), err=e, eigh32_nonpositive=bad))
        print('%-9s %-24s k %.0e | %s | eigh32 non-positive %d' % (tag, name, lam_n[0] / lam_n[-1], ' '.join('%s %.2e' % kv for kv in e.items()), bad), flush=True)
        del A, eye
    return rows


def reliability(cfg10):
    lam_raw = draw(KB.SEED, KB.LARGE, 1000).to(F64)
    lam = KB.scaled(lam_raw).to(F64)
    kappa = lam[:, 0] / lam[:, -1]
    n = lam.shape[1]
    floor = math.log(n * DELTA_F ** 2)
    ser = KB.series_log_e(lam, 1024)
    lo, hi = lam[:, -1:], lam[:, :1]
    d = CP.plan(10)[0]
    out = {}
    with torch.no_grad():
        X = torch.cat([FA.clenshaw(l.to(dev, F32), a.to(dev, F32), b.to(dev, F32), FA.cheb_coeffs(a.to(dev), b.to(dev), d).to(F32)).double().cpu()
                       for l, a, b in zip(lam.split(1024), lo.split(1024), hi.split(1024))])
        le_c = torch.log(((X - torch.log(lam)) ** 2).sum(1))
        X = torch.cat([ISS.iss_eig(l, *cfg10, F32).double().cpu() for l in lam.split(1024)])
        le_i = torch.log(((X - torch.log(lam)) ** 2).sum(1))
    for m, le in (('cheb10', le_c), ('iss10', le_i)):
        w = torch.maximum(le, torch.full_like(le, floor)) > ser
        for name, s in (('kappa >= 1e2', kappa >= 1e2), ('1e2 to 3e2', (kappa >= 1e2) & (kappa < 3e2)), ('all', kappa > 0)):
            out.setdefault(m, {})[name] = dict(worse=int((w & s).sum()), of=int(s.sum()))
    return out


def recorded_reliability():
    """Counts at kappa >= 1e2 from the recorded built-set bands (percent x spectra)."""
    out = {}
    tb = json.load(open(os.path.join(ROOT, 'job_summary', '2026-11-16', 'plan_b', 'table_eval.json')))['built']['bands']
    for b, r in tb.items():
        if b.startswith('below'):
            continue
        for k, v in r['worse'].items():
            o = out.setdefault(k, dict(worse=0.0, of=0))
            o['worse'] += v / 100 * r['spectra']
            o['of'] += r['spectra']
    sel = json.load(open(os.path.join(ROOT, 'job_summary', '2026-11-18', 'realistic_table', 'eval.json')))['built']
    for b, r in sel.items():
        if b.startswith('below'):
            continue
        o = out.setdefault('SEL-G', dict(worse=0.0, of=0))
        o['worse'] += r['SEL-G s0 plateau']['worse'] / 100 * r['spectra']
        o['of'] += r['spectra']
    return {k: dict(worse=round(v['worse']), of=v['of']) for k, v in out.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    cfg10 = cfg_i[10]
    print('ISS at 10 products: sequence %s, series terms %d, cost %d' % (cfg10[0], cfg10[1], ISS.cost(*cfg10)), flush=True)
    st1 = json.load(open(os.path.join(ROOT, 'job_summary', '2026-11-16', 'plan_b', 'table_eval.json')))
    sel = json.load(open(os.path.join(ROOT, 'job_summary', '2026-11-18', 'realistic_table', 'eval.json')))
    recs = {}
    for tag, work, mats in (('T94', RD.WORK, RD.matrices(RD.WORK)), ('held-out', HD.WORK, HD.matrices(HD.WORK)), ('validation', VF.WORK, VF.matrices(VF.WORK))):
        for r in baselines(work, mats, cfg10, tag):
            recs[(tag, r['name'])] = r
    for tag, key in (('T94', 't94'), ('held-out', 'heldout')):
        for r in st1[key]:
            x = recs[(tag, r['name'])]
            x['err'].update({m: r[m] for m in ('table', 'WK', 's2int', 'oracle', 'interval_opt')})
            x['products'] = {m: r['products'][k] for m, k in (('table', 'table'), ('WK', 'WK'), ('s2int', 's2int'), ('oracle', 'oracle'))}
        for r in sel[key]:
            x = recs[(tag, r['name'])]
            x['err']['SEL-G'] = r['err']['SEL-G s0 plateau']
            x['products']['SEL-G'] = r['products']['SEL-G']
    for r in sel['valfam']:
        x = recs[('validation', r['name'])]
        x['err'].update({'table': r['err']['table'], 'SEL-G': r['err']['SEL-G']})
    with open(os.path.join(OUT, 'per_matrix.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['set', 'matrix', 'kappa', 'method', 'error', 'cheb_products_to_match', 'iss_products_to_match'])
        for x in recs.values():
            for m, v in x['err'].items():
                p = x.get('products', {}).get(m, [None, None])
                wr.writerow([x['set'], x['name'], '%.3g' % x['kappa'], m, '%.4e' % v, p[0], p[1]])
    near = lambda a, k: abs(a / k - 1) < 0.5  # noqa: E731
    groups = {'T94 + held-out': ('T94', 'held-out'), 'T94': ('T94',), 'held-out': ('held-out',), 'validation': ('validation',)}
    meds, cost = {}, {}
    for g, sets in groups.items():
        xs = [x for x in recs.values() if x['set'] in sets]
        methods = sorted({m for x in xs for m in x['err']})
        meds[g] = {m: {'%.0e' % k: float(np.median([x['err'][m] for x in xs if near(x['kappa'], k) and m in x['err']]))
                       for k in KAPS if any(near(x['kappa'], k) and m in x['err'] for x in xs)} for m in methods}
        if g != 'validation':
            cost[g] = {}
            for m in ('WK', 'table', 'SEL-G', 's2int'):
                per = [float(np.median([x['products'][m][0] for x in xs if near(x['kappa'], k)])) for k in KAPS]
                cost[g][m] = dict(per_kappa=per, mean=float(np.mean(per)))
    rel_new = reliability(cfg10)
    rel_old = recorded_reliability()
    m1 = {t: {'%.0e' % k: dict(error=meds[t]['s2int']['%.0e' % k], cheb=float(np.median([x['products']['s2int'][0] for x in recs.values() if x['set'] == t and near(x['kappa'], k)])),
                                iss=float(np.median([x['products']['s2int'][1] for x in recs.values() if x['set'] == t and near(x['kappa'], k)])))
               for k in KAPS} for t in ('T94', 'held-out')}
    json.dump(dict(medians=meds, cost=cost, reliability=dict(computed=rel_new, recorded=rel_old), method1=m1,
                   eigh32_nonpositive={'%s %s' % k: v['eigh32_nonpositive'] for k, v in recs.items() if v['eigh32_nonpositive']}),
              open(os.path.join(OUT, 'deck_numbers.json'), 'w'), indent=1)
    L = ['# Tuesday deck: main plot data, cost, reliability (items 7, 8, 9, 13)', '', 'Tool `phase1_logm/tools/step2/deck_baselines.py`; per matrix: `per_matrix.csv`. '
         'Relative error of log A, median per κ.', '']
    for g in ('T94 + held-out', 'validation', 'T94', 'held-out'):
        L += ['## %s' % g, '', '| method | ' + ' | '.join('%.0e' % k for k in KAPS) + ' |', '|---|' + '---|' * len(KAPS)]
        for m, v in meds[g].items():
            L.append('| %s | %s |' % (m, ' | '.join('%.2e' % v['%.0e' % k] if '%.0e' % k in v else '' for k in KAPS)))
        L.append('')
    L += ['## Cost: Chebyshev-PS products to match (median per κ 1e2 to 1e6; mean)', '']
    for g, c in cost.items():
        L.append('- %s: ' % g + '; '.join('%s %s (mean %.1f)' % (m, ', '.join('%.0f' % p for p in v['per_kappa']), v['mean']) for m, v in c.items()))
    L += ['', '## Reliability: built spectra worse than s_1024 (floored)', '']
    for m, v in rel_new.items():
        L.append('- %s: κ ≥ 1e2 %d of %d (%.2f%%); 1e2 to 3e2 %d of %d; all %d of %d' % (
            m, v['kappa >= 1e2']['worse'], v['kappa >= 1e2']['of'], 100 * v['kappa >= 1e2']['worse'] / v['kappa >= 1e2']['of'],
            v['1e2 to 3e2']['worse'], v['1e2 to 3e2']['of'], v['all']['worse'], v['all']['of']))
    for m, v in rel_old.items():
        L.append('- %s (recorded): κ ≥ 1e2 %d of %d (%.2f%%)' % (m, v['worse'], v['of'], 100 * v['worse'] / v['of']))
    L += ['', '## Method 1 (s2int): error and products to match (Chebyshev, ISS), median per κ', '']
    for t, v in m1.items():
        L.append('- %s: ' % t + '; '.join('%s %.2e (%.0f, %.0f)' % (k, x['error'], x['cheb'], x['iss']) for k, x in v.items()))
    open(os.path.join(OUT, 'medians.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
