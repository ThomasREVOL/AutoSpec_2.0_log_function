#!/usr/bin/env python
"""Evaluation of WK's reliability (seeds 8000 to 8300) and of WK at T = 20 (phase1_logm/results/step2_wk_seeds_depth.md).

step2r_eval.py's evaluation, unchanged (imported, through step2w_eval.py's arm names), on the built set, T94's 25
matrices and the held-out families of heldout_dense.py. Arms: s2 and s2int (s2_first), WK (T = 10, 4 seeds), WK20
(T = 20, seeds 8000 and 8100). Appends:
  - per WK seed: the median per-matrix ratio to s2int on each realistic test set (kappa <= 1e4, and 1e5 and 1e6), and the
    band-median ratio to WK's 4-seed median on the built set;
  - WK20 / WK (per-matrix median ratio of the arm medians; band ratios on the built set), WK20 / s2int;
  - per kappa: the median error of s2int, WK and WK20 and the products Chebyshev-PS and ISS-NS need to match each, and
    Chebyshev's products per learned product (WK: 10, WK20: 20).

    python phase1_logm/tools/step2/step2s_eval.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step2w_eval as W  # noqa: E402
import step2r_eval as E  # noqa: E402
import realistic_dense as RD  # noqa: E402
import heldout_dense as HD  # noqa: E402

E.ARMS = ['s2', 's2int', 'WK', 'WK20']
_arm_of = E.arm_of


def arm_of(a):
    arm = _arm_of(a)
    if arm == 'WK' and a['T'] == 20:
        return 'WK20'
    if arm == 'WK' and a['T'] != 10:
        raise SystemExit('WK at T = %d: not an arm of this evaluation' % a['T'])
    return arm


E.arm_of = arm_of
KAPPAS = [1e2, 1e3, 1e4, 1e5, 1e6]
med = lambda v: float(np.median(v)) if len(v) else float('nan')  # noqa: E731


def ratio_cell(q):
    q = [v for v in q if math.isfinite(v)]
    return '%.2f (%.2f to %.2f; %d of %d below 1)' % (med(q), min(q), max(q), sum(v < 1 for v in q), len(q)) if q else '-'


def realistic_section(R, models, title):
    wk_tags = [t for t, v in models.items() if v[2] == 'WK']
    sel = [('κ ≤ 1e4', lambda r: r['kappa'] < 3e4), ('κ 1e5 and 1e6', lambda r: r['kappa'] >= 3e4)]
    L = ['', '## ' + title, '', '### Per WK seed: median per-matrix ratio to s2int (median over s2int\'s 2 seeds)', '',
         '| model | ' + ' | '.join(s for s, _ in sel) + ' | divergences |', '|---|---|---|---|']
    for t in wk_tags + [t for t, v in models.items() if v[2] == 'WK20']:
        cells = [ratio_cell([r['errors'][t] / r['median']['s2int'] for r in R if f(r)]) for _, f in sel]
        L.append('| %s | %s | %s | %d of %d |' % (t, cells[0], cells[1], sum(r['errors'][t] > 1 for r in R), len(R)))
    for x, y in (('WK', 's2int'), ('WK20', 'WK'), ('WK20', 's2int')):
        cells = [ratio_cell([r['median'][x] / r['median'][y] for r in R if f(r)]) for _, f in sel]
        L.append('| arm medians: %s / %s | %s | %s | |' % (x, y, cells[0], cells[1]))
    L += ['', '### Per κ: median error : products Chebyshev-PS / ISS-NS to match it; Chebyshev products per learned product', '',
          '| κ | matrices | s2int | WK (10 products) | WK20 (20 products) | Chebyshev / 10 for WK | Chebyshev / 20 for WK20 |',
          '|---|---|---|---|---|---|---|']
    for k in KAPPAS:
        s = [r for r in R if abs(r['kappa'] / k - 1) < 0.5]
        if not s:
            continue
        p = lambda a, i: med([r['products'][a][i] for r in s if r['products'][a][i] is not None])  # noqa: E731
        cell = lambda a: '%.1e : %.0f / %.0f' % (med([r['median'][a] for r in s]), p(a, 0), p(a, 1))  # noqa: E731
        L.append('| %.0e | %d | %s | %s | %s | %.2f | %.2f |' % (k, len(s), cell('s2int'), cell('WK'), cell('WK20'),
                                                              p('WK', 0) / 10, p('WK20', 0) / 20))
    return L


def main():
    ap = argparse.ArgumentParser()
    d12, d16 = (os.path.join(E.ROOT, 'job_summary', x) for x in ('2026-11-12', '2026-11-16'))
    ap.add_argument('--models', nargs='+', default=[os.path.join(d12, 's2k_WK'), os.path.join(d16, 's2s_WKs'),
                                                    os.path.join(d16, 's2s_WK20')])
    ap.add_argument('--baseline', default=os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--large', type=int, default=E.KB.LARGE)
    ap.add_argument('--out', default=os.path.join(d16, 'step2s_eval.md'))
    a = ap.parse_args()
    models = E.load([a.baseline], seeds=[8000, 8100], baseline=True)
    models.update(E.load(a.models, seeds=[8000, 8100, 8200, 8300]))
    models = dict(sorted(models.items(), key=lambda kv: (E.ARMS.index(kv[1][2]), kv[1][3])))
    print('models:', ', '.join(models), flush=True)
    B = E.built(models, a.large)
    R94 = E.realistic(models, RD.WORK)
    t94_matrices = RD.matrices
    RD.matrices = HD.matrices
    RH = E.realistic(models, HD.WORK)
    RD.matrices = t94_matrices
    with open(a.out[:-3] + '.json', 'w') as f:
        json.dump(dict(built=B, realistic=R94, heldout=RH), f, indent=1)
    E.report(models, B, R94, a.out)
    wk_tags = [t for t, v in models.items() if v[2] == 'WK']
    # each WK seed's band-median error (E.built keeps only the arm medians), against seeds 8000 and 8100's median
    import torch
    import fixed_accuracy as FA
    from condition_number import draw
    lam_raw = draw(E.KB.SEED, a.large, 1000)
    lam = E.KB.scaled(lam_raw)
    logn = torch.log(lam_raw).norm(dim=1)
    kap = lam[:, 0] / lam[:, -1]
    rel = {t: FA.model_errors(models[t][0], models[t][1], lam, logn) for t in wk_tags}
    L = ['', '## Built set: each WK seed\'s band-median error over the median of seeds 8000 and 8100; WK20 / WK', '',
         '| κ band | WK, seeds 8000 and 8100 | ' + ' | '.join('%s' % t for t in wk_tags) + ' | WK (4 seeds) | WK20 | WK20 / WK | WK20 / s2int | Chebyshev / 20 for WK20 |',
         '|---|---|' + '---|' * (len(wk_tags) + 5)]
    for (lo, hi), (g, row) in zip([b for b in E.KB.BANDS if int(((kap >= b[0]) & (kap < b[1])).sum())], B['bands'].items()):
        s = (kap >= lo) & (kap < hi)
        bm = {t: rel[t][s].median().item() for t in wk_tags}
        ref = med([bm[t] for t in wk_tags if t.endswith('8000') or t.endswith('8100')])
        L.append('| %s | %.1e | %s | %.1e | %.1e | %.2f | %.2f | %s |' % (
            g, ref, ' | '.join('%.2f' % (bm[t] / ref) for t in wk_tags), row['WK']['error'], row['WK20']['error'],
            row['WK20']['error'] / row['WK']['error'], row['WK20']['error'] / row['s2int']['error'],
            '%.2f' % (row['WK20']['cheb'] / 20) if row['WK20']['cheb'] else '-'))
    L += realistic_section(R94, models, "T94's 25 matrices")
    L += realistic_section(RH, models, 'Held-out families (cifar_rbf, cnn_shampoo_L, cnn_shampoo_R)')
    with open(a.out, 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
