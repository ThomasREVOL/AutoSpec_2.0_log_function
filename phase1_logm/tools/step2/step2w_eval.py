#!/usr/bin/env python
"""Evaluation of the richer inputs on WK's configuration (phase1_logm/results/step2_wk_inputs.md): arms WKM (WK plus 4
moments) and WKP (WK plus per-step Ritz values), against WK, method 1 (s2int) and s2_first.

step2r_eval.py's evaluation, unchanged (imported; arm names and model classes extended here, on top of step2k_eval.py's
B, K, W, WK), on three test sets:
  - the built set (kappa_bands.py's 10,240 spectra of dimension 1000);
  - T94's 25 realistic matrices (job_summary/2026-11-11/realistic_dense);
  - the held-out families of heldout_dense.py (cifar_rbf, cnn_shampoo_L, cnn_shampoo_R; job_summary/2026-11-13/heldout_dense).
Writes <out>.md (built set and T94) and <out>_heldout.md, each with the ratios WKM / WK, WKP / WK, WKP / WKM and each arm
/ s2int, and the products Chebyshev (true extremes, PS) and ISS-NS need to match each arm.

    python phase1_logm/tools/step2/step2w_eval.py --models job_summary/<date>/s2w_WKM job_summary/<date>/s2w_WKP
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step2k_eval as KE  # noqa: E402,F401  (B, K, W, WK)
import step2r_eval as E  # noqa: E402
import realistic_dense as RD  # noqa: E402
import heldout_dense as HD  # noqa: E402
from model.logm_perstep import PerStepRitzBackbone  # noqa: E402

E.FEATURES['perstep_ritz'] = PerStepRitzBackbone
E.ARMS = ['s2', 's2int', 'B', 'K', 'W', 'WK', 'WKM', 'WKP']
_arm_of = E.arm_of


def arm_of(a):
    wide = a.get('mlp_block') == 'relu_mlp_norm_hid'
    wk = wide and a.get('kappa_match') and a.get('input_mode') == 'interval' and a.get('realistic_share', 0) > 0
    if a.get('features') == 'perstep_ritz':
        if wk:
            return 'WKP'
        raise SystemExit('a per-step Ritz run outside WK configuration: use step2n_eval.py')
    if a.get('moments'):
        if wk:
            return 'WKM'
        raise SystemExit('a moment run outside WK configuration: use step2n_eval.py or step2r_eval.py')
    return _arm_of(a)


E.arm_of = arm_of
PAIRS = [('WKM', 'WK'), ('WKP', 'WK'), ('WKP', 'WKM'), ('WK', 's2int'), ('WKM', 's2int'), ('WKP', 's2int')]
KAPPAS = [1e2, 1e3, 1e4, 1e5, 1e6]


def ratios(R, arms):
    pairs = [p for p in PAIRS if p[0] in arms and p[1] in arms]
    L = ['', '### Median per-matrix ratio of arm medians (range; matrices with the ratio below 1)', '',
         '| pair | kappa <= 1e4 | kappa 1e5 and 1e6 |', '|---|---|---|']
    for x, y in pairs:
        cells = []
        for sel in (lambda r: r['kappa'] < 3e4, lambda r: r['kappa'] >= 3e4):
            q = [r['median'][x] / r['median'][y] for r in R if sel(r)]
            q = [v for v in q if math.isfinite(v)]
            cells.append('%.2f (%.2f to %.2f; %d of %d below 1)' % (float(np.median(q)), min(q), max(q), sum(v < 1 for v in q), len(q))
                         if q else '-')
        L.append('| %s / %s | %s | %s |' % (x, y, cells[0], cells[1]))
    shown = [a for a in ('s2int', 'WK', 'WKM', 'WKP') if a in arms]
    L += ['', '### Per kappa: median error, and the median products Chebyshev / ISS-NS need to match it', '',
          '| kappa | matrices | ' + ' | '.join(shown) + ' |', '|---|---|' + '---|' * len(shown)]
    med = lambda v: float(np.median(v)) if v else float('nan')  # noqa: E731
    for k in KAPPAS:
        s = [r for r in R if abs(r['kappa'] / k - 1) < 0.5]
        if s:
            cell = lambda a: '%.1e: %.0f / %.0f' % (med([r['median'][a] for r in s]),  # noqa: E731
                                                     med([r['products'][a][0] for r in s if r['products'][a][0] is not None]),
                                                     med([r['products'][a][1] for r in s if r['products'][a][1] is not None]))
            L.append('| %.0e | %d | %s |' % (k, len(s), ' | '.join(cell(a) for a in shown)))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    d = os.path.join(E.ROOT, 'job_summary', '2026-11-12')
    ap.add_argument('--earlier', nargs='+', default=[os.path.join(d, x) for x in ('s2r_B', 's2k_K', 's2k_W', 's2k_WK')])
    ap.add_argument('--baseline', default=os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[8000, 8100])
    ap.add_argument('--large', type=int, default=E.KB.LARGE)
    ap.add_argument('--out', default=os.path.join(E.ROOT, 'job_summary', '2026-11-13', 'step2w_eval.md'))
    a = ap.parse_args()
    models = E.load([a.baseline], seeds=a.seeds, baseline=True)
    models.update(E.load(a.earlier + a.models, seeds=a.seeds))
    models = dict(sorted(models.items(), key=lambda kv: (E.ARMS.index(kv[1][2]), kv[1][3])))
    arms = [x for x in E.ARMS if any(v[2] == x for v in models.values())]
    print('models:', ', '.join(models), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    B = E.built(models, a.large)
    R94 = E.realistic(models, E.RD.WORK)
    t94_matrices = RD.matrices
    RD.matrices = HD.matrices
    RH = E.realistic(models, HD.WORK)
    RD.matrices = t94_matrices
    with open(a.out[:-3] + '.json', 'w') as f:
        json.dump(dict(built=B, realistic=R94, heldout=RH), f, indent=1)
    E.report(models, B, R94, a.out)
    bp = [p for p in PAIRS if p[0] in arms and p[1] in arms]
    L = ['', '## Ratios for step2_wk_inputs.md', '', '### Built set: ratio of band-median errors', '',
         '| kappa band | ' + ' | '.join('%s / %s' % p for p in bp) + ' |', '|---|' + '---|' * len(bp)]
    for g, row in B['bands'].items():
        L.append('| %s | %s |' % (g, ' | '.join('%.2f' % (row[x]['error'] / row[y]['error']) for x, y in bp)))
    L += ['', "## T94's 25 matrices"] + ratios(R94, arms)
    with open(a.out, 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    out_h = a.out[:-3] + '_heldout.md'
    E.report(models, {'bands': {}, 'per_model': {}}, RH, out_h)
    with open(out_h, 'a', encoding='utf-8') as f:
        f.write('\n'.join(['', '## Held-out families (cifar_rbf, cnn_shampoo_L, cnn_shampoo_R)'] + ratios(RH, arms)) + '\n')
    print('\n'.join(L))
    print('wrote', a.out, 'and', out_h)


if __name__ == '__main__':
    main()
