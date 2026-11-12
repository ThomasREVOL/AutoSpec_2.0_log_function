#!/usr/bin/env python
"""Evaluation of the arms WM and P (phase1_logm/results/step2_next_inputs.md), with step2r_eval.py's evaluation
unchanged (imported; its arm names and model classes extended here): the built set and T94's 25 matrices, against
s2_first ("s2", and "s2int" with the interval input) and the earlier arms A, B, C1, C2, R.
  WM  moments (C2's configuration) with a 64-wide coefficient network (relu_mlp_norm_hid);
  P   per-step Ritz values (src/model/logm_perstep.py; trainer train_logm_step2p.py).
A run trained on the kappa-matched mix (train_logm_step2k.py --kappa_match) gets the suffix "k" (for example "Pk").
Appends the ratios the hypotheses use: per kappa band on the built set, and the median per-matrix ratio on T94's
matrices at kappa <= 1e4 and at 1e5 to 1e6.

    python phase1_logm/tools/step2/step2n_eval.py --models job_summary/<date>/s2n_WM job_summary/<date>/s2n_P
           [--earlier job_summary/2026-11-12/s2r_A ...] [--out MD]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step2r_eval as E  # noqa: E402
from model.logm_perstep import PerStepRitzBackbone  # noqa: E402

E.FEATURES['perstep_ritz'] = PerStepRitzBackbone
E.ARMS = ['s2', 's2int', 'A', 'B', 'C1', 'C2', 'R', 'WM', 'WMk', 'P', 'Pk']
_arm_of = E.arm_of


def arm_of(a):
    k = 'k' if a.get('kappa_match') else ''
    if a.get('features') == 'perstep_ritz':
        return 'P' + k
    base = _arm_of(a)
    if base == 'C2' and a.get('mlp_block') == 'relu_mlp_norm_hid':
        return 'WM' + k
    return base


E.arm_of = arm_of
PAIRS = [('WM', 'C2'), ('WM', 'A'), ('WM', 'C1'), ('WMk', 'C2'), ('P', 'R'), ('P', 'B'), ('P', 'A'), ('P', 'C2'),
         ('P', 's2int'), ('Pk', 'R'), ('Pk', 'B')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    d = os.path.join(E.ROOT, 'job_summary', '2026-11-12')
    ap.add_argument('--earlier', nargs='+', default=[os.path.join(d, 's2r_' + x) for x in ('A', 'B', 'C1', 'C2', 'R')])
    ap.add_argument('--baseline', default=os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[8000, 8100])
    ap.add_argument('--large', type=int, default=E.KB.LARGE)
    ap.add_argument('--out', default=os.path.join(d, 'step2n_eval.md'))
    a = ap.parse_args()
    models = E.load([a.baseline], seeds=a.seeds, baseline=True)
    models.update(E.load(a.earlier + a.models, seeds=a.seeds))
    models = dict(sorted(models.items(), key=lambda kv: (E.ARMS.index(kv[1][2]), kv[1][3])))
    print('models:', ', '.join(models), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    B = E.built(models, a.large)
    R = E.realistic(models, E.RD.WORK)
    with open(a.out[:-3] + '.json', 'w') as f:
        json.dump(dict(built=B, realistic=R), f, indent=1)
    E.report(models, B, R, a.out)
    arms = [x for x in E.ARMS if any(v[2] == x for v in models.values())]
    pairs = [p for p in PAIRS if p[0] in arms and p[1] in arms]
    L = ['', '## Ratios for the hypotheses of step2_next_inputs.md', '', '### Built set: ratio of band-median errors', '',
         '| kappa band | ' + ' | '.join('%s / %s' % p for p in pairs) + ' |', '|---|' + '---|' * len(pairs)]
    for g, row in B['bands'].items():
        L.append('| %s | %s |' % (g, ' | '.join('%.2f' % (row[x]['error'] / row[y]['error']) for x, y in pairs)))
    L += ['', '### T94\'s matrices: median per-matrix ratio of arm medians (range; matrices with the ratio below 1)', '',
          '| pair | kappa <= 1e4 | kappa 1e5 and 1e6 |', '|---|---|---|']
    for x, y in pairs:
        cells = []
        for sel in (lambda r: r['kappa'] < 3e4, lambda r: r['kappa'] >= 3e4):
            q = [r['median'][x] / r['median'][y] for r in R if sel(r)]
            q = [v for v in q if math.isfinite(v)]
            cells.append('%.2f (%.2f to %.2f; %d of %d below 1)' % (float(np.median(q)), min(q), max(q), sum(v < 1 for v in q), len(q))
                         if q else '-')
        L.append('| %s / %s | %s | %s |' % (x, y, cells[0], cells[1]))
    with open(a.out, 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
