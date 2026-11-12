#!/usr/bin/env python
"""Evaluation of the arms K, W, WK (phase1_logm/results/step2_mix_and_width.md), with step2r_eval.py's evaluation
unchanged (imported; its arm names extended here): the built set and T94's 25 matrices, against s2_first (as trained,
"s2", and with the interval input, "s2int") and arm B. Appends the ratios the hypotheses use:
  - built set, per kappa band: K / s2, K / B, W / B, WK / K (median over seeds of the band-median error);
  - T94's matrices at kappa <= 1e4 and at kappa 1e5 to 1e6: the median per-matrix ratio of the arm medians, K / B,
    K / s2int, W / B, WK / K;
  - each run's share of training spectra worse than s_1024 at its last epoch (from its log).

    python phase1_logm/tools/step2/step2k_eval.py --models job_summary/<date>/s2k_K job_summary/<date>/s2k_W
           job_summary/<date>/s2k_WK [--b_models job_summary/2026-11-12/s2r_B] [--out MD]
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step2r_eval as E  # noqa: E402

E.ARMS = ['s2', 's2int', 'B', 'K', 'W', 'WK']
_arm_of = E.arm_of


def arm_of(a):
    base = _arm_of(a)
    wide = a.get('mlp_block') == 'relu_mlp_norm_hid' and a.get('hid_dim', 16) != 11
    if base == 'B':
        if wide:
            return 'WK' if a.get('kappa_match') else 'W'
        return 'K' if a.get('kappa_match') else 'B'
    return base


E.arm_of = arm_of


def last_training_worse(folders):
    out = {}
    for folder in folders:
        for name in sorted(os.listdir(folder)):
            if name.endswith('_stdout.log'):
                last = [l for l in open(os.path.join(folder, name)) if l.startswith('Evaluation: Epoch')][-1]
                m = re.search(r'worse than s_1024 (\d+)/(\d+)\s*$', last.strip())
                p = re.search(r'training: penalty ([\d.e+-]+)', last)
                out[name[:-len('_stdout.log')]] = (100.0 * int(m.group(1)) / int(m.group(2)), float(p.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--b_models', default=os.path.join(E.ROOT, 'job_summary', '2026-11-12', 's2r_B'))
    ap.add_argument('--baseline', default=os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[8000, 8100])
    ap.add_argument('--large', type=int, default=E.KB.LARGE)
    ap.add_argument('--out', default=os.path.join(E.ROOT, 'job_summary', '2026-11-12', 'step2k_eval.md'))
    a = ap.parse_args()
    models = E.load([a.baseline], seeds=a.seeds, baseline=True)
    models.update(E.load([a.b_models] + a.models, seeds=a.seeds))
    models = dict(sorted(models.items(), key=lambda kv: (E.ARMS.index(kv[1][2]), kv[1][3])))
    print('models:', ', '.join(models), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    B = E.built(models, a.large)
    R = E.realistic(models, E.RD.WORK)
    with open(a.out[:-3] + '.json', 'w') as f:
        json.dump(dict(built=B, realistic=R), f, indent=1)
    E.report(models, B, R, a.out)
    arms = [x for x in E.ARMS if any(v[2] == x for v in models.values())]
    L = ['', '## Ratios for the hypotheses of step2_mix_and_width.md', '', '### Built set: ratio of band-median errors',
         '', '| kappa band | ' + ' | '.join('%s / %s' % p for p in [('K', 's2'), ('K', 'B'), ('W', 'B'), ('WK', 'K')]) + ' |',
         '|---|---|---|---|---|']
    for g, row in B['bands'].items():
        cell = lambda x, y: '%.2f' % (row[x]['error'] / row[y]['error']) if x in row and y in row else '-'  # noqa: E731
        L.append('| %s | %s | %s | %s | %s |' % (g, cell('K', 's2'), cell('K', 'B'), cell('W', 'B'), cell('WK', 'K')))
    L += ['', '### T94\'s matrices: median per-matrix ratio of arm medians (range; matrices with the ratio below 1)', '',
          '| pair | kappa <= 1e4 | kappa 1e5 and 1e6 |', '|---|---|---|']
    for x, y in [('K', 'B'), ('K', 's2int'), ('W', 'B'), ('WK', 'K'), ('WK', 's2int'), ('B', 's2int')]:
        if x not in arms or y not in arms:
            continue
        cells = []
        for sel in (lambda r: r['kappa'] < 3e4, lambda r: r['kappa'] >= 3e4):
            q = [r['median'][x] / r['median'][y] for r in R if sel(r)]
            q = [v for v in q if math.isfinite(v)]
            cells.append('%.2f (%.2f to %.2f; %d of %d below 1)' % (float(np.median(q)), min(q), max(q), sum(v < 1 for v in q), len(q))
                         if q else '-')
        L.append('| %s / %s | %s | %s |' % (x, y, cells[0], cells[1]))
    tw = last_training_worse([a.b_models] + a.models)
    L += ['', '### Training spectra worse than s_1024 at the last epoch, and the training penalty', '',
          '| run | worse than s_1024 | penalty |', '|---|---|---|'] + ['| %s | %.1f%% | %.2f |' % (k, v[0], v[1]) for k, v in tw.items()]
    with open(a.out, 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
