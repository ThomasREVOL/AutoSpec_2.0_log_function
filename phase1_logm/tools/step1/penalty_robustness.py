#!/usr/bin/env python
"""Part D on the models trained with the per-matrix penalty (loss log_ratio_exp_neu_1), paired by seed with the
exact runs they continue (asked by the head on 5 November).

Reads the per-matrix CSV that robustness.py writes (--csv there; every model's residual at the eigenvalue level,
in float64) and counts, per model, the matrices below the 1024-term Neumann series floored at 2^-24 (Part D's
floor, float32's unit roundoff) and at 2^-16 (the training floor, NEU_FLOOR in src/utils/train_utils.py): a
matrix fails when its residual is above max((1 - 1/kappa)^1024, floor). Also the residuals above 1 and the
matrices below the 10-term series (score below 1). Tables: overall, by condition number and by size, for the
seeds trained both ways (exact, then the penalty) and for the penalty's other seeds.

    python phase1_logm/tools/step1/penalty_robustness.py --csv job_summary/2026-11-05/step1_robustness_neu1.csv [--out MD]

Writes phase1_logm/results/step1_penalty_robustness.md.
"""
import argparse
import csv
import datetime
import math
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
FLOORS = {'2^-24': 2.0 ** -24, '2^-16': 2.0 ** -16}
TERMS = 1024
BANDS = [(0, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, math.inf)]
SIZES = [100, 200, 500, 1000, 2000]
ARMS = [('exact', 'quadratic_e1300_exact_seed_%d_plateau_model'), ('penalty', 'quadratic_e1300_neu1_seed_%d_plateau_model')]


def load(path):
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d = data[r['set']][r['model']]
            d.append((float(r['kappa']), int(r['size']), float(r['residual']), float(r['score'])))
    return {s: {m: np.array(v) for m, v in models.items()} for s, models in data.items()}


def fails(a, floor):
    kappa, res = a[:, 0], a[:, 2]
    log_ref = np.maximum(TERMS * np.log1p(-1 / kappa), math.log(floor))
    return np.log(res) > log_ref


def band_name(lo, hi):
    return '%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf')


def pct(mask, sel=None):
    sel = np.ones_like(mask, dtype=bool) if sel is None else sel
    return '%.1f%%' % (100 * mask[sel].mean()) if sel.any() else '-'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', '2026-11-05', 'step1_robustness_neu1.csv'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_penalty_robustness.md'))
    a = ap.parse_args()

    data = load(a.csv)
    seeds = sorted({int(re.search(r'seed_(\d+)', m).group(1)) for s in data.values() for m in s if '_neu1_' in m})
    paired = [s for s in seeds if any(ARMS[0][1] % s in d for d in data.values())]
    unpaired = [s for s in seeds if s not in paired]
    rows = [(arm, s, pattern % s) for s in paired for arm, pattern in ARMS] + [('penalty', s, ARMS[1][1] % s) for s in unpaired]

    lines = ['# Part D on the models trained with the per-matrix penalty, paired by seed with the exact runs', '',
             'Written by `phase1_logm/tools/step1/penalty_robustness.py` on %s from `%s` (robustness.py\'s per-matrix '
             'residuals, float64, eigenvalue level). Exact: loss log_ratio_exp under state_norm exact '
             '(`job_summary/2026-11-04/q1300_exact`); penalty: log_ratio_exp_neu_1, the same plus the per-matrix '
             'penalty, same seeds, spectra and starting network (`job_summary/2026-11-05/q1300_neu1`). A matrix '
             'fails when its residual is above the 1024-term series floored at 2^-24 (Part D\'s floor) or 2^-16 (the '
             'training floor). The hypothesis, stated before the run, is in `step1_robustness_neu1.md`.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), os.path.relpath(a.csv, ROOT).replace(os.sep, '/')), '']
    for set_name, models in data.items():
        lines += ['## %s' % set_name, '', '| Seed | Loss | Mean score | Below the series, floor 2^-24 | floor 2^-16 | '
                  'Residual above 1 | Below the 10-term series |', '|---|---|---|---|---|---|---|']
        for arm, s, m in rows:
            v = models[m]
            lines.append('| %d | %s | %.1f | %d (%s) | %d (%s) | %d | %d |' % (
                s, arm, v[:, 3].mean(), fails(v, FLOORS['2^-24']).sum(), pct(fails(v, FLOORS['2^-24'])),
                fails(v, FLOORS['2^-16']).sum(), pct(fails(v, FLOORS['2^-16'])), (v[:, 2] > 1).sum(), (v[:, 3] < 1).sum()))
        k = next(iter(models.values()))[:, 0]
        lines += ['', 'Below the series by condition number, floor 2^-24 / 2^-16, as a share of the band\'s matrices:', '',
                  '| Seed | Loss | ' + ' | '.join(band_name(*b) for b in BANDS) + ' |', '|---|---|' + '---|' * len(BANDS),
                  '| (matrices) | | ' + ' | '.join(str(int(((k >= lo) & (k < hi)).sum())) for lo, hi in BANDS) + ' |']
        for arm, s, m in rows:
            v = models[m]
            f24, f16 = fails(v, FLOORS['2^-24']), fails(v, FLOORS['2^-16'])
            sel = [(v[:, 0] >= lo) & (v[:, 0] < hi) for lo, hi in BANDS]
            lines.append('| %d | %s | %s |' % (s, arm, ' | '.join('%s / %s' % (pct(f24, x), pct(f16, x)) for x in sel)))
        sizes = sorted(set(next(iter(models.values()))[:, 1].astype(int)))
        if len(sizes) > 1:
            lines += ['', 'Below the series by size, floor 2^-24 / 2^-16:', '',
                      '| Seed | Loss | ' + ' | '.join(str(d) for d in sizes) + ' |', '|---|---|' + '---|' * len(sizes)]
            for arm, s, m in rows:
                v = models[m]
                f24, f16 = fails(v, FLOORS['2^-24']), fails(v, FLOORS['2^-16'])
                lines.append('| %d | %s | %s |' % (s, arm, ' | '.join('%s / %s' % (pct(f24, v[:, 1] == d), pct(f16, v[:, 1] == d))
                                                                     for d in sizes)))
        lines.append('')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
