#!/usr/bin/env python
"""Paired summary of the combined (log input + penalty 0.3) and log-input-alone runs by seed, from the per-matrix CSVs of
robustness.py (Part D), condition_number.py (Part C) and dense_grid.py (Part F). Stuck-seed task, 7 November.

  - Part D, dimension 1000 (10,240 spectra) and the training sizes: the fraction below the 1024-term series (residual
    above its floored residual, the CSV's neumann_1024_floored_residual), overall and by condition-number band; the mean
    score by band.
  - Part F (the edge): per set from 1e5 up, the count of matrices with a residual of at least 1 at the eigenvalues.
  - Part C: per set at 3e5 and 1e6, the model's mean score as a multiple of the 5 x 3 composition's.

    python phase1_logm/tools/step1/paired_eval.py --tag n7 --dir job_summary/2026-11-07
"""
import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np

BANDS = [0, 1e2, 3e2, 1e3, 1e4, 3e4, 1e5, 1e7]
LABELS = ['%g-%g' % (a, b) if b < 1e7 else '>%g' % a for a, b in zip(BANDS[:-1], BANDS[1:])]


def short(m):
    return ('comb' if 'neu03' in m else 'alone'), int(re.search(r'seed_(\d+)', m).group(1))


def band(k):
    return LABELS[int(np.searchsorted(BANDS, k, side='right')) - 1]


def table(head, rows):
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for r in rows:
        print('| ' + ' | '.join(r) + ' |')
    print()


def part_d(path):
    # (set kind, model) -> band -> list of (fail, score)
    d = defaultdict(lambda: defaultdict(list))
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if 'seed_' not in r['model']:
                continue
            kind = 'dimension 1000' if r['set'].startswith('dimension') else 'training sizes'
            fail = float(r['residual']) > float(r['neumann_1024_floored_residual'])
            d[(kind, r['model'])][band(float(r['kappa']))].append((fail, float(r['score'])))
    for kind in ['dimension 1000', 'training sizes']:
        models = sorted((m for k, m in d if k == kind), key=lambda m: (short(m)[1], short(m)[0]))
        print('### Part D, %s: below the floored 1024-term series\n' % kind)
        n = d[(kind, models[0])]
        rows = [['(matrices)', '', str(sum(len(v) for v in n.values()))] + [str(len(n.get(b, []))) for b in LABELS]]
        srows = []
        for m in models:
            arm, seed = short(m)
            allv = [x for v in d[(kind, m)].values() for x in v]
            rows.append([arm, str(seed), '%.2f%%' % (100 * np.mean([x[0] for x in allv]))]
                        + ['%.1f%%' % (100 * np.mean([x[0] for x in d[(kind, m)][b]])) if d[(kind, m)].get(b) else '-'
                           for b in LABELS])
            srows.append([arm, str(seed), '%.0f' % np.mean([x[1] for x in allv])]
                         + ['%.0f' % np.mean([x[1] for x in d[(kind, m)][b]]) if d[(kind, m)].get(b) else '-'
                            for b in LABELS])
        table(['arm', 'seed', 'all'] + LABELS, rows)
        print('Mean score by band, %s:\n' % kind)
        table(['arm', 'seed', 'all'] + LABELS, srows)


def part_f(path):
    d = defaultdict(lambda: [0, 0])
    sets = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if 'seed_' not in r['model'] or not re.search(r'1e5|3e5|1e6', r['set']):
                continue
            if r['set'] not in sets:
                sets.append(r['set'])
            x = d[(r['model'], r['set'])]
            x[0] += float(r['residual_eigenvalues']) >= 1
            x[1] += 1
    models = sorted({m for m, _ in d}, key=lambda m: (short(m)[1], short(m)[0]))
    print('### Part F, residual of at least 1 at the eigenvalues\n')
    table(['arm', 'seed'] + sets, [[*map(str, short(m))] + ['%d / %d' % tuple(d[(m, s)]) for s in sets] for m in models])


def part_c(path):
    d = defaultdict(list)
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if not re.search(r'3e\+05|1e\+06', r['set']) or not r['score']:
                continue
            if 'seed_' in r['method'] or '5 x 3' in r['method']:
                d[(r['method'], r['set'])].append(float(r['score']))
    sets = sorted({s for _, s in d})
    ref = {s: np.mean(d[(m, s)]) for m, s in d if '5 x 3' in m}
    models = sorted({m for m, _ in d if 'seed_' in m}, key=lambda m: (short(m)[1], short(m)[0]))
    print('### Part C, mean score as a multiple of the 5 x 3 composition\n')
    table(['arm', 'seed'] + sets, [[*map(str, short(m))] + ['%.1f' % (np.mean(d[(m, s)]) / ref[s]) for s in sets]
                                   for m in models])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    part_d(os.path.join(a.dir, 'step1_robustness_%s.csv' % a.tag))
    part_f(os.path.join(a.dir, 'step1_dense_grid_%s.csv' % a.tag))
    part_c(os.path.join(a.dir, 'step1_condition_number_%s.csv' % a.tag))


if __name__ == '__main__':
    main()
