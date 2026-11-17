#!/usr/bin/env python
"""Tables of the oracle check (phase1_logm/results/step2_oracle.md) from the outputs of oracle_coeffs.py (Part 1),
oracle_features.py (Part 2) and oracle_interval.py (Part 3, if present), in job_summary/2026-11-15/oracle/.
Writes oracle.md there, and oracle_by_kappa.csv with the columns of job_summary/2026-11-15/methods_by_kappa.csv (arm
"oracle"); --append_methods also appends those rows to methods_by_kappa.csv (once).

    python phase1_logm/tools/step2/oracle_report.py [--append_methods]
"""
import argparse
import csv
import json
import os
import statistics as st

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
D = os.path.join(ROOT, 'job_summary', '2026-11-15', 'oracle')
KAPS = [1e2, 1e3, 1e4, 1e5, 1e6]
BANDS = [(0, 1e2, 'below 1e2'), (1e2, 3e2, '1e2 to 3e2'), (3e2, 1e3, '3e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'),
         (1e4, 3e4, '1e4 to 3e4'), (3e4, 1e5, '3e4 to 1e5'), (1e5, float('inf'), 'above 1e5')]


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else float('nan')


def ratio_cell(q):
    return '%.2f (%.2f to %.2f; %d of %d below 1)' % (med(q), min(q), max(q), sum(x < 1 for x in q), len(q))


def realistic_table(recs, title):
    L = ['', '### ' + title, '',
         '| κ | matrices | oracle error (f32 dense) | oracle (f64 diag) | WK | method 1 | oracle / WK | oracle / method 1 | '
         'Chebyshev / ISS-NS for oracle | for WK | for method 1 | L-BFGS gain in its last fifth (digits, median, max) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    groups = [(k, [r for r in recs if abs(r['kappa'] / k - 1) < 0.5]) for k in KAPS] + [('κ ≤ 1e4', [r for r in recs if r['kappa'] < 3e4])]
    for k, s in groups:
        if not s:
            continue
        p = lambda a, i: med([r['products'][a][i] for r in s])  # noqa: E731
        L.append('| %s | %d | %.1e | %.1e | %.1e | %.1e | %s | %s | %.0f / %.0f | %.0f / %.0f | %.0f / %.0f | %.2g, %.2g |' % (
            k if isinstance(k, str) else '%.0e' % k, len(s), med([r['err32']['oracle'] for r in s]),
            med([r['err64']['oracle'] for r in s]), med([r['WK'] for r in s]), med([r['s2int'] for r in s]),
            ratio_cell([r['err32']['oracle'] / r['WK'] for r in s]), ratio_cell([r['err32']['oracle'] / r['s2int'] for r in s]),
            p('oracle', 0), p('oracle', 1), p('WK', 0), p('WK', 1), p('s2int', 0), p('s2int', 1),
            med([r['last_fifth_digits'] for r in s]), max(r['last_fifth_digits'] for r in s)))
    q = [r['err32']['oracle'] / r['err64']['oracle'] for r in recs]
    L.append('')
    L.append('float32 dense / float64 diagonal oracle error: median %.2f, max %.2f; the oracle comes from the optimizer on '
             '%d of %d matrices (otherwise a start).' % (med(q), max(q), sum(r['source'] == 'optimized' for r in recs), len(recs)))
    return L


def built_table(recs):
    L = ['', '### Built sample (dimension 1000; float32 diagonal recurrence, as every arm on the built set)', '',
         '| κ band | spectra | oracle (f32) | oracle (f64) | WK | method 1 | oracle / WK | oracle / method 1 | '
         'Chebyshev / ISS-NS for oracle | for WK | worse than s_1024: oracle f32 / oracle f64 / WK | L-BFGS gain in its last fifth (median, max) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for lo, hi, name in BANDS:
        s = [r for r in recs if lo <= r['kappa'] < hi]
        if not s:
            continue
        p = lambda a, i: med([r['products'][a][i] for r in s])  # noqa: E731
        w = lambda k: '%.0f%%' % (100 * np.mean([r['worse_than_s1024'][k] for r in s]))  # noqa: E731
        L.append('| %s | %d | %.1e | %.1e | %.1e | %.1e | %s | %s | %.0f / %.0f | %.0f / %.0f | %s / %s / %s | %.2g, %.2g |' % (
            name, len(s), med([r['err32']['oracle'] for r in s]), med([r['err64']['oracle'] for r in s]),
            med([r['WK'] for r in s]), med([r['s2int'] for r in s]),
            ratio_cell([r['err32']['oracle'] / r['WK'] for r in s]), ratio_cell([r['err32']['oracle'] / r['s2int'] for r in s]),
            p('oracle', 0), p('oracle', 1), p('WK', 0), p('WK', 1), w('oracle f32'), w('oracle f64'), w('WK f32'),
            med([r['last_fifth_digits'] for r in s]), max(r['last_fifth_digits'] for r in s)))
    q = [r['err32']['oracle'] / r['err64']['oracle'] for r in recs]
    L.append('')
    L.append('float32 / float64 oracle error: median %.2f, max %.2f.' % (med(q), max(q)))
    return L


def interval_table(recs, part1):
    """part1: {name: Part 1 record}; matrices without a Part 1 record are left out."""
    recs = [dict(r, oracle=part1[r['name']]['err32']['oracle']) for r in recs if r['name'] in part1]
    L = ['', '## Part 3: the best coefficients given the interval only', '',
         '| test set | κ | matrices | WK | interval optimum | oracle | WK / interval optimum (on the matrices) | '
         'interval optimum / oracle | in distribution: WK / interval optimum |', '|---|---|---|---|---|---|---|---|---|']
    for ts in ('T94', 'held-out'):
        for k in KAPS:
            s = [r for r in recs if r['set'] == ts and abs(r['kappa'] / k - 1) < 0.5]
            if not s:
                continue
            L.append('| %s | %.0e | %d | %.1e | %.1e | %.1e | %.2f | %.2f | %.2f |' % (
                ts, k, len(s), med([r['WK'] for r in s]), med([r['interval_opt'] for r in s]), med([r['oracle'] for r in s]),
                med([r['WK'] / r['interval_opt'] for r in s]), med([r['interval_opt'] / r['oracle'] for r in s]),
                med([r['val_WK'] / r['val_interval_opt'] for r in s])))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--append_methods', action='store_true')
    a = ap.parse_args()
    R = {s: json.load(open(os.path.join(D, 'oracle_%s.json' % s)))['records'] for s in ('t94', 'heldout', 'built')
         if os.path.exists(os.path.join(D, 'oracle_%s.json' % s))}
    L = ['# Oracle check (DIAGNOSTIC, NOT A MODEL: coefficients fitted on each test matrix\'s own eigenvalues)', '',
         'Tools: `phase1_logm/tools/step2/oracle_coeffs.py`, `oracle_features.py`, `oracle_interval.py`, `oracle_report.py`.',
         'WK and method 1: median over seeds 8000 and 8100. Ratios: median over matrices of the per-matrix ratio.', '',
         '## Part 1: per-matrix oracle']
    if 't94' in R:
        L += realistic_table(R['t94'], "T94's 25 realistic matrices (float32 dense recurrence)")
    if 'heldout' in R:
        L += realistic_table(R['heldout'], 'The 13 held-out matrices (float32 dense recurrence)')
    if 'built' in R:
        L += built_table(R['built'])
    rows = []
    for s, ts in (('t94', 'T94'), ('heldout', 'heldout')):
        for k in KAPS:
            g = [r for r in R.get(s, []) if abs(r['kappa'] / k - 1) < 0.5]
            if g:
                rows.append([ts, 'oracle', '%.0e' % k, '%.3g' % med([r['err32']['oracle'] for r in g]),
                             '%.3g' % med([r['err32']['oracle'] / r['s2int'] for r in g]),
                             sum(r['err32']['oracle'] > 1 for r in g), len(g)])
    for lo, hi, name in BANDS:
        g = [r for r in R.get('built', []) if lo <= r['kappa'] < hi]
        if g:
            rows.append(['built', 'oracle', name, '%.3g' % med([r['err32']['oracle'] for r in g]),
                         '%.3g' % (med([r['err32']['oracle'] for r in g]) / med([r['s2int'] for r in g])), '', ''])
    with open(os.path.join(D, 'oracle_by_kappa.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['test_set', 'arm', 'kappa', 'median_error', 'median_ratio_to_method1', 'diverged_of_n', 'n'])
        w.writerows(rows)
    if a.append_methods:
        path = os.path.join(ROOT, 'job_summary', '2026-11-15', 'methods_by_kappa.csv')
        existing = list(csv.reader(open(path)))
        if any(r[1] == 'oracle' for r in existing[1:]):
            print('methods_by_kappa.csv already has oracle rows; not appended')
        else:
            with open(path, 'a', newline='') as fh:
                csv.writer(fh).writerows(rows)
            print('appended %d oracle rows to methods_by_kappa.csv' % len(rows))
    fpath = os.path.join(D, 'features.md')
    if os.path.exists(fpath):
        L += ['', '## Part 2: feature ranges (from features.md)', ''] + open(fpath, encoding='utf-8').read().splitlines()[2:]
    ipath = os.path.join(D, 'interval_opt.json')
    if os.path.exists(ipath):
        part1 = {r['name']: r for s in ('t94', 'heldout') for r in R.get(s, [])}
        L += interval_table(json.load(open(ipath))['records'], part1)
    open(os.path.join(D, 'oracle.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
