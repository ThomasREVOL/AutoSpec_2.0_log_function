#!/usr/bin/env python
"""Paired-seed work-ratio analysis for SuiteSparse evaluation runs.

A seed counts only if BOTH methods reached the tolerance. Runs that did not
converge are reported explicitly rather than dropped -- an asymmetric drop is
what produced the false shipsec5 result.

Usage:
    python src/scripts/analysis/eval_ratio.py              # every tag
    python src/scripts/analysis/eval_ratio.py FAULT EMILIA # matching tags only
"""
import glob
import json
import os
import sys

import numpy as np

AUTOSPEC_MATVECS = 12          # 1 (A.p) + 11 preconditioner applications
TOLS = (1e-9, 1e-10)


def first_below(hist, tol):
    idx = np.nonzero(np.asarray(hist, dtype=float) < tol)[0]
    return int(idx[0]) if idx.size else None


def collect(patterns):
    runs = {}
    for f in sorted(glob.glob('checkpoints/**/*stats.npz', recursive=True)):
        p = f.split(os.sep)
        if len(p) < 6:                        # legacy untagged directory
            continue
        tagdir, matrix = p[1], p[2]
        if not tagdir.startswith('suitesparse_eval_'):
            continue
        tag = tagdir[len('suitesparse_eval_'):]
        if '_rhs' not in tag:
            continue
        tag, seed = tag.rsplit('_rhs', 1)
        if patterns and not any(w.upper() in tag.upper() for w in patterns):
            continue

        try:
            d = np.load(f, allow_pickle=True)
        except Exception as exc:
            print('  skipped unreadable %s (%s)' % (f, exc))
            continue
        if 'hist_rel_res_autospec' not in d.files:
            continue
        if 'hist_rel_res_chebyshev' not in d.files:
            continue

        cheb_cost = 11
        sfile = f[:-len('stats.npz')] + 'summary.json'
        if os.path.exists(sfile):
            with open(sfile) as fh:
                cheb_cost = int(json.load(fh).get('chebyshev_degree', 11))

        runs.setdefault((tag, matrix), {})[seed] = {
            'auto': np.asarray(d['hist_rel_res_autospec'], dtype=float),
            'cheb': np.asarray(d['hist_rel_res_chebyshev'], dtype=float),
            'cheb_cost': cheb_cost,
        }
    return runs


def main():
    runs = collect(sys.argv[1:])
    if not runs:
        print('no matching runs found under checkpoints/')
        return

    for (tag, matrix), seeds in sorted(runs.items()):
        cheb_cost = next(iter(seeds.values()))['cheb_cost']
        print('\n%s  |  %s' % (tag, matrix))
        print('  cost/iter: autospec %d matvecs, chebyshev %d (degree %d)'
              % (AUTOSPEC_MATVECS, cheb_cost, cheb_cost))

        for tol in TOLS:
            pa, pc, dropped = [], [], []
            for s in sorted(seeds):
                r = seeds[s]
                ia, ic = first_below(r['auto'], tol), first_below(r['cheb'], tol)
                if ia is None or ic is None:
                    who = []
                    if ia is None:
                        who.append('autospec ends %.2e' % r['auto'][-1])
                    if ic is None:
                        who.append('chebyshev ends %.2e' % r['cheb'][-1])
                    dropped.append('rhs%s (%s)' % (s, '; '.join(who)))
                    continue
                pa.append(ia)
                pc.append(ic)

            if not pa:
                print('  tol %-7.0e  NO PAIRED SEED CONVERGED' % tol)
            else:
                ma, mc = float(np.mean(pa)), float(np.mean(pc))
                ratio = (ma * AUTOSPEC_MATVECS) / (mc * cheb_cost)
                print('  tol %-7.0e  autospec %6.1f it  chebyshev %6.1f it '
                      ' ->  work ratio %.3f   [%d/%d seeds]'
                      % (tol, ma, mc, ratio, len(pa), len(seeds)))
            for msg in dropped:
                print('      DROPPED %s' % msg)


if __name__ == '__main__':
    main()
