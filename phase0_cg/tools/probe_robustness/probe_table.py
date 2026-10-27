#!/usr/bin/env python
"""Pivot probe-budget evaluations into the register's table shape.

Reads every suitesparse_eval_*PROBE<n>*_rhs<seed> directory, pairs the seeds,
and prints one row per probe budget per model -- twice. The second table
charges the Lanczos probe's own matrix-vector products, which both methods
pay once and which eval_ratio.py ignores. The correction is largest at the
longest probe, i.e. where AutoSpec currently looks best.

Usage:
    python src/scripts/analysis/probe_table.py            # every model found
    python src/scripts/analysis/probe_table.py COND16     # matching models only
"""
import glob
import json
import os
import re
import sys

import numpy as np

TOL = 1e-10
DEFAULT_AUTOSPEC_MATVECS = 12
# register column order
MATRIX_ORDER = ['thermal1', 'Dubcova2', 'circuit', 'fem']


def first_below(hist, tol):
    idx = np.nonzero(np.asarray(hist, dtype=float) < tol)[0]
    return int(idx[0]) if idx.size else None


def short(matrix):
    return matrix.split('_')[-1] if '_' in matrix else matrix


def collect(patterns, assume=None):
    """(model, probe, matrix) -> {seed: run}."""
    runs = {}
    for f in sorted(glob.glob('checkpoints/**/*stats.npz', recursive=True)):
        p = f.split(os.sep)
        if len(p) < 6:
            continue
        tagdir, matrix = p[1], p[2]
        if not tagdir.startswith('suitesparse_eval_'):
            continue
        tag = tagdir[len('suitesparse_eval_'):]
        if '_rhs' not in tag:
            continue
        tag, seed = tag.rsplit('_rhs', 1)

        m = re.search(r'PROBE(\d+)', tag, re.IGNORECASE)
        if m is not None:
            probe = int(m.group(1))
        elif assume is not None:
            # A board run. Its probe budget is in neither the tag nor, for
            # anything predating the provenance edit, the summary -- so it is
            # admitted only on an explicit --assume-probe, and flagged below.
            probe = assume
        else:
            continue
        # whatever is left of the tag identifies the model; the original
        # sweep recorded no model at all, hence the fallback label.
        model = re.sub(r'_?PROBE\d+_?', '_', tag, flags=re.IGNORECASE)
        model = re.sub(r'_\d+_\d+$', '', model).strip('_')
        model = model or 'NOSTRUCT(legacy)'
        if m is None:
            model += '~'
        # matched against the full tag, which still carries the training seed:
        # 'NOSTRUCT' alone would pull in both seed pairs and merge them.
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

        cheb_cost, probe_cost = 11, probe
        sfile = f[:-len('stats.npz')] + 'summary.json'
        if os.path.exists(sfile):
            with open(sfile) as fh:
                s = json.load(fh)
            cheb_cost = int(s.get('chebyshev_degree', 11))
            # written by the provenance edit; older runs fall back to the tag
            probe_cost = int(s.get('autospec_probe_iters', probe))

        mm = re.search(r'autospec_model_degree_(\d+)', f)
        auto_cost = int(mm.group(1)) + 2 if mm else DEFAULT_AUTOSPEC_MATVECS

        bucket = runs.setdefault((model, probe, short(matrix)), {})
        if seed in bucket:
            print('  WARNING: two runs map to %s / probe %d / %s / rhs%s -- '
                  'narrow the pattern' % (model, probe, short(matrix), seed))
        bucket[seed] = {
            'auto': np.asarray(d['hist_rel_res_autospec'], dtype=float),
            'cheb': np.asarray(d['hist_rel_res_chebyshev'], dtype=float),
            'auto_cost': auto_cost,
            'cheb_cost': cheb_cost,
            'probe_cost': probe_cost,
        }
    return runs


def ratios(seeds, charge_probe):
    """Paired-seed work ratio, or None if no seed pair converged."""
    pa, pc, dropped = [], [], 0
    for s in sorted(seeds):
        r = seeds[s]
        ia, ic = first_below(r['auto'], TOL), first_below(r['cheb'], TOL)
        if ia is None or ic is None:
            dropped += 1
            continue
        pa.append(ia)
        pc.append(ic)
    if not pa:
        return None, 0, dropped
    r = next(iter(seeds.values()))
    extra = r['probe_cost'] if charge_probe else 0
    wa = float(np.mean(pa)) * r['auto_cost'] + extra
    wc = float(np.mean(pc)) * r['cheb_cost'] + extra
    return wa / wc, len(pa), dropped


def table(runs, charge_probe, title):
    models = sorted({k[0] for k in runs})
    mats = [m for m in MATRIX_ORDER if any(k[2] == m for k in runs)]
    mats += sorted({k[2] for k in runs} - set(mats))

    print('\n' + title)
    print('-' * len(title))
    head = '%-18s %6s' % ('model', 'probe')
    head += ''.join('%14s' % m for m in mats)
    print(head)
    for model in models:
        probes = sorted({k[1] for k in runs if k[0] == model}, reverse=True)
        for probe in probes:
            cells = []
            for m in mats:
                seeds = runs.get((model, probe, m))
                if not seeds:
                    cells.append('%14s' % '-')
                    continue
                r, n, drop = ratios(seeds, charge_probe)
                if r is None:
                    cells.append('%14s' % 'no conv')
                else:
                    mark = '' if drop == 0 else '*'
                    cells.append('%14s' % ('%.3f%s [%d]' % (r, mark, n)))
            print('%-18s %6d' % (model, probe) + ''.join(cells))
    print('\n[n] = converged seed pairs; * = at least one seed dropped; ~ = probe budget assumed, not recorded')


def main():
    argv = list(sys.argv[1:])
    assume = None
    if '--assume-probe' in argv:
        i = argv.index('--assume-probe')
        assume = int(argv[i + 1])
        del argv[i:i + 2]
    runs = collect(argv, assume)
    if not runs:
        print('no probe-sweep runs found under checkpoints/')
        return
    table(runs, False, 'Work ratio vs Chebyshev, solve only (tol %.0e)' % TOL)
    table(runs, True, 'Work ratio vs Chebyshev, probe charged (tol %.0e)' % TOL)


if __name__ == '__main__':
    main()
