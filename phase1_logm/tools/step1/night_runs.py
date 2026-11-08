#!/usr/bin/env python
"""The runs of the night of 5 to 6 November against their twins (sessions/tasks/2026-11-05_composition_start.md and
the head's brief of 6 November):
  - B, the log-eigenvalue input, quadratic, exact: q1300_inlog, paired by seed with q1300_exact (8000 to 8300);
  - the linear arm with the log input, rms: l1300_inlog, paired with l1300_nocond (6000 and 7000);
  - the per-matrix penalty at weight 0.3: q1300_neu03, paired with q1300_exact and q1300_neu1 (8000 and 8100).

Parts (--parts, default all):
  usability  plateau.json (usable, collapses in the plateau, held-out) and the collapses after start-up (the first
             10% of training), from plot_collapses.load;
  parta      Part A's held-out draw (640, dimension 1000), eigenvalue level, float64: mean score per kappa band,
             with the 2 x 6 and 5 x 3 compositions;
  partd      Part D's two sets (10,240 at dimension 1000; 2,048 at each training size), read from the per-matrix CSV
             of robustness.py (--csv): mean score per band; matrices below the 1024-term series floored at 2^-24
             (the CSV's column) and at 2^-16; residuals above 1;
  linear     the linear models as a share of Chebyshev of degree 12, the score's normalized residual 2e / (1 + e)
             with e = 1 / T_12((k + 1) / (k - 1)) (the head's linear_small_kappa.py; it reproduces CONTEXT's 14.2):
             the mean over each band of the matrices' ratios, on Part A's draw and Part D's two sets;
  loss       the trainer's loss split (log_ratio_exp, float32): L_obj (mean 1 / score) and L_reg (the guard
             exp(15 (r - 1))) on Part A's draw and on 256 spectra at each training size, all and kappa < 1e3;
  mapped     Parts C and F at kappa = 1e5 to 1e6, from the CSVs of condition_number.py and dense_grid.py (--c-csv,
             --f-csv: the exact twins' of 4 November and B's): residuals of at least 1 at the eigenvalues, on the
             interval and below lambda_min (Part F), and the score as a multiple of 5 x 3's (Part C);
  leff       lambda_min / l_eff and the Chebyshev-equivalent degree (effective_interval.py's measure), on Part A's
             draw and on Part D's dimension-1000 set (kappa below 1e3, and every 8th above); the linear models with
             Chebyshev 12 as reference.

    python phase1_logm/tools/step1/night_runs.py --csv job_summary/2026-11-06/step1_robustness_night.csv [--parts ...]

Prints markdown tables; --out writes them to a file as well. Part A's draw comes from condition_number.part_a_draw,
which reseeds the generator's two random sources first, so it is the same draw wherever it is called.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import types
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import matrix_product_baselines as M  # noqa: E402
import condition_number as C  # noqa: E402
import effective_interval as E  # noqa: E402
from robustness import REFERENCES  # noqa: E402
from plot_collapses import load as load_collapses  # noqa: E402
from utils.train_utils import compute_linsolve_loss  # noqa: E402

JS = os.path.join(ROOT, 'job_summary')
DIRS = {'exact': os.path.join(JS, '2026-11-04', 'q1300_exact'), 'inlog': os.path.join(JS, '2026-11-06', 'q1300_inlog'),
        'neu1': os.path.join(JS, '2026-11-05', 'q1300_neu1'), 'neu03': os.path.join(JS, '2026-11-06', 'q1300_neu03'),
        'lin': os.path.join(JS, '2026-11-03', 'l1300_nocond'), 'lin_log': os.path.join(JS, '2026-11-06', 'l1300_inlog'),
        'inlog_neu03': os.path.join(JS, '2026-11-06', 'q1300_inlog_neu03')}
NEW = ('inlog', 'lin_log', 'neu03', 'inlog_neu03')
COMPS = {'2 x 6': list(REFERENCES)[0], '5 x 3': list(REFERENCES)[1]}
QBANDS = [(0, 30), (30, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, 1e6)]
FAIL_BANDS = [(0, 1e2), (1e2, 3e2), (3e2, 1e3), (1e3, math.inf)]
LBANDS = [(0, 30), (30, 1e2), (1e2, 1e3), (1e3, math.inf)]
LOSS_ARGS = types.SimpleNamespace(loss='log_ratio_exp', normalize='max', cond_eps=1e-8, cond_relative='True')
PART_D_SETS = {'dimension 1000': 'dimension 1000', 'training sizes': 'training sizes'}

OUT = []


def emit(line=''):
    OUT.append(line)
    print(line)


def short(name):
    return (name.replace('_plateau_model', '').replace('quadratic_e1300_', '').replace('linear_e1300_', 'linear ')
            .replace('_seed_', ' '))


def band_label(lo, hi):
    f = lambda x: '%g' % x if x < 1e3 else ('%.0e' % x).replace('e+0', 'e').replace('e+', 'e')  # noqa: E731
    return 'below %s' % f(hi) if lo == 0 else ('above %s' % f(lo) if hi == math.inf else '%s to %s' % (f(lo), f(hi)))


def table(header, rows):
    emit('| ' + ' | '.join(header) + ' |')
    emit('|' + '---|' * len(header))
    for r in rows:
        emit('| ' + ' | '.join(r) + ' |')
    emit()


def load_dirs(keys, seeds=None):
    out = {}
    for key in keys:
        if not os.path.isdir(DIRS[key]):
            print('missing:', DIRS[key])
            continue
        for name, (m, tr) in M.load_models([DIRS[key]]).items():
            s = short(name)
            if seeds is None or int(s.split()[-1]) in seeds:
                out[s] = (m, tr)
    return out


def ordered(names):
    return sorted(names, key=lambda s: (s.split()[-1], s))


# ------------------------------------------------------------------------------------------------ usability

def usability():
    emit('## Usability')
    emit()
    rows = []
    for key in NEW:
        for p in sorted(glob.glob(os.path.join(DIRS[key], '*_plateau.json'))):
            j = json.load(open(p))
            c = load_collapses(p.replace('_plateau.json', '_stdout.log'), '')
            rows.append([short(os.path.basename(p)[:-len('_plateau.json')]), str(j['usable']), str(j['collapses']),
                         '%.2f' % j['median_held_out'], '%d (%d after start-up)' % (len(c['collapses']), c['after'])])
    table(['Run', 'Usable', 'Collapses in the plateau', 'Held-out (plateau model)', 'Collapses in training'], rows)


# ------------------------------------------------------------------------------------------------ Part A

def part_a(models):
    lam = C.part_a_draw()[640:]
    lam_s = M.scaled_by_norm_estimate(lam)
    kappa = C.kappa_of(lam)
    bands = [b for b in QBANDS if ((kappa >= b[0]) & (kappa < b[1])).any()]
    emit("## Part A's held-out draw (640), mean score by band")
    emit()
    rows = [['(matrices)'] + [str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in bands] + ['640']]
    scores = {name: M.score(f(lam), lam) for name, f in ((n, REFERENCES[c]) for n, c in COMPS.items())}
    for name, (m, tr) in models.items():
        if tr == 'quadratic':
            scores[name] = M.score(M.model_residuals(m, lam_s, torch.float64), lam)
    for name in list(COMPS) + ordered([n for n in scores if n not in COMPS]):
        s = scores[name]
        rows.append([name] + ['%.1f' % s[(kappa >= lo) & (kappa < hi)].mean() for lo, hi in bands] + ['%.1f' % s.mean()])
    table(['Model'] + [band_label(*b) for b in bands] + ['mean'], rows)


# ------------------------------------------------------------------------------------------------ Part D

def read_csv(paths):
    rows = defaultdict(lambda: defaultdict(list))         # set -> model -> [(kappa, residual, score, series)]
    done = set()                                          # models read from an earlier file
    for path in paths:
        here = set()
        for r in read_rows(path):
            if r['model'] in done:
                continue
            here.add(r['model'])
            key = next(k for k in PART_D_SETS if r['set'].startswith(k))
            rows[key][r['model']].append((float(r['kappa']), float(r['residual']), float(r['score']),
                                          float(r['neumann_1024_floored_residual'])))
        done |= here
    return {k: {m: torch.tensor(v, dtype=torch.float64) for m, v in d.items()} for k, d in rows.items()}


def part_d(data, quad_names):
    for set_name, d in data.items():
        any_model = next(iter(d.values()))
        kappa = any_model[:, 0]
        names = [COMPS[c] for c in COMPS] + ordered([n for n in d if short(n) in quad_names])
        label = lambda n: next((c for c, v in COMPS.items() if v == n), short(n))  # noqa: E731
        emit("## Part D, %s: mean score by band" % set_name)
        emit()
        rows = [['(matrices)'] + [str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in QBANDS]]
        for n in names:
            s = d[n][:, 2]
            rows.append([label(n)] + ['%.1f' % s[(kappa >= lo) & (kappa < hi)].mean() for lo, hi in QBANDS])
        table(['Model'] + [band_label(*b) for b in QBANDS], rows)
        emit("## Part D, %s: below the 1024-term series floored at 2^-24 / at 2^-16, share of each band; residual above 1"
             % set_name)
        emit()
        rows = [['(matrices)'] + [str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in FAIL_BANDS] + [str(len(kappa)), '']]
        for n in names:
            res, ser = d[n][:, 1], d[n][:, 3]
            f24, f16 = res > ser, res > ser.clamp_min(2.0 ** -16)
            cells = []
            for lo, hi in FAIL_BANDS:
                b = (kappa >= lo) & (kappa < hi)
                cells.append('%.1f / %.1f%%' % (100 * f24[b].double().mean(), 100 * f16[b].double().mean()))
            rows.append([label(n)] + cells + ['%.2f / %.2f%%' % (100 * f24.double().mean(), 100 * f16.double().mean()),
                                              str(int((res > 1).sum()))])
        table(['Model'] + [band_label(*b) for b in FAIL_BANDS] + ['all', 'residual > 1'], rows)


# ------------------------------------------------------------------------------------------------ linear arm

def cheb12_score(kappa):
    e = 1 / torch.cosh(12 * torch.acosh((kappa + 1) / (kappa - 1)))
    r = 2 * e / (1 + e)
    return torch.log(r.clamp_min(M.EPS)) / (M.T * torch.log1p(-1 / kappa))


def share_rows(scores, kappa):
    ref = cheb12_score(kappa)
    rows = [['(matrices)'] + [str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in LBANDS]]
    rows.append(['Chebyshev 12, mean score'] + ['%.2f' % ref[(kappa >= lo) & (kappa < hi)].mean() for lo, hi in LBANDS])
    for name in ordered(scores):
        s = scores[name]
        rows.append([name] + ['%.1f%%' % (100 * (s / ref)[(kappa >= lo) & (kappa < hi)].mean()) for lo, hi in LBANDS])
    return rows


def linear(models, data):
    lin = {n: m for n, (m, tr) in models.items() if tr == 'linear'}
    lam = C.part_a_draw()[640:]
    lam_s = M.scaled_by_norm_estimate(lam)
    kappa = C.kappa_of(lam).double()
    emit("## The linear arm as a share of Chebyshev 12 (mean of the matrices' ratios), Part A's held-out draw")
    emit()
    scores = {n: M.score(M.model_residuals(m, lam_s, torch.float64), lam) for n, m in lin.items()}
    table(['Model'] + [band_label(*b) for b in LBANDS], share_rows(scores, kappa))
    for set_name, d in data.items():
        names = [n for n in d if short(n) in lin]
        if not names:
            continue
        kappa = d[names[0]][:, 0]
        emit("## The linear arm as a share of Chebyshev 12, Part D, %s" % set_name)
        emit()
        table(['Model'] + [band_label(*b) for b in LBANDS], share_rows({short(n): d[n][:, 2] for n in names}, kappa))


# ------------------------------------------------------------------------------------------------ loss split

def loss(models):
    sets = {"Part A's draw": [M.scaled_by_norm_estimate(C.part_a_draw()[640:])],
            '256 per training size': [M.scaled_by_norm_estimate(C.draw(20261105 + n, 256, n)) for n in (100, 200, 500, 1000, 2000)]}
    emit('## The trainer\'s loss (log_ratio_exp, float32): L_obj / L_reg')
    emit()
    quad = {n: m for n, (m, tr) in models.items() if tr == 'quadratic'}
    rows = []
    for name in ordered(quad):
        m = quad[name].float()
        cells = []
        for lams in sets.values():
            for kmax in (None, 1e3):
                o, g = [], []
                for lam in lams:
                    x = (lam if kmax is None else lam[lam[:, 0] / lam[:, -1] < kmax]).float()
                    with torch.no_grad():
                        P, _, _ = m(x, model_input=None, normalize=True)
                        out = compute_linsolve_loss(P, x, 10, LOSS_ARGS)
                    o.append(out['loss_obj'].item()), g.append(out['loss_reg'].item())
                cells.append('%.4f / %.4f' % (sum(o) / len(o), sum(g) / len(g)))
        m.double()
        rows.append([name] + cells)
    table(['Model'] + ['%s, %s' % (s, k) for s in sets for k in ('all', 'kappa < 1e3')], rows)


# ------------------------------------------------------------------------------------------------ effective interval

def leff(models):
    lam_d = C.draw(E.PART_D_SEED, E.PART_D_SIZE, 1000)
    k_d = C.kappa_of(lam_d)
    keep = (k_d < 1e3) | (torch.arange(lam_d.shape[0]) % 8 == 0)
    sets = {"Part A's held-out draw": C.part_a_draw()[640:], "Part D's dimension-1000 set (kappa < 1e3, and every 8th above)": lam_d[keep]}
    for set_name, lam in sets.items():
        lam_s = M.scaled_by_norm_estimate(lam)
        kappa = C.kappa_of(lam)
        results = {'composition 2 x 6': E.measure_reference(64, lam_s), 'Chebyshev 12 (the linear arm\'s reference)': E.measure_reference(12, lam_s)}
        for name in ordered(models):
            results[name] = E.measure_model(models[name][0], lam_s)
        emit('## Effective interval, %s: median lambda_min / l_eff (interquartile range)' % set_name)
        emit()
        rows = [['(matrices)'] + [str(int(((kappa >= lo) & (kappa < hi)).sum())) for lo, hi in E.BANDS]]
        rows += [[n] + E.summary(*r[:2], kappa).split(' | ') for n, r in results.items()]
        table(['Polynomial'] + [E.band_name(*b) for b in E.BANDS], rows)
        emit('Chebyshev-equivalent degree, median: on [lambda_min, lambda_max] -> on [l_eff, lambda_max].')
        emit()
        k = kappa.double()
        rows = [[n] + E.degree_summary(E.cheb_degree(r[2], k), E.cheb_degree(r[2], k * r[0].double()), kappa).split(' | ')
                for n, r in results.items()]
        table(['Polynomial'] + [E.band_name(*b) for b in E.BANDS], rows)


# ------------------------------------------------------------------------------------------------ Parts C and F

def read_rows(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def mapped(f_paths, c_paths):
    """Part F (dense_grid.py) and Part C (condition_number.py) at kappa = 1e5 to 1e6, from their CSVs: one pair of
    files per configuration, the exact twins' from 4 November and B's. The sets must be the same matrices: checked
    on (set, matrix, kappa)."""
    f_rows = [r for p in f_paths for r in read_rows(p) if 'exact' in r['model'] and ('mapped' in r['set'] or 'natural' in r['set'])]
    keys = defaultdict(set)
    for r in f_rows:
        keys[short(r['model'])].add((r['set'], r['matrix'], r['kappa']))
    ref = keys[next(iter(keys))]
    emit('## Parts C and F at kappa = 1e5 to 1e6')
    emit()
    emit('Part F: the same matrices in every model\'s rows: %s.' % all(v == ref for v in keys.values()))
    emit()
    sets = sorted({r['set'] for r in f_rows}, key=lambda s: ('natural' in s, float(re.search(r'\de\d', s).group())))
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for r in f_rows:
        c = counts[short(r['model'])][r['set']]
        c[0] += 1
        c[1] += float(r['residual_eigenvalues']) >= 1
        c[2] += float(r['residual_interval']) >= 1
        c[3] += float(r['residual_extended_below']) >= 1
    emit('Part F: residual at least 1 at the eigenvalues / on [lambda_min, lambda_max] / on [lambda_min / 2, lambda_max], '
         'matrices per set (of 640 mapped, natural as drawn).')
    emit()
    rows = [[m] + ['%d / %d / %d' % tuple(counts[m][s][1:]) for s in sets] for m in ordered(counts)]
    table(['Model'] + sets, rows)
    c_rows = [r for p in c_paths for r in read_rows(p) if r['set'].startswith('prescribed') and
              any(t in r['set'] for t in ('1e+05', '3e+05', '1e+06'))]
    sc = defaultdict(lambda: defaultdict(list))
    for r in c_rows:
        sc[r['set']][r['method']].append(float(r['score']))
    c_sets = sorted(sc, key=lambda s: ('natural' in s, float(s.split()[1].rstrip(','))))
    comp = next(m for m in sc[c_sets[0]] if '5 x 3' in m)
    emit('Part C: mean score as a multiple of the 5 x 3 composition\'s; in brackets, matrices with a negative score '
         '(residual above 1).')
    emit()
    models = ordered({short(m) for s in sc for m in sc[s] if 'exact' in m})
    rows = []
    for m in models:
        cells = []
        for s in c_sets:
            full = next((k for k in sc[s] if short(k) == m), None)
            if full is None:
                cells.append('-')
                continue
            v = torch.tensor(sc[s][full])
            cells.append('%.2f (%d)' % (v.mean() / torch.tensor(sc[s][comp]).mean(), int((v < 0).sum())))
        rows.append([m] + cells)
    table(['Model'] + c_sets, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--csv', nargs='*', default=[os.path.join(JS, '2026-11-06', 'step1_robustness_night.csv')],
                    help='robustness.py CSVs; a model in several keeps the rows of the first file that has it')
    ap.add_argument('--f-csv', nargs='*', default=[os.path.join(JS, '2026-11-04', 'step1_dense_grid.csv'),
                                                    os.path.join(JS, '2026-11-06', 'step1_dense_grid_inlog.csv')]
                    + glob.glob(os.path.join(JS, '2026-11-06', 'step1_dense_grid_inlog_neu03.csv')))
    ap.add_argument('--c-csv', nargs='*', default=[os.path.join(JS, '2026-11-04', 'step1_condition_number.csv'),
                                                    os.path.join(JS, '2026-11-06', 'step1_condition_number_inlog.csv')]
                    + glob.glob(os.path.join(JS, '2026-11-06', 'step1_condition_number_inlog_neu03.csv')))
    ap.add_argument('--parts', nargs='*', default=['usability', 'parta', 'partd', 'linear', 'loss', 'mapped', 'leff'])
    ap.add_argument('--out')
    a = ap.parse_args()

    quad = load_dirs(['exact', 'inlog', 'neu03', 'inlog_neu03'])
    quad.update(load_dirs(['neu1'], seeds=(8000, 8100)))
    lin = load_dirs(['lin', 'lin_log'])
    data = read_csv(a.csv) if any(p in a.parts for p in ('partd', 'linear')) else None
    if 'usability' in a.parts:
        usability()
    if 'parta' in a.parts:
        part_a(quad)
    if 'partd' in a.parts:
        part_d(data, quad)
    if 'linear' in a.parts:
        linear(lin, data)
    if 'loss' in a.parts:
        loss(quad)
    if 'mapped' in a.parts:
        mapped(a.f_csv, a.c_csv)
    if 'leff' in a.parts:
        leff({n: v for n, v in {**quad, **lin}.items() if 'neu' not in n})
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(OUT))
        print('written', a.out)


if __name__ == '__main__':
    main()
