#!/usr/bin/env python
"""Plan B, the width runs (results phase1_logm/results/step2_plan_b.md, "Next cluster arms"): W256 at seeds 8000 to 8300
and W1024 at seeds 8000 and 8100 (WK's configuration at widths 256 and 1024, step2k), each against WK of the same seed
(width 64), W1024 also against W256 of the same seed, and all against stage 1's chosen table.

Models (plateau models; WK's scaling; interval input; kappa matching; each log is checked):
  WK    job_summary/2026-11-12/s2k_WK (8000, 8100), 2026-11-16/s2s_WKs (8200, 8300)
  W256  job_summary/2026-11-17/s2k_W256 (8000, 8100), s2k_W256s (8200, 8300)
  W1024 job_summary/2026-11-17/s2k_W1024 (8000, 8100)
The sets and their code are ft_eval.py's (realistic: float32 dense recurrence, u seeded by the matrix's name; built: the
10,240 spectra of kappa_bands, KB.scaled). WK is run as a model too, so every ratio is paired on the same matrices by
the same code; WK s8000 and s8100 are checked against stage 1's own WK errors (table_eval.json).
In distribution: the report pool (lambda_max = 0.5, as ft_eval.py), against the chosen table and, for seeds 8000 and
8100, the family table. Run 'dist' in its own process (the pool's draw depends on what the process drew before).

    python phase1_logm/tools/step2/width_eval.py --sets t94 heldout built
    python phase1_logm/tools/step2/width_eval.py --sets dist
Writes width_eval.json and width_eval.md in job_summary/2026-11-17/; --append_methods appends to
job_summary/2026-11-15/methods_by_kappa.csv the rows of W1024 (median over its 2 seeds) and W256x4 (median over 4 seeds).
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_eval as FE  # noqa: E402
import coeff_table as T  # noqa: E402
import oracle_interval as I  # noqa: E402

E, RD, HD, CTE = FE.E, FE.RD, FE.HD, FE.CTE
F32 = torch.float32
KAPS, med = FE.KAPS, FE.med
J = lambda *p: os.path.join(E.ROOT, 'job_summary', *p)  # noqa: E731
SOURCES = [('WK', 64, J('2026-11-12', 's2k_WK'), [8000, 8100]), ('WK', 64, J('2026-11-16', 's2s_WKs'), [8200, 8300]),
           ('W256', 256, J('2026-11-17', 's2k_W256'), [8000, 8100]), ('W256', 256, J('2026-11-17', 's2k_W256s'), [8200, 8300]),
           ('W1024', 1024, J('2026-11-17', 's2k_W1024'), [8000, 8100])]
ARMS = ('WK', 'W256', 'W1024')
SEEDS = [8000, 8100, 8200, 8300]
OUT = J('2026-11-17')
DBANDS = [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'), (1e5, 1e7, '1e5 to 1e6')]


def load_runs():
    runs = {}
    for arm, width, folder, seeds in SOURCES:
        if not os.path.exists(os.path.join(folder, 'index.txt')):
            print('missing:', folder)
            continue
        for log in sorted(f for f in os.listdir(folder) if f.endswith('_stdout.log')):
            a = json.loads(re.search(r'Arguments: (\{.*\})', open(os.path.join(folder, log), errors='ignore').read()).group(1))
            if (a['hid_dim'], a.get('input_mode'), a.get('kappa_match')) != (width, 'interval', True):
                raise SystemExit('%s: hid_dim %s, input %s, kappa_match %s; expected %s' % (
                    log, a['hid_dim'], a.get('input_mode'), a.get('kappa_match'), arm))
        for tag, (m, dt, _, seed) in E.load([folder], seeds=seeds).items():
            runs[(arm, seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
            print('%s seed %d (%s, %s)' % (arm, seed, tag, os.path.basename(folder)))
    return runs


def key(arm, seed):
    return '%s s%d plateau' % (arm, seed)


def in_distribution(runs):
    _, _, report = T.pools()
    g = np.random.default_rng(34)
    lk = g.uniform(0.3, 6.0, report.shape[0])
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk)]) * 0.5
    kappa = torch.tensor(10 ** lk)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1)
    err = lambda C: torch.exp(0.5 * CTE.log_e(C, lam, F32)) / logn  # noqa: E731
    e = {'table': err(T.Table()(kappa))}
    for f in T.FAMILIES:
        e['table ' + f] = err(T.Table(family=f)(kappa))
    for (arm, seed), r in runs.items():
        e[key(arm, seed)] = err(FE.coeffs(r['both']['plateau'], lam))
    out = {}
    for lo, hi, name in DBANDS:
        s = (kappa >= lo) & (kappa < hi)
        row = {'spectra': int(s.sum())}
        for (arm, seed) in runs:
            k = key(arm, seed)
            row[k] = dict(error=e[k][s].median().item(), over_table=(e[k][s] / e['table'][s]).median().item())
            if ('WK', seed) in runs:
                row[k]['over_WK'] = (e[k][s] / e[key('WK', seed)][s]).median().item()
            if arm == 'W1024' and ('W256', seed) in runs:
                row[k]['over_W256'] = (e[k][s] / e[key('W256', seed)][s]).median().item()
            if 'WK s%d' % seed in T.FAMILIES:
                row[k]['over_family_table'] = (e[k][s] / e['table WK s%d' % seed][s]).median().item()
        out[name] = row
    return out


def ratio_rows(recs, runs, num, den):
    """median over matrices of err[num] / err[den], per kappa and at kappa <= 1e4 (den may be 'table' or 's2int')."""
    def r(rec):
        d = rec['stage1'][den] if den in ('table', 's2int') else rec['err'][den]
        return rec['err'][num] / d
    cells = []
    for x in KAPS:
        g = [rec for rec in recs if abs(rec['kappa'] / x - 1) < 0.5]
        cells.append(med([r(rec) for rec in g]) if g else float('nan'))
    g = [rec for rec in recs if rec['kappa'] < 3e4]
    return cells, med([r(rec) for rec in g])


def report(R, runs):
    keys = [key(a, s) for a in ARMS for s in SEEDS if (a, s) in runs]
    L = ['# Plan B, the width runs W256 (4 seeds) and W1024 (2 seeds): tables', '',
         'Tool `phase1_logm/tools/step2/width_eval.py`. WK, W256 and W1024 run by the same code on the same matrices; '
         'ratios are medians of per-matrix (or per-spectrum) ratios, paired within a seed.']
    for s, title in (('t94', "T94's 25 realistic matrices"), ('heldout', 'The 13 held-out matrices')):
        if s not in R:
            continue
        recs = R[s]
        chk = [rec['err'][key('WK', sd)] / rec['stage1']['WK_seeds']['WK s%d' % sd] for rec in recs for sd in (8000, 8100)
               if key('WK', sd) in rec['err']]
        L += ['', '## %s (float32 dense recurrence)' % title, '',
              'Check: WK s8000 and s8100 here / stage 1\'s WK errors: median %.4f, range %.4f to %.4f.' % (
                  med(chk), min(chk), max(chk)) if chk else '', '',
              '| model | ratio | ' + ' | '.join('%.0e' % x for x in KAPS) + ' | κ ≤ 1e4 |', '|---|---|' + '---|' * (len(KAPS) + 1)]
        for k in keys:
            arm, seed = k.split()[0], int(k.split()[1][1:])
            dens = [('/ table', 'table'), ('/ method 1', 's2int')]
            if arm != 'WK':
                dens.insert(0, ('/ WK same seed', key('WK', seed)))
            if arm == 'W1024' and key('W256', seed) in recs[0]['err']:
                dens.insert(1, ('/ W256 same seed', key('W256', seed)))
            for lab, d in dens:
                cells, all4 = ratio_rows(recs, runs, k, d)
                L.append('| %s | %s | %s | %.2f |' % (k.replace(' plateau', ''), lab, ' | '.join('%.2f' % c for c in cells), all4))
        L += ['', 'Spread over seeds at κ ≤ 1e4 (max / min of the seeds\' median ratio to the table): ' + ', '.join(
            '%s %.2f' % (arm, max(v) / min(v)) for arm in ARMS
            for v in [[ratio_rows(recs, runs, key(arm, sd), 'table')[1] for sd in SEEDS if (arm, sd) in runs]] if len(v) > 1)]
        L += ['', 'Arms (median over the arm\'s seeds): products Chebyshev-PS / ISS-NS to match, median per κ', '',
              '| arm | ' + ' | '.join('%.0e' % x for x in KAPS) + ' |', '|---|' + '---|' * len(KAPS)]
        for arm in ARMS:
            cells = []
            for x in KAPS:
                g = [r for r in recs if abs(r['kappa'] / x - 1) < 0.5 and arm in r['products']]
                cells.append('%.0f / %.0f' % (med([r['products'][arm][0] for r in g]), med([r['products'][arm][1] for r in g])) if g else '-')
            L.append('| %s | %s |' % (arm, ' | '.join(cells)))
        L += ['', 'Diverged (error above 1): ' + ', '.join('%s %d' % (k.replace(' plateau', ''), sum(not (r['err'][k] <= 1) for r in recs))
                                                    for k in keys)]
    if 'built' in R:
        st = json.load(open(os.path.join(T.OUT, 'table_eval.json')))['built']['bands']
        L += ['', '## Built set (10,240 spectra; float32 diagonal recurrence): band median / same seed\'s WK, / same seed\'s '
              'W256 (W1024), / table; worse than s_1024 (table)', '',
              '| κ band | ' + ' | '.join(k.replace(' plateau', '') for k in keys) + ' | table worse |', '|---|' + '---|' * (len(keys) + 1)]
        for b, r in R['built'].items():
            cells = []
            for k in keys:
                arm, seed = k.split()[0], int(k.split()[1][1:])
                e = r['models'][k]['error']
                parts = []
                if arm != 'WK':
                    parts.append('%.2f' % (e / r['models'][key('WK', seed)]['error']))
                if arm == 'W1024' and key('W256', seed) in r['models']:
                    parts.append('%.2f' % (e / r['models'][key('W256', seed)]['error']))
                parts.append('%.2f' % (e / st[b]['table']['error']))
                parts.append('%.1f%%' % r['models'][k]['worse'])
                cells.append(', '.join(parts))
            L.append('| %s | %s | %.1f%% |' % (b, ' | '.join(cells), st[b]['worse']['table']))
        L += ['', 'Arms (median over the arm\'s seeds of the band medians): error / table, Chebyshev-PS products to match', '',
              '| κ band | ' + ' | '.join(ARMS) + ' |', '|---|' + '---|' * len(ARMS)]
        for b, r in R['built'].items():
            L.append('| %s | %s |' % (b, ' | '.join('%.2f, %s' % (r[a]['error'] / st[b]['table']['error'], r[a]['cheb']) if a in r else '-'
                                                   for a in ARMS)))
    if 'dist' in R:
        L += ['', '## In distribution (report pool, λmax = 0.5): median ratio to the same seed\'s WK (W1024: and W256), and to '
              'the chosen table', '', '| κ | ' + ' | '.join(k.replace(' plateau', '') for k in keys) + ' |', '|---|' + '---|' * len(keys)]
        for b, r in R['dist'].items():
            L.append('| %s | %s |' % (b, ' | '.join(', '.join('%.2f' % r[k][f] for f in ('over_WK', 'over_W256', 'over_table')
                                                             if f in r[k] and not (f == 'over_WK' and k.startswith('WK ')))
                                                   for k in keys)))
    open(os.path.join(OUT, 'width_eval.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['t94', 'heldout', 'built'])
    ap.add_argument('--append_methods', action='store_true')
    a = ap.parse_args()
    FE.ARMS, FE.SEEDS = ARMS, SEEDS
    runs = load_runs()
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    st1 = json.load(open(os.path.join(T.OUT, 'table_eval.json')))
    stage1 = {r['name']: r for s in ('t94', 'heldout') for r in st1.get(s, [])}
    path = os.path.join(OUT, 'width_eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in a.sets:
        t0 = time.time()
        if s == 't94':
            R[s] = FE.realistic(runs, RD.WORK, RD.matrices, stage1, cfg_i, 'T94')
        elif s == 'heldout':
            R[s] = FE.realistic(runs, HD.WORK, HD.matrices, stage1, cfg_i, 'held-out')
        elif s == 'built':
            R[s] = FE.built(runs, None)
        else:
            R[s] = in_distribution(runs)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, runs)
    if a.append_methods:
        rows = [r for r in FE.csv_rows(R) if r[1] in ('W256', 'W1024')]
        for r in rows:
            r[1] = 'W256x4' if r[1] == 'W256' else r[1]
        mpath = J('2026-11-15', 'methods_by_kappa.csv')
        have = {r[1] for r in list(csv.reader(open(mpath, encoding='utf-8')))[1:] if len(r) > 1}
        new = [r for r in rows if r[1] not in have]
        with open(mpath, 'a', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerows(new)
        print('appended %d rows (arms %s) to methods_by_kappa.csv' % (len(new), sorted({r[1] for r in new})))


if __name__ == '__main__':
    main()
