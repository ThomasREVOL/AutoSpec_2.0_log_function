#!/usr/bin/env python
"""Plan B, stage 1: evaluation of the coefficient table (coeff_table.py; task sessions/tasks/2026-11-16_plan_b.md;
results phase1_logm/results/step2_plan_b.md).

The table is applied to A rescaled to lambda_max = 0.5 with its true lambda_max (log A = log(A / 2 lambda_max) +
log(2 lambda_max) I, exact). WK is run twice: as everywhere else (the norm-estimate scaling, lambda / (2 est)), and on the
same rescaled A as the table ("WK rescaled"; median over seeds 8000 and 8100 in both cases). Method 1 (s2int), WK, the
per-matrix oracle and Part 3's interval optimum come from the oracle check's files (job_summary/2026-11-15/oracle/), so
they are the numbers of step2_oracle.md.

  - Realistic matrices (T94's 25, the 13 held-out): float32 dense recurrence (oracle_coeffs.dense_error), as every arm;
    the float64 diagonal error too; the products Chebyshev-PS (true extremes) and ISS-NS need to match the table and WK
    rescaled (realistic_dense.products, as Part 1).
  - Built set (kappa_bands.py's 10,240 spectra, dimension 1000): float32 diagonal recurrence; per band the median error
    (WK: median over seeds of the band medians, as step2r_eval.built), the products Chebyshev needs (step2r_eval's
    rule: the first count at which half the band reaches the band median), and the share worse than s_1024 (floored at
    n delta_f^2; WK: the median of the two seeds' floored errors, as Part 1). ISS-NS on Part 1's 366-spectrum sample.
  - In distribution: the report pool (coeff_table.pools, seed 33; 256 spectra of WK's mix) at kappa log-uniform in
    [10^0.3, 10^6] (numpy seed 34), lambda_max 0.5: table against WK rescaled.
Writes table_eval.json, table_eval.md and table_by_kappa.csv (methods_by_kappa.csv's columns, arm "table") in
job_summary/2026-11-16/plan_b/; --append_methods also appends those rows to job_summary/2026-11-15/methods_by_kappa.csv
(once).

    python phase1_logm/tools/step2/coeff_table_eval.py [--sets t94 heldout built dist] [--append_methods]
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
from condition_number import draw  # noqa: E402
from utils.logm_loss import DELTA_F  # noqa: E402

RD, HD, KB, E = O.RD, O.HD, O.KB, O.E
device, F64, F32 = O.device, torch.float64, torch.float32
FAM = T.FAMILIES
S2 = ['s2int s8000', 's2int s8100']
ORACLE = os.path.join(E.ROOT, 'job_summary', '2026-11-15', 'oracle')
KAPS = [1e2, 1e3, 1e4, 1e5, 1e6]
LN10 = math.log(10)


def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return st.median(v) if v else float('nan')


def log_e(C, lam, dtype):
    """log squared error per spectrum (natural log, unfloored); C (B, T, 13), lam (B, n); in chunks."""
    out = []
    with torch.no_grad():
        for c, l in zip(C.split(1024), lam.split(1024)):
            out.append(O.objective(c.to(device=device, dtype=dtype), l.to(device=device, dtype=dtype)).double().cpu())
    return torch.cat(out)


def wk_coeffs(models, lam):
    """{family: (B, T, 13) float64}: WK's coefficients for the intervals of lam (B, n)."""
    out = {f: [] for f in FAM}
    for l in lam.split(1024):
        s = O.starts({f: models[f] for f in FAM}, l)
        for f in FAM:
            out[f].append(s[f].cpu())
    return {f: torch.cat(v) for f, v in out.items()}


# ---------------------------------------------------------------------------------------------- realistic matrices

def realistic(tab, fams, models, work, matrices, part1, part3, cfg_i, tag):
    recs, cache = [], {}
    for name, base, lam_r in matrices(work):
        t0 = time.time()
        if base not in cache:
            Cm = np.load(os.path.join(work, base + '.npy'))
            Cm = (Cm + Cm.T) / 2
            w, V = np.linalg.eigh(Cm)
            cache = {base: (Cm, np.clip(w, 0, None), V)}
        Cm, w, V = cache[base]
        n = Cm.shape[0]
        top = w.max() + lam_r
        lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
        kappa = (lam_n[0] / lam_n[-1]).item()
        logn = torch.log(lam_n).norm().item()
        L_ref = (V * np.log((w + lam_r) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        A_half = torch.tensor((Cm + lam_r * np.eye(n)) / top / 2, device=device, dtype=F32)     # lambda_max 0.5
        C_tab = tab(torch.tensor([kappa]))
        e_tab = O.dense_error(A_half, C_tab, 2.0, L_ref, nref)
        e_tab64 = math.exp(0.5 * log_e(C_tab, (lam_n / 2)[None], F64).item()) / logn
        st_r = O.starts({f: models[f] for f in FAM}, (lam_n / 2)[None])
        e_wkr = {f: O.dense_error(A_half, st_r[f], 2.0, L_ref, nref) for f in FAM}
        wkr = float(np.median(list(e_wkr.values())))
        e_fam = {f: O.dense_error(A_half, fams[f](torch.tensor([kappa])), 2.0, L_ref, nref) for f in FAM}
        p1 = part1[name]
        lam_s = lam_n / RD.u_scale(name, 1.0)                    # the scaling Part 1 used for the products
        prods = RD.products(lam_s, lam_n, logn, cfg_i, [e_tab, wkr])
        rec = dict(set=tag, name=name, n=n, kappa=kappa, table=e_tab, table_f64=e_tab64, WK_rescaled=wkr,
                   WK_rescaled_seeds=e_wkr, table_family=e_fam, WK_seeds={f: p1['err32'][f] for f in FAM}, WK=p1['WK'], s2int=p1['s2int'], oracle=p1['err32']['oracle'],
                   interval_opt=part3[name]['interval_opt'] if name in part3 else None,
                   products={'table': prods[0][:2], 'WK rescaled': prods[1][:2], 'WK': p1['products']['WK'],
                             'oracle': p1['products']['oracle'], 's2int': p1['products']['s2int']})
        recs.append(rec)
        print('%-8s %-22s kappa %.2g | table %.1e (f64 %.1e) | WK %.1e, rescaled %.1e | s2int %.1e | interval opt %s | '
              'oracle %.1e | table/WK %.2f | Chebyshev %s for table, %s for WK | %.0f s' % (
                  tag, name, kappa, e_tab, e_tab64, rec['WK'], wkr, rec['s2int'],
                  '%.1e' % rec['interval_opt'] if rec['interval_opt'] else '-', rec['oracle'], e_tab / rec['WK'],
                  rec['products']['table'][0], rec['products']['WK'][0], time.time() - t0), flush=True)
    return recs


# ---------------------------------------------------------------------------------------------------- built set

def built(tab, fams, models, cfg_i, part1_built):
    lam_raw = draw(KB.SEED, KB.LARGE, 1000).to(F64)
    lam = KB.scaled(lam_raw).to(F64)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    lam_t = 0.5 * lam / lam[:, :1]
    floor = math.log(lam.shape[1] * DELTA_F ** 2)
    le = {'table': log_e(tab(kappa), lam_t, F32)}
    wk_std, wk_r = wk_coeffs(models, lam), wk_coeffs(models, lam_t)
    for f in FAM:
        le[f] = log_e(wk_std[f], lam, F32)
        le[f + ' rescaled'] = log_e(wk_r[f], lam_t, F32)
    for k in S2:
        le[k] = torch.cat([log_e(O.starts({k: models[k]}, l)[k].cpu(), l, F32) for l in lam.split(1024)])
    le['table f64'] = log_e(tab(kappa), lam_t, F64)
    for f in FAM:
        le['table ' + f] = log_e(fams[f](kappa), lam_t, F32)
    err = {k: torch.exp(0.5 * v) / logn for k, v in le.items()}
    ser = KB.series_log_e(lam, 1024)
    cl = [p for p in FA.LADDER if p <= FA.CHEB_MAX_P]
    cheb = FA.chebyshev_errors(lam, logn, cl)

    def cheb_for(sel, t):
        for li, c in enumerate(cl):
            if (cheb[li, sel] <= t).double().mean().item() >= 0.5:
                return c
        return None

    fl = lambda k: torch.maximum(le[k], torch.full_like(le[k], floor))  # noqa: E731
    worse = {'table': fl('table') > ser, 'table f64': fl('table f64') > ser,
             'WK': (fl(FAM[0]) + fl(FAM[1])) / 2 > ser, 'WK rescaled': (fl(FAM[0] + ' rescaled') + fl(FAM[1] + ' rescaled')) / 2 > ser}
    worse.update({f: fl(f) > ser for f in FAM})
    arms = {'table': ['table'], 'table f64': ['table f64'], 'WK': FAM, 'WK rescaled': [f + ' rescaled' for f in FAM],
            's2int': S2, **{'table ' + f: ['table ' + f] for f in FAM}, **{f: [f] for f in FAM}}
    bands = {}
    for lo, hi in KB.BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if not int(s.sum()):
            continue
        row = {'spectra': int(s.sum())}
        for arm, ks in arms.items():
            e = float(np.median([err[k][s].median().item() for k in ks]))
            row[arm] = dict(error=e, cheb=cheb_for(s, e))
        for k, v in worse.items():
            row.setdefault('worse', {})[k] = 100.0 * v[s].double().mean().item()
        bands[KB.band_name(lo, hi)] = row
    # ISS-NS (and Chebyshev, per spectrum) on Part 1's sample
    sample = []
    for r in part1_built:
        j = r['index']
        e_t, e_w = err['table'][j].item(), float(np.median([err[f + ' rescaled'][j].item() for f in FAM]))
        p = RD.products(lam[j], lam_raw[j], logn[j].item(), cfg_i, [e_t, e_w])
        sample.append(dict(index=j, kappa=kappa[j].item(), table=e_t, WK_rescaled=e_w, WK=r['WK'], oracle=r['err32']['oracle'],
                           products={'table': p[0][:2], 'WK rescaled': p[1][:2], 'WK': r['products']['WK'],
                                     'oracle': r['products']['oracle']}))
    return dict(bands=bands, sample=sample)


# ---------------------------------------------------------------------------------------------- in distribution

def in_distribution(tab, fams, models):
    _, _, report = T.pools()
    g = np.random.default_rng(34)
    lk = g.uniform(0.3, 6.0, report.shape[0])
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk)]) * 0.5
    kappa = torch.tensor(10 ** lk)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1)
    wk = wk_coeffs(models, lam)
    e = {'table': torch.exp(0.5 * log_e(tab(kappa), lam, F32)) / logn}
    for f in FAM:
        e[f] = torch.exp(0.5 * log_e(wk[f], lam, F32)) / logn
        e['table ' + f] = torch.exp(0.5 * log_e(fams[f](kappa), lam, F32)) / logn
    out = {}
    for lo, hi, name in [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'),
                         (1e5, 1e7, '1e5 to 1e6')]:
        s = (kappa >= lo) & (kappa < hi)
        r = e['table'][s] / torch.sqrt(e[FAM[0]][s] * e[FAM[1]][s])     # against the seeds' geometric mean
        out[name] = dict(spectra=int(s.sum()), table=e['table'][s].median().item(),
                         WK_rescaled=float(np.median([e[f][s].median().item() for f in FAM])),
                         ratio_median=r.median().item(), ratio_q90=r.quantile(0.9).item(), worse_than_WK=int((r > 1).sum()),
                         family={f: (e['table ' + f][s] / e[f][s]).median().item() for f in FAM})
    return out


# --------------------------------------------------------------------------------------------------- report

def report(R, out):
    L = ['# Plan B, stage 1: the coefficient table (tables)', '',
         'Tool `phase1_logm/tools/step2/coeff_table_eval.py`. Errors: relative Frobenius error of log A. WK: median over seeds '
         '8000 and 8100. "WK rescaled": WK run on A rescaled to λmax = 0.5, as the table. Ratios: median over matrices of '
         'the per-matrix ratio (range in brackets).']
    for s, title in (('t94', "T94's 25 realistic matrices"), ('heldout', 'The 13 held-out matrices')):
        if s not in R:
            continue
        recs = R[s]
        L += ['', '## ' + title + ' (float32 dense recurrence)', '',
              '| κ | n | table | WK | WK rescaled | method 1 | interval optimum (Part 3) | oracle | table / WK | table / WK rescaled | '
              'table / method 1 | table / interval optimum | table / oracle | Chebyshev / ISS-NS for table | for WK | for WK rescaled |',
              '|' + '---|' * 16]
        groups = [('%.0e' % k, [r for r in recs if abs(r['kappa'] / k - 1) < 0.5]) for k in KAPS]
        groups.append(('κ ≤ 1e4', [r for r in recs if r['kappa'] < 3e4]))
        for k, g in groups:
            if not g:
                continue
            rr = lambda a, b: [r[a] / r[b] for r in g if r.get(b)]  # noqa: E731
            cell = lambda q: '%.2f (%.2f to %.2f)' % (med(q), min(q), max(q)) if q else '-'  # noqa: E731
            p = lambda a, i: med([r['products'][a][i] for r in g])  # noqa: E731
            L.append('| %s | %d | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %s | %s | %s | %s | %s | %.0f / %.0f | %.0f / %.0f | %.0f / %.0f |' % (
                k, len(g), med([r['table'] for r in g]), med([r['WK'] for r in g]), med([r['WK_rescaled'] for r in g]),
                med([r['s2int'] for r in g]), med([r['interval_opt'] for r in g if r['interval_opt']]), med([r['oracle'] for r in g]),
                cell(rr('table', 'WK')), cell(rr('table', 'WK_rescaled')), cell(rr('table', 's2int')),
                cell(rr('table', 'interval_opt')), cell(rr('table', 'oracle')),
                p('table', 0), p('table', 1), p('WK', 0), p('WK', 1), p('WK rescaled', 0), p('WK rescaled', 1)))
        q = [r['table'] / r['table_f64'] for r in recs]
        L += ['', 'Table beats WK on %d of %d matrices, method 1 on %d; diverged: %d. float32 dense / float64 diagonal: median %.2f, max %.2f.' % (
            sum(r['table'] < r['WK'] for r in recs), len(recs), sum(r['table'] < r['s2int'] for r in recs),
            sum(not (r['table'] <= 1) for r in recs), med(q), max(q))]
    if 'built' in R:
        B = R['built']['bands']
        L += ['', '## Built set (10,240 spectra, dimension 1000; float32 diagonal recurrence)', '',
              '| κ band | spectra | table | WK | WK rescaled | method 1 | table / WK | table / WK rescaled | table / method 1 | '
              'Chebyshev for table / WK / WK rescaled | worse than s_1024: table (f64) / WK / WK rescaled |', '|' + '---|' * 11]
        for b, r in B.items():
            L.append('| %s | %d | %.1e | %.1e | %.1e | %.1e | %.2f | %.2f | %.2f | %s / %s / %s | %.1f%% (%.1f%%) / %.1f%% / %.1f%% |' % (
                b, r['spectra'], r['table']['error'], r['WK']['error'], r['WK rescaled']['error'], r['s2int']['error'],
                r['table']['error'] / r['WK']['error'], r['table']['error'] / r['WK rescaled']['error'],
                r['table']['error'] / r['s2int']['error'], r['table']['cheb'], r['WK']['cheb'], r['WK rescaled']['cheb'],
                r['worse']['table'], r['worse']['table f64'], r['worse']['WK'], r['worse']['WK rescaled']))
        S = R['built']['sample']
        L += ['', "### Part 1's sample (366 spectra): products to match, per spectrum, median per band", '',
              '| κ band | spectra | Chebyshev / ISS-NS for table | WK | WK rescaled | oracle |', '|---|---|---|---|---|---|']
        for lo, hi in KB.BANDS:
            g = [r for r in S if lo <= r['kappa'] < hi]
            if g:
                p = lambda a, i: med([r['products'][a][i] for r in g])  # noqa: E731
                L.append('| %s | %d | %.0f / %.0f | %.0f / %.0f | %.0f / %.0f | %.0f / %.0f |' % (
                    KB.band_name(lo, hi), len(g), p('table', 0), p('table', 1), p('WK', 0), p('WK', 1),
                    p('WK rescaled', 0), p('WK rescaled', 1), p('oracle', 0), p('oracle', 1)))
    if 'dist' in R:
        L += ['', '## In distribution (256 fresh spectra of WK\'s mix, κ log-uniform in [2, 1e6], λmax = 0.5; float32)', '',
              '| κ | spectra | table | WK rescaled | table / WK: median, 90th percentile | worse than WK |', '|---|---|---|---|---|---|']
        for b, r in R['dist'].items():
            L.append('| %s | %d | %.1e | %.1e | %.2f, %.2f | %d |' % (b, r['spectra'], r['table'], r['WK_rescaled'],
                                                                     r['ratio_median'], r['ratio_q90'], r['worse_than_WK']))
    L += ['', '## One family throughout: the yardstick of a network fine-tuned from that WK seed', '',
          "Table with one seed's family at every κ, against the same seed's WK (median of per-matrix ratios; built: band "
          "medians; in distribution: median ratio).", '',
          '| test set | κ | ' + ' | '.join('table %s / WK %s' % (f.split()[1], f.split()[1]) for f in FAM) + ' |',
          '|---|---|' + '---|' * len(FAM)]
    for s, ts in (('t94', 'T94'), ('heldout', 'held-out')):
        for k in KAPS:
            g = [r for r in R.get(s, []) if abs(r['kappa'] / k - 1) < 0.5]
            if g:
                L.append('| %s | %.0e | ' % (ts, k) + ' | '.join(
                    '%.2f' % med([r['table_family'][f] / r['WK_seeds'][f] for r in g]) for f in FAM) + ' |')
    for b_, r in R.get('built', {}).get('bands', {}).items():
        L.append('| built | %s | ' % b_ + ' | '.join('%.2f' % (r['table ' + f]['error'] / r[f]['error']) for f in FAM) + ' |')
    for b_, r in R.get('dist', {}).items():
        L.append('| in distribution | %s | ' % b_ + ' | '.join('%.2f' % r['family'][f] for f in FAM) + ' |')
    open(os.path.join(out, 'table_eval.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def csv_rows(R):
    rows = []
    for s, ts in (('t94', 'T94'), ('heldout', 'heldout')):
        for k in KAPS:
            g = [r for r in R.get(s, []) if abs(r['kappa'] / k - 1) < 0.5]
            if g:
                rows.append([ts, 'table', '%.0e' % k, '%.3g' % med([r['table'] for r in g]),
                             '%.3g' % med([r['table'] / r['s2int'] for r in g]), sum(not (r['table'] <= 1) for r in g), len(g)])
    for b, r in R.get('built', {}).get('bands', {}).items():
        rows.append(['built', 'table', b, '%.3g' % r['table']['error'], '%.3g' % (r['table']['error'] / r['s2int']['error']), '', ''])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['t94', 'heldout', 'built', 'dist'])
    ap.add_argument('--table', default=os.path.join(T.OUT, 'table.json'))
    ap.add_argument('--out', default=T.OUT)
    ap.add_argument('--append_methods', action='store_true')
    a = ap.parse_args()
    tab = T.Table(a.table)
    fams = {f: T.Table(a.table, family=f) for f in FAM}
    models = O.load_models()
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    p1 = {s: json.load(open(os.path.join(ORACLE, 'oracle_%s.json' % s)))['records'] for s in ('t94', 'heldout', 'built')}
    part1 = {r['name']: r for s in ('t94', 'heldout') for r in p1[s]}
    part3 = {r['name']: r for r in json.load(open(os.path.join(ORACLE, 'interval_opt.json')))['records']}
    path = os.path.join(a.out, 'table_eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in a.sets:
        t0 = time.time()
        if s == 't94':
            R[s] = realistic(tab, fams, models, RD.WORK, RD.matrices, part1, part3, cfg_i, 'T94')
        elif s == 'heldout':
            R[s] = realistic(tab, fams, models, HD.WORK, HD.matrices, part1, part3, cfg_i, 'held-out')
        elif s == 'built':
            R[s] = built(tab, fams, models, cfg_i, p1['built'])
        else:
            R[s] = in_distribution(tab, fams, models)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, a.out)
    rows = csv_rows(R)
    with open(os.path.join(a.out, 'table_by_kappa.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['test_set', 'arm', 'kappa', 'median_error', 'median_ratio_to_method1', 'diverged_of_n', 'n'])
        w.writerows(rows)
    if a.append_methods:
        mpath = os.path.join(E.ROOT, 'job_summary', '2026-11-15', 'methods_by_kappa.csv')
        existing = list(csv.reader(open(mpath, encoding='utf-8')))
        if any(len(r) > 1 and r[1] == 'table' for r in existing[1:]):
            print('methods_by_kappa.csv already has table rows; not appended')
        else:
            with open(mpath, 'a', newline='', encoding='utf-8') as fh:
                csv.writer(fh).writerows(rows)
            print('appended %d table rows to methods_by_kappa.csv' % len(rows))


if __name__ == '__main__':
    main()
