#!/usr/bin/env python
"""Plan B, stage 2: evaluation of the fine-tuned networks (src/train_logm_step2ft.py; task
sessions/tasks/2026-11-16_plan_b.md; results phase1_logm/results/step2_plan_b.md), with the columns of stage 1's table
(coeff_table_eval.py), whose results (job_summary/2026-11-16/plan_b/table_eval.json) are joined by matrix.

Models: job_summary/2026-11-17/s2ft_FT, s2ft_FTX and s2ft_FT64L (the copies of step2_plan_b.md), seeds 8000 and 8100;
per run the Adam phase's plateau model and, if written, the L-BFGS model. The arm's model is fixed before any test
matrix is seen, by the trainer's own verdict: the L-BFGS model if its log says "usable: True", else the plateau model.
Also W256 (WK's configuration at width 256, step2k; job_summary/2026-11-17/s2k_W256, plateau models), with WK's scaling.
Scaling, as each was trained: FT and W256 read lambda / (2 est) as WK (realistic: u seeded by the matrix's name; built:
kappa_bands.scaled); FTX and FT64L read A rescaled to lambda_max = 0.5 (the table's). The errors are of log A either
way. FT64L's network runs in float64 (its coefficients only); every recurrence is float32.
A missing arm is skipped, so the script runs on whatever has been copied back.

  - Realistic matrices: float32 dense recurrence; per seed, against the same seed's WK and the same seed's
    single-family table (the fine-tuning's yardstick), the chosen table and method 1; the products Chebyshev-PS and
    ISS-NS need to match the arm (median over seeds).
  - Built set: band medians (median over seeds of the band medians, as every arm), ratios to the same seed's WK and
    family table (band medians of table_eval.json), the share worse than s_1024 (median of the seeds' floored errors).
  - In distribution: the report pool of coeff_table_eval (seed 33, lambda_max 0.5): per seed against WK and the family
    table on the same spectra.
Writes ft_eval.json, ft_eval.md and ft_by_kappa.csv (arms FT, FTX, FT64L, W256, methods_by_kappa.csv's columns) in
job_summary/2026-11-17/; --append_methods appends to job_summary/2026-11-15/methods_by_kappa.csv the rows of the arms
it does not have yet.

    python phase1_logm/tools/step2/ft_eval.py [--sets t94 heldout built dist] [--append_methods]
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import coeff_table_eval as CTE  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
from condition_number import draw  # noqa: E402
from model.logm_model import QuadraticBackbone  # noqa: E402
from utils.logm_loss import DELTA_F  # noqa: E402

RD, HD, KB, E = O.RD, O.HD, O.KB, O.E
device, F64, F32 = O.device, torch.float64, torch.float32
FAM = T.FAMILIES
KAPS, med = CTE.KAPS, CTE.med
IN = os.path.join(E.ROOT, 'job_summary', '2026-11-17')
SEEDS = [8000, 8100]
ARMS = ('FT', 'FTX', 'FT64L', 'W256')


def load_runs(root):
    """{(arm, seed): dict(eps, kind ('lbfgs' or 'plateau'), both={kind: (Called, dtype)})}."""
    out = {}
    folder = os.path.join(root, 's2k_W256')
    if os.path.exists(os.path.join(folder, 'index.txt')):
        for log in [f for f in os.listdir(folder) if f.endswith('_stdout.log')]:
            text = open(os.path.join(folder, log), errors='ignore').read()
            a = json.loads(re.search(r'Arguments: (\{.*\})', text).group(1))
            if a['hid_dim'] != 256 or a.get('input_mode') != 'interval':
                raise SystemExit('%s is not a W256 run (hid_dim %s, input %s)' % (log, a['hid_dim'], a.get('input_mode')))
        for tag, (m, dt, _, seed) in E.load([folder], seeds=SEEDS).items():
            out[('W256', seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
            print('W256 seed %d (%s): plateau model, WK scaling' % (seed, tag))
    else:
        print('missing: W256')
    for arm in ('FT', 'FTX', 'FT64L'):
        folder = os.path.join(root, 's2ft_' + arm)
        for seed in SEEDS:
            stem = os.path.join(folder, 'step2ft_%s_seed_%d' % (arm, seed))
            if not os.path.exists(stem + '_stdout.log'):
                print('missing: %s seed %d' % (arm, seed))
                continue
            text = open(stem + '_stdout.log', errors='ignore').read()
            a = json.loads(re.search(r'Arguments: (\{.*\})', text).group(1))
            both = {}
            for kind in ('plateau', 'lbfgs'):
                path = '%s_%s_model.pth' % (stem, kind)
                if os.path.exists(path):
                    m = QuadraticBackbone(T=a['T'], hid_dim=a['hid_dim'], input_dim=a['input_dim'], mlp_block=a['mlp_block'],
                                          transition=a['transition'], state_norm='exact', input_transform=a['input_transform'])
                    m.load_state_dict(torch.load(path, map_location='cpu'))
                    dt = F32 if a['dtype'] == 'single' else F64
                    both[kind] = (E.Called(m.to(device=device, dtype=dt).eval(), a.get('input_mode', 'interval')), dt)
            lb = re.search(r'^L-BFGS: best round .*usable: (True|False)', text, re.M)
            kind = 'lbfgs' if 'lbfgs' in both and lb and lb.group(1) == 'True' else 'plateau'
            out[(arm, seed)] = dict(eps=a['scale_eps'], kind=kind, both=both)
            print('%s seed %d: eps %g, models %s, arm uses %s' % (arm, seed, a['scale_eps'], sorted(both), kind))
    return out


def coeffs(model, lam):
    m, dt = model
    with torch.no_grad():
        return torch.stack(m(lam.to(device=device, dtype=dt), coeff_only=True)[1], dim=1).to(F64).cpu()


def realistic(runs, work, matrices, stage1, cfg_i, tag):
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
        A_n = (Cm + lam_r * np.eye(n)) / top
        s_std = RD.u_scale(name, 1.0)
        err = {}
        for (arm, seed), r in runs.items():
            s = s_std if r['eps'] > 0 else 2.0
            A_s = torch.tensor(A_n / s, device=device, dtype=F32)
            for kind, model in r['both'].items():
                err['%s s%d %s' % (arm, seed, kind)] = O.dense_error(A_s, coeffs(model, (lam_n / s)[None]), s, L_ref, nref)
        arm_err = {arm: float(np.median([err['%s s%d %s' % (arm, s_, runs[(arm, s_)]['kind'])] for s_ in SEEDS if (arm, s_) in runs]))
                   for arm in ARMS if any((arm, s_) in runs for s_ in SEEDS)}
        prods = RD.products(lam_n / s_std, lam_n, logn, cfg_i, list(arm_err.values()))
        st1 = stage1[name]
        recs.append(dict(set=tag, name=name, kappa=kappa, err=err, arm=arm_err,
                         products={a_: p[:2] for a_, p in zip(arm_err, prods)}, stage1={k: st1[k] for k in (
                             'table', 'table_family', 'WK', 'WK_seeds', 's2int', 'oracle', 'interval_opt', 'products')}))
        print('%-8s %-22s kappa %.2g | %s | table %.1e | WK %.1e | %.0f s' % (
            tag, name, kappa, ' '.join('%s %.1e' % kv for kv in arm_err.items()), st1['table'], st1['WK'], time.time() - t0), flush=True)
    return recs


def built(runs, models):
    lam_raw = draw(KB.SEED, KB.LARGE, 1000).to(F64)
    lam = KB.scaled(lam_raw).to(F64)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    lam_t = 0.5 * lam / lam[:, :1]
    floor = math.log(lam.shape[1] * DELTA_F ** 2)
    ser = KB.series_log_e(lam, 1024)
    cl = [p for p in FA.LADDER if p <= FA.CHEB_MAX_P]
    cheb = FA.chebyshev_errors(lam, logn, cl)
    le = {}
    for (arm, seed), r in runs.items():
        x = lam if r['eps'] > 0 else lam_t
        for kind, model in r['both'].items():
            C = torch.cat([coeffs(model, c) for c in x.split(1024)])
            le['%s s%d %s' % (arm, seed, kind)] = CTE.log_e(C, x, F32)
    err = {k: torch.exp(0.5 * v) / logn for k, v in le.items()}
    fl = lambda k: torch.maximum(le[k], torch.full_like(le[k], floor))  # noqa: E731
    out = {}
    for lo, hi in KB.BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if not int(s.sum()):
            continue
        row = {'spectra': int(s.sum()), 'models': {k: dict(error=v[s].median().item(), worse=100.0 * (fl(k)[s] > ser[s]).double().mean().item())
                                                   for k, v in err.items()}}
        for arm in ARMS:
            ks = ['%s s%d %s' % (arm, s_, runs[(arm, s_)]['kind']) for s_ in SEEDS if (arm, s_) in runs]
            if ks:
                e = float(np.median([err[k][s].median().item() for k in ks]))
                wv = sum(fl(k) for k in ks) / len(ks)
                c = next((c_ for li, c_ in enumerate(cl) if (cheb[li, s] <= e).double().mean().item() >= 0.5), None)
                row[arm] = dict(error=e, cheb=c, worse=100.0 * (wv[s] > ser[s]).double().mean().item())
        out[KB.band_name(lo, hi)] = row
    return out


def in_distribution(runs, models):
    _, _, report = T.pools()
    g = np.random.default_rng(34)
    lk = g.uniform(0.3, 6.0, report.shape[0])
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(report, lk)]) * 0.5
    kappa = torch.tensor(10 ** lk)
    logn = torch.log(lam / lam[:, :1]).norm(dim=1)
    e = {}
    fams = {f: T.Table(family=f) for f in FAM}
    wk = CTE.wk_coeffs(models, lam)
    for f in FAM:
        e['WK ' + f] = torch.exp(0.5 * CTE.log_e(wk[f], lam, F32)) / logn
        e['table ' + f] = torch.exp(0.5 * CTE.log_e(fams[f](kappa), lam, F32)) / logn
    for (arm, seed), r in runs.items():
        for kind, model in r['both'].items():
            e['%s s%d %s' % (arm, seed, kind)] = torch.exp(0.5 * CTE.log_e(coeffs(model, lam), lam, F32)) / logn
    out = {}
    for lo, hi, name in [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'),
                         (1e5, 1e7, '1e5 to 1e6')]:
        s = (kappa >= lo) & (kappa < hi)
        row = {'spectra': int(s.sum())}
        for (arm, seed), r in runs.items():
            for kind in r['both']:
                k, f = '%s s%d %s' % (arm, seed, kind), 'WK s%d' % seed
                row[k] = dict(over_WK=(e[k][s] / e['WK ' + f][s]).median().item(),
                              over_table=(e[k][s] / e['table ' + f][s]).median().item())
        out[name] = row
    return out


def report(R, runs, out):
    L = ['# Plan B, stage 2: the fine-tuned networks (tables)', '',
         'Tool `phase1_logm/tools/step2/ft_eval.py`. Per seed, against the same seed\'s WK and the same seed\'s single-family '
         'table (stage 1). The arm\'s model per seed: ' + ', '.join('%s s%d %s' % (a, s, r['kind']) for (a, s), r in sorted(runs.items())) + '.']
    keys = sorted({k for s in ('t94', 'heldout') for r in R.get(s, []) for k in r['err']})
    for s, title in (('t94', "T94's 25 realistic matrices"), ('heldout', 'The 13 held-out matrices')):
        if s not in R:
            continue
        recs = R[s]
        L += ['', '## %s (float32 dense recurrence): median per-matrix ratio' % title, '',
              '| model | κ | / WK same seed | / family table same seed | / chosen table | / method 1 | error |', '|---|---|---|---|---|---|---|']
        for k in keys:
            arm, seed = k.split()[0], int(k.split()[1][1:])
            f = 'WK s%d' % seed
            for kk, g in [('%.0e' % x, [r for r in recs if abs(r['kappa'] / x - 1) < 0.5]) for x in KAPS] + \
                    [('κ ≤ 1e4', [r for r in recs if r['kappa'] < 3e4])]:
                if g:
                    L.append('| %s | %s | %.2f | %.2f | %.2f | %.3f | %.1e |' % (
                        k, kk, med([r['err'][k] / r['stage1']['WK_seeds'][f] for r in g]),
                        med([r['err'][k] / r['stage1']['table_family'][f] for r in g]),
                        med([r['err'][k] / r['stage1']['table'] for r in g]), med([r['err'][k] / r['stage1']['s2int'] for r in g]),
                        med([r['err'][k] for r in g])))
        L += ['', 'Arms (median over seeds of the arm\'s models): products Chebyshev-PS / ISS-NS to match, median per κ', '',
              '| arm | ' + ' | '.join('%.0e' % x for x in KAPS) + ' |', '|---|' + '---|' * len(KAPS)]
        for arm in ARMS:
            cells = []
            for x in KAPS:
                g = [r for r in recs if abs(r['kappa'] / x - 1) < 0.5 and arm in r['products']]
                cells.append('%.0f / %.0f' % (med([r['products'][arm][0] for r in g]), med([r['products'][arm][1] for r in g])) if g else '-')
            L.append('| %s | %s |' % (arm, ' | '.join(cells)))
        L.append('')
        L.append('Diverged (error above 1): ' + ', '.join('%s %d' % (k, sum(not (r['err'][k] <= 1) for r in recs)) for k in keys))
    if 'built' in R:
        st = json.load(open(os.path.join(T.OUT, 'table_eval.json')))['built']['bands']
        L += ['', '## Built set (10,240 spectra; float32 diagonal recurrence)', '',
              '| κ band | arm | error | / WK (both seeds) | / table | Chebyshev | worse than s_1024 (WK, table) |', '|---|---|---|---|---|---|---|']
        for b, r in R['built'].items():
            for arm in ARMS:
                if arm in r:
                    L.append('| %s | %s | %.1e | %.2f | %.2f | %s | %.1f%% (%.1f%%, %.1f%%) |' % (
                        b, arm, r[arm]['error'], r[arm]['error'] / st[b]['WK']['error'], r[arm]['error'] / st[b]['table']['error'],
                        r[arm]['cheb'], r[arm]['worse'], st[b]['worse']['WK'], st[b]['worse']['table']))
        L += ['', '### Per seed and model: band median / same seed\'s WK, and / same seed\'s family table', '',
              '| κ band | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
        for b, r in R['built'].items():
            cells = []
            for k in keys:
                f = 'WK s%s' % k.split()[1][1:]
                cells.append('%.2f, %.2f' % (r['models'][k]['error'] / st[b][f]['error'], r['models'][k]['error'] / st[b]['table ' + f]['error']))
            L.append('| %s | %s |' % (b, ' | '.join(cells)))
    if 'dist' in R:
        L += ['', '## In distribution (report pool, λmax = 0.5): median ratio to the same seed\'s WK, and to its family table', '',
              '| κ | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
        for b, r in R['dist'].items():
            L.append('| %s | %s |' % (b, ' | '.join('%.2f, %.2f' % (r[k]['over_WK'], r[k]['over_table']) for k in keys if k in r)))
    open(os.path.join(out, 'ft_eval.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def csv_rows(R):
    rows = []
    for s, ts in (('t94', 'T94'), ('heldout', 'heldout')):
        for arm in ARMS:
            for x in KAPS:
                g = [r for r in R.get(s, []) if abs(r['kappa'] / x - 1) < 0.5 and arm in r['arm']]
                if g:
                    rows.append([ts, arm, '%.0e' % x, '%.3g' % med([r['arm'][arm] for r in g]),
                                 '%.3g' % med([r['arm'][arm] / r['stage1']['s2int'] for r in g]), sum(not (r['arm'][arm] <= 1) for r in g), len(g)])
    if 'built' in R:
        st = json.load(open(os.path.join(T.OUT, 'table_eval.json')))['built']['bands']
        for arm in ARMS:
            for b, r in R['built'].items():
                if arm in r:
                    rows.append(['built', arm, b, '%.3g' % r[arm]['error'], '%.3g' % (r[arm]['error'] / st[b]['s2int']['error']), '', ''])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['t94', 'heldout', 'built', 'dist'])
    ap.add_argument('--root', default=IN)
    ap.add_argument('--append_methods', action='store_true')
    a = ap.parse_args()
    runs = load_runs(a.root)
    models = O.load_models()
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    st1 = json.load(open(os.path.join(T.OUT, 'table_eval.json')))
    stage1 = {r['name']: r for s in ('t94', 'heldout') for r in st1.get(s, [])}
    path = os.path.join(a.root, 'ft_eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in a.sets:
        t0 = time.time()
        if s == 't94':
            R[s] = realistic(runs, RD.WORK, RD.matrices, stage1, cfg_i, 'T94')
        elif s == 'heldout':
            R[s] = realistic(runs, HD.WORK, HD.matrices, stage1, cfg_i, 'held-out')
        elif s == 'built':
            R[s] = built(runs, models)
        else:
            R[s] = in_distribution(runs, models)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, runs, a.root)
    rows = csv_rows(R)
    with open(os.path.join(a.root, 'ft_by_kappa.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['test_set', 'arm', 'kappa', 'median_error', 'median_ratio_to_method1', 'diverged_of_n', 'n'])
        w.writerows(rows)
    if a.append_methods:
        mpath = os.path.join(E.ROOT, 'job_summary', '2026-11-15', 'methods_by_kappa.csv')
        existing = list(csv.reader(open(mpath, encoding='utf-8')))
        have = {r[1] for r in existing[1:] if len(r) > 1}
        new = [r for r in rows if r[1] not in have]
        with open(mpath, 'a', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerows(new)
        print('appended %d rows (arms %s) to methods_by_kappa.csv; arms already there: %s' % (
            len(new), sorted({r[1] for r in new}), sorted({r[1] for r in rows} & have)))


if __name__ == '__main__':
    main()
