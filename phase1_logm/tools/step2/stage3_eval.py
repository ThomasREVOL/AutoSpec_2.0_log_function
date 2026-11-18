#!/usr/bin/env python
"""Plan B stage 3 (task sessions/tasks/2026-11-17_stage3.md; results phase1_logm/results/step2_plan_b.md, "Stage 3"):
the table plus a correction (src/train_logm_stage3.py), against the table first, then WK, W256, the per-matrix oracle and
Chebyshev-PS, with ft_eval.py's realistic evaluation (float32 dense recurrence) and its own built one.

Models: job_summary/2026-11-17/s3_<arm> (copies of stage3.sbatch's runs: <arm> = M_mu<mu> or P_mu<mu>), seeds 8000 and
8100; the L-BFGS model when its log says usable, else the plateau model. The correction reads the eigenvalues (arm M: the
moments; on a dense matrix they are the exact traces, so arm M costs 11 products, stated in every comparison).
  - Realistic (T94's 25, the 13 held-out): per model / table, / WK and / W256 of the same seed, / oracle, / method 1, per
    kappa and at kappa <= 1e4; Chebyshev-PS products to match; divergences; the worst per-matrix ratio to the table.
  - Built (10,240 spectra, lambda_max 0.5 exactly): band median / table, worse than s_1024 per band, and below kappa =
    1e2 the float32-relative target: a failure only if worse than both s_1024 and 10 times the float32 floor (squared
    error above 100 n delta_f^2).

    python phase1_logm/tools/step2/stage3_eval.py [--arms M_mu0 M_mu0.001] [--sets t94 heldout built]
"""
import argparse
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
import ft_eval as FE  # noqa: E402
import coeff_table as T  # noqa: E402
import coeff_table_eval as CTE  # noqa: E402
from condition_number import draw  # noqa: E402
from model.logm_stage3 import TableCorrection  # noqa: E402
from utils.logm_loss import DELTA_F  # noqa: E402

E, RD, HD, KB = FE.E, FE.RD, FE.HD, FE.KB
F64, F32 = torch.float64, torch.float32
KAPS, med = FE.KAPS, FE.med
J = lambda *p: os.path.join(E.ROOT, 'job_summary', *p)  # noqa: E731
OUT = J('2026-11-17')
SEEDS = [8000, 8100]


class S3Called(torch.nn.Module):
    """A stage 3 model called as the evaluation tools call a step 2 model: m(lam, coeff_only=True)[1] is the list of
    coefficients."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, lam, coeff_only=True, mask=None):
        coeffs, _ = self.m(lam, mask)
        return None, coeffs, None


def load_runs(arms):
    runs = {}
    for arm in arms:
        folder = J('2026-11-17', 's3_' + arm)
        for seed in SEEDS:
            stem = os.path.join(folder, 'stage3_%s_seed_%d' % (arm, seed))
            if not os.path.exists(stem + '_stdout.log'):
                print('missing: %s seed %d' % (arm, seed))
                continue
            text = open(stem + '_stdout.log', errors='ignore').read()
            a = json.loads(re.search(r'Arguments: (\{.*\})', text).group(1))['stage3']
            lb = re.search(r'^L-BFGS: best round .*usable: (True|False)', text, re.M)
            kind = 'lbfgs' if lb and lb.group(1) == 'True' and os.path.exists(stem + '_lbfgs_model.pth') else 'plateau'
            src = lambda p: os.path.normpath(os.path.join(E.ROOT, 'src', p.replace('\\', '/')))  # noqa: E731  (logged relative to src/)
            m = TableCorrection(T=10, features=a['features'], hid=a['hid'], n_ritz=a['n_ritz'],
                                scales_path=src(a['scales']), table_path=src(a['table']))
            m.load_state_dict(torch.load('%s_%s_model.pth' % (stem, kind), map_location='cpu'))
            runs[(arm, seed)] = dict(eps=0.0, kind=kind, both={kind: (S3Called(m.to(FE.device).eval()), F32)})
            print('%s seed %d: %s model (features %s, mu %g)' % (arm, seed, kind, a['features'], a['mu']))
    for tag, (m, dt, _, seed) in E.load([J('2026-11-12', 's2k_WK')], seeds=SEEDS).items():
        runs[('WK', seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
    for tag, (m, dt, _, seed) in E.load([J('2026-11-17', 's2k_W256')], seeds=SEEDS).items():
        runs[('W256', seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
    return runs


def key(arm, seed, runs):
    return '%s s%d %s' % (arm, seed, runs[(arm, seed)]['kind'])


def built(runs):
    """Band medians and failures on kappa_bands' 10,240 spectra; the stage 3 arms at lambda_max 0.5 exactly, WK and
    W256 with their own scaling; errors relative to |log A|."""
    lam_raw = draw(KB.SEED, KB.LARGE, 1000).to(F64)
    lam = KB.scaled(lam_raw).to(F64)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    lam_t = 0.5 * lam / lam[:, :1]
    floor = math.log(lam.shape[1] * DELTA_F ** 2)
    ser = KB.series_log_e(lam, 1024)
    le = {'table': CTE.log_e(T.Table()(kappa), lam_t, F32)}
    for (arm, seed), r in runs.items():
        x = lam if r['eps'] > 0 else lam_t
        C = torch.cat([FE.coeffs(r['both'][r['kind']], c) for c in x.split(1024)])
        le[key(arm, seed, runs)] = CTE.log_e(C, x, F32)
    out = {}
    for lo, hi in KB.BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if not int(s.sum()):
            continue
        row = {'spectra': int(s.sum())}
        for k, v in le.items():
            fl = torch.maximum(v, torch.full_like(v, floor))
            row[k] = dict(error=(torch.exp(0.5 * v) / logn)[s].median().item(), worse=100.0 * (fl[s] > ser[s]).double().mean().item(),
                          target=100.0 * ((v[s] > ser[s]) & (v[s] > floor + 2 * math.log(10))).double().mean().item(),
                          over_table=torch.exp(0.5 * (v - le['table']))[s].median().item())
        out[KB.band_name(lo, hi)] = row
    return out


def report(R, runs, arms):
    keys = [(a, s) for a in arms for s in SEEDS if (a, s) in runs]
    L = ['# Plan B stage 3: tables', '', 'Tool `phase1_logm/tools/step2/stage3_eval.py`. Arm M uses 11 products (A² for '
         'tr(A³), tr(A⁴)), the table, WK and W256 10. Models: ' + ', '.join(key(a, s, runs) for a, s in keys) + '.']
    for s, title in (('t94', "T94's 25 realistic matrices"), ('heldout', 'The 13 held-out matrices')):
        if s not in R:
            continue
        recs = R[s]
        L += ['', '## %s (float32 dense recurrence)' % title, '', '| model | ratio | ' + ' | '.join('%.0e' % x for x in KAPS) +
              ' | κ ≤ 1e4 | worst matrix |', '|---|---|' + '---|' * (len(KAPS) + 2)]
        for arm, seed in keys:
            k = key(arm, seed, runs)
            for lab, f in (('table', lambda r: r['stage1']['table']), ('WK', lambda r: r['err'][key('WK', seed, runs)]),
                           ('W256', lambda r: r['err'][key('W256', seed, runs)]), ('oracle', lambda r: r['stage1']['oracle']),
                           ('method 1', lambda r: r['stage1']['s2int'])):
                q = [(x, x['err'][k] / f(x)) for x in recs]
                cells = [med([v for x, v in q if abs(x['kappa'] / kk - 1) < 0.5]) for kk in KAPS]
                L.append('| %s | / %s | %s | %.2f | %s |' % (k, lab, ' | '.join('%.2f' % c for c in cells),
                                                            med([v for x, v in q if x['kappa'] < 3e4]),
                                                            '%.2f' % max(v for _, v in q) if lab == 'table' else ''))
        L += ['', 'Diverged (error above 1): ' + ', '.join('%s %d' % (key(a, s_, runs), sum(not (r['err'][key(a, s_, runs)] <= 1) for r in recs))
                                                    for a, s_ in keys)]
        L += ['', 'Chebyshev-PS products to match, median over seeds, per κ (stage 3 arms: 11 products of their own): ' + '; '.join(
            '%s %s' % (arm, ', '.join('%.0f' % med([r['products'][arm][0] for r in recs if abs(r['kappa'] / x - 1) < 0.5]) for x in KAPS))
            for arm in list(arms) + ['WK', 'W256'] if any(arm in r['products'] for r in recs)) + '; table ' + ', '.join(
            '%.0f' % med([r['stage1']['products']['table'][0] for r in recs if abs(r['kappa'] / x - 1) < 0.5]) for x in KAPS)]
    if 'built' in R:
        L += ['', '## Built set (10,240 spectra): band median / table (median of per-spectrum ratios); worse than s_1024; '
              'below 1e2 the float32-relative target (worse than s_1024 and 10 times the float32 floor)', '',
              '| κ band | ' + ' | '.join(key(a, s, runs) for a, s in keys) + ' | table |', '|---|' + '---|' * (len(keys) + 1)]
        for b, r in R['built'].items():
            cells = ['%.2f, %.1f%%%s' % (r[key(a, s, runs)]['over_table'], r[key(a, s, runs)]['worse'],
                                        ' (target %.1f%%)' % r[key(a, s, runs)]['target'] if b.startswith('below') else '') for a, s in keys]
            L.append('| %s | %s | %.1f%%%s |' % (b, ' | '.join(cells), r['table']['worse'],
                                                 ' (target %.1f%%)' % r['table']['target'] if b.startswith('below') else ''))
    open(os.path.join(OUT, 'stage3_eval.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=['M_mu0'])
    ap.add_argument('--sets', nargs='+', default=['t94', 'heldout', 'built'])
    a = ap.parse_args()
    runs = load_runs(a.arms)
    FE.ARMS, FE.SEEDS = tuple(x for x in list(a.arms) + ['WK', 'W256'] if any((x, s) in runs for s in SEEDS)), SEEDS
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    st1 = json.load(open(os.path.join(T.OUT, 'table_eval.json')))
    stage1 = {r['name']: r for s in ('t94', 'heldout') for r in st1.get(s, [])}
    path = os.path.join(OUT, 'stage3_eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in a.sets:
        t0 = time.time()
        if s == 't94':
            R[s] = FE.realistic(runs, RD.WORK, RD.matrices, stage1, cfg_i, 'T94')
        elif s == 'heldout':
            R[s] = FE.realistic(runs, HD.WORK, HD.matrices, stage1, cfg_i, 'held-out')
        elif s == 'built':
            R[s] = built(runs)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, runs, a.arms)


if __name__ == '__main__':
    main()
