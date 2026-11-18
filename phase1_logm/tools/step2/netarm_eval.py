#!/usr/bin/env python
"""Plan B network arms (task sessions/tasks/2026-11-17_network_arms.md; results phase1_logm/results/step2_plan_b.md,
"Network arms"): S-table, S-random, the control WK0 and D, against the table, WK and W256 of the same seed (S-table also
against its start and FTX, S-random against WK0), with width_eval.py's sets and code (ft_eval.py's realistic and built
evaluations; WK, W256 and FTX rerun by the same code, so every ratio is paired). A missing arm is skipped.

Models (copied back into job_summary/2026-11-17/; plateau models, or the L-BFGS model when its log says usable):
  S_table   s2n_S_table (train_logm_step2ft.py from build_logm_spread_init.py's start; exact scaling)
  S_start   the start itself, rebuilt here (the same for both seeds; exact scaling)
  S_random  s2n_S_random, WK0 s2n_WK0 (exact scaling); D s2n_D (two hidden layers; WK's scaling)
  WK        2026-11-12/s2k_WK, W256 2026-11-17/s2k_W256, FTX 2026-11-17/s2ft_FTX
Bends: per step, along log10 kappa in [0.3, 6] at lambda_max 0.5 (20,001 points), the grid cells where the activation
pattern of the step's hidden units (every hidden layer) changes: the breakpoints of the piecewise-linear coefficient map
(for one hidden layer, table_knots.py's kink count); and the units active somewhere in that range.

    python phase1_logm/tools/step2/netarm_eval.py --sets t94 heldout built
"""
import argparse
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
from build_logm_spread_init import build  # noqa: E402  (src is on the path through ft_eval's imports)
from model.logm_model import QuadraticBackbone  # noqa: E402
from model.logm_planb import DeepBackbone, load_knots  # noqa: E402

E, RD, HD = FE.E, FE.RD, FE.HD
F64, F32 = torch.float64, torch.float32
KAPS, med = FE.KAPS, FE.med
J = lambda *p: os.path.join(E.ROOT, 'job_summary', *p)  # noqa: E731
OUT = J('2026-11-17')
SEEDS = [8000, 8100]
ARMS = ('S_table', 'S_start', 'S_random', 'WK0', 'D', 'WK', 'W256', 'FTX')
DEN = {'S_table': ['WK', 'W256', 'S_start', 'FTX'], 'S_start': ['WK', 'W256', 'FTX'], 'S_random': ['WK', 'W256', 'WK0'],
       'WK0': ['WK', 'W256'], 'D': ['WK', 'W256'], 'W256': ['WK'], 'FTX': ['WK'], 'WK': []}


def model_from_log(folder, stem, kind):
    text = open(os.path.join(folder, stem + '_stdout.log'), errors='ignore').read()
    a = json.loads(re.search(r'Arguments: (\{.*\})', text).group(1))
    if a.get('mlp_block') == 'relu_mlp2_hid':
        m = DeepBackbone(T=a['T'], hid_dim=a['hid_dim'], hid2=a['hid2'], input_dim=a['input_dim'], input_transform=a['input_transform'])
    else:
        m = QuadraticBackbone(T=a['T'], hid_dim=a['hid_dim'], input_dim=a['input_dim'], mlp_block=a['mlp_block'],
                              transition=a['transition'], state_norm='exact', input_transform=a['input_transform'])
    m.load_state_dict(torch.load(os.path.join(folder, '%s_%s_model.pth' % (stem, kind)), map_location='cpu'))
    return E.Called(m.to(device=FE.device, dtype=F32).eval(), 'interval'), a, text


def load_runs():
    runs = {}
    for arm, folder in (('S_table', J('2026-11-17', 's2n_S_table')), ('S_random', J('2026-11-17', 's2n_S_random')),
                        ('WK0', J('2026-11-17', 's2n_WK0')), ('D', J('2026-11-17', 's2n_D'))):
        for seed in SEEDS:
            stem = 'step2n_%s_seed_%d' % (arm, seed)
            if not os.path.exists(os.path.join(folder, stem + '_stdout.log')):
                print('missing: %s seed %d' % (arm, seed))
                continue
            text = open(os.path.join(folder, stem + '_stdout.log'), errors='ignore').read()
            lb = re.search(r'^L-BFGS: best round .*usable: (True|False)', text, re.M)
            kind = 'lbfgs' if lb and lb.group(1) == 'True' and os.path.exists(os.path.join(folder, stem + '_lbfgs_model.pth')) else 'plateau'
            m, a, _ = model_from_log(folder, stem, kind)
            if arm in ('S_table', 'S_random', 'WK0') and a['scale_eps'] != 0:
                raise SystemExit('%s seed %d was not trained with the exact scaling' % (arm, seed))
            runs[(arm, seed)] = dict(eps=a['scale_eps'], kind=kind, both={kind: (m, F32)})
            print('%s seed %d: %s model, eps %g' % (arm, seed, kind, a['scale_eps']))
    knots, rec = load_knots()
    start, _, _ = build(rec['family'], knots=knots)
    for seed in SEEDS:
        runs[('S_start', seed)] = dict(eps=0.0, kind='plateau', both={'plateau': (E.Called(start.to(device=FE.device, dtype=F32).eval(), 'interval'), F32)})
    for tag, (m, dt, _, seed) in E.load([J('2026-11-12', 's2k_WK')], seeds=SEEDS).items():
        runs[('WK', seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
    for tag, (m, dt, _, seed) in E.load([J('2026-11-17', 's2k_W256')], seeds=SEEDS).items():
        runs[('W256', seed)] = dict(eps=0.5, kind='plateau', both={'plateau': (m, dt)})
    FE.ARMS, FE.SEEDS = ('FTX',), SEEDS
    for (arm, seed), r in FE.load_runs(J('2026-11-17')).items():
        if arm == 'FTX':
            runs[(arm, seed)] = r
    return runs


def key(arm, seed, runs):
    return '%s s%d %s' % (arm, seed, runs[(arm, seed)]['kind'])


def bends(called):
    """Per step: (breakpoints in log10 kappa [0.3, 6], units active there), every hidden layer's units together."""
    m = called.m
    lk = np.linspace(0.0, 6.5, 20001)
    lam = torch.cat([torch.full((len(lk), 5), 0.5, dtype=F64), torch.tensor(0.5 / 10 ** lk)[:, None].repeat(1, 5)], 1)
    pre, hooks = {}, []
    for t, mlp in enumerate(m.iterative_mlps):
        lins = [l for l in mlp.mlp if isinstance(l, torch.nn.Linear)][:-1]
        for j, l in enumerate(lins):
            hooks.append(l.register_forward_hook(lambda mod, i, o, t=t, j=j: pre.__setitem__((t, j), (o > 0).cpu())))
    with torch.no_grad():
        called(lam.to(device=FE.device, dtype=next(m.parameters()).dtype))
    for h in hooks:
        h.remove()
    inr = (lk >= 0.3) & (lk <= 6.0)
    out = []
    for t in range(len(m.iterative_mlps)):
        s = torch.cat([pre[k] for k in sorted(pre) if k[0] == t], 1).numpy()
        out.append((int(((s[1:] != s[:-1]).any(1) & inr[1:]).sum()), int(s[inr].any(0).sum())))
    return out


def ratio(recs, num, den):
    def r(rec):
        d = rec['stage1'][den] if den in ('table', 's2int') else rec['err'][den]
        return rec['err'][num] / d
    cells = [med([r(x) for x in recs if abs(x['kappa'] / k - 1) < 0.5]) for k in KAPS]
    return cells, med([r(x) for x in recs if x['kappa'] < 3e4])


def report(R, runs):
    keys = [(arm, s) for arm in ARMS for s in SEEDS if (arm, s) in runs]
    L = ['# Plan B network arms: tables', '', 'Tool `phase1_logm/tools/step2/netarm_eval.py`; every model run by the same code on '
         'the same matrices; medians of per-matrix ratios, paired within a seed. Models: ' + ', '.join(
             key(a, s, runs) for a, s in keys) + '.']
    if 'bends' in R:
        L += ['', '## Bends per step along log10 κ ∈ [0.3, 6] (λmax = 0.5): breakpoints (units active)', '']
        for k, v in R['bends'].items():
            L.append('- %s: %s; total %d' % (k, ', '.join('%d (%d)' % tuple(x) for x in v), sum(x[0] for x in v)))
    for s, title in (('t94', "T94's 25 realistic matrices"), ('heldout', 'The 13 held-out matrices')):
        if s not in R:
            continue
        recs = R[s]
        L += ['', '## %s (float32 dense recurrence)' % title, '', '| model | ratio | ' + ' | '.join('%.0e' % x for x in KAPS) +
              ' | κ ≤ 1e4 |', '|---|---|' + '---|' * (len(KAPS) + 1)]
        for arm, seed in keys:
            k = key(arm, seed, runs)
            for d in ['table'] + [x for x in DEN[arm] if (x, seed) in runs] + ['s2int']:
                dk = d if d in ('table', 's2int') else key(d, seed, runs)
                cells, all4 = ratio(recs, k, dk)
                L.append('| %s | / %s | %s | %.2f |' % (k, {'s2int': 'method 1'}.get(d, d), ' | '.join('%.2f' % c for c in cells), all4))
        L += ['', 'Diverged (error above 1): ' + ', '.join('%s %d' % (key(a, s_, runs), sum(not (r['err'][key(a, s_, runs)] <= 1) for r in recs))
                                                    for a, s_ in keys)]
        L += ['', 'Chebyshev-PS / ISS-NS products to match (median over the arm\'s seeds), per κ: ' + '; '.join(
            '%s %s' % (arm, ', '.join('%.0f' % med([r['products'][arm][0] for r in recs if abs(r['kappa'] / x - 1) < 0.5])
                                      for x in KAPS)) for arm in ARMS if any(arm in r['products'] for r in recs))]
    if 'built' in R:
        st = json.load(open(os.path.join(T.OUT, 'table_eval.json')))['built']['bands']
        L += ['', '## Built set (10,240 spectra; float32 diagonal recurrence): band median / table; / same-seed references; '
              'worse than s_1024', '', '| κ band | model | / table | ratios | worse (table) |', '|---|---|---|---|---|']
        for b, r in R['built'].items():
            for arm, seed in keys:
                k = key(arm, seed, runs)
                e = r['models'][k]['error']
                rs = ', '.join('/ %s %.2f' % (d, e / r['models'][key(d, seed, runs)]['error']) for d in DEN[arm] if (d, seed) in runs)
                L.append('| %s | %s | %.2f | %s | %.1f%% (%.1f%%) |' % (b, k, e / st[b]['table']['error'], rs, r['models'][k]['worse'],
                                                                       st[b]['worse']['table']))
    open(os.path.join(OUT, 'netarm_eval.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['bends', 't94', 'heldout', 'built'])
    a = ap.parse_args()
    runs = load_runs()
    FE.ARMS, FE.SEEDS = tuple(arm for arm in ARMS if any((arm, s) in runs for s in SEEDS)), SEEDS
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    st1 = json.load(open(os.path.join(T.OUT, 'table_eval.json')))
    stage1 = {r['name']: r for s in ('t94', 'heldout') for r in st1.get(s, [])}
    path = os.path.join(OUT, 'netarm_eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in a.sets:
        t0 = time.time()
        if s == 'bends':
            R[s] = {key(arm, seed, runs): bends(r['both'][r['kind']][0]) for (arm, seed), r in runs.items()
                    if arm in ('S_table', 'S_start', 'S_random', 'WK0', 'D', 'WK', 'W256')}
        elif s == 't94':
            R[s] = FE.realistic(runs, RD.WORK, RD.matrices, stage1, cfg_i, 'T94')
        elif s == 'heldout':
            R[s] = FE.realistic(runs, HD.WORK, HD.matrices, stage1, cfg_i, 'held-out')
        elif s == 'built':
            R[s] = FE.built(runs, None)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, runs)


if __name__ == '__main__':
    main()
