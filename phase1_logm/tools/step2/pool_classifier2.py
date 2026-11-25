#!/usr/bin/env python
"""Step 2 pool, case 2: the classifier over a pool for two shape families (generator and realistic-shape spectra),
against the hand-set selector. Design and hypotheses: phase1_logm/results/step2_pool.md, "Step 2, case 2". Reuses
pool_classifier.py (losses, features, network, training variants).

    python phase1_logm/tools/step2/pool_classifier2.py [--stage build|train|eval|all|report] [--smoke]
Outputs in job_summary/2026-11-24/pool_case2/.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pool_classifier as PC  # noqa: E402

F64, F32 = torch.float64, torch.float32
T, I, O, RTB, OG = PC.T, PC.I, PC.O, PC.RTB, PC.OG
dev = PC.dev
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'pool_case2_smoke' if PC.SMOKE else 'pool_case2')
PC.OUT = OUT                                                     # train() and load_net() read PC.OUT
FAMS = ('generator', 'realistic-shape')


def tables():
    R, G = T.Table(os.path.join(PC.RT, 'table_R.json')), T.Table(os.path.join(PC.RT, 'table_G.json'))
    th = RTB.Theta()
    return R, G, th


def spectra(n, seed):
    torch.manual_seed(seed)
    g = I.shape_pool(n, seed)[:n // 2].double()
    r = RTB.real_base(n - n // 2, seed)
    base = torch.cat([g, r])
    lk = np.random.default_rng(seed + 1).uniform(2.0, 6.0, n)
    fam = torch.tensor([0] * (n // 2) + [1] * (n - n // 2))
    return (torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5).double(), 10 ** lk, fam


def hand_rule(lam, nearest):
    R, G, th = tables()
    m = RTB.TabModel(OG.Nearest(R), OG.Nearest(G), th) if nearest else RTB.TabModel(R, G, th)
    return torch.cat([torch.stack(m(l, coeff_only=True)[1], 1).double().cpu() for l in lam.split(1024)])


def build():
    os.makedirs(OUT, exist_ok=True)
    R, G, th = tables()
    sets = {'train': spectra(PC.N_TRAIN, 301), 'val': spectra(PC.N_VAL, 303), 'test': spectra(PC.N_TEST, 305)}
    gk = torch.tensor([10 ** x for x in PC.GROUP_LK], dtype=F64)
    group = torch.cat([R(gk).double(), G(gk).double()])
    lam_tr, k_tr, f_tr = sets['train']
    half = PC.N_PM // 2
    gi = torch.nonzero(f_tr == 0).flatten()[:half]
    ri = torch.nonzero(f_tr == 1).flatten()[:half]
    per = torch.cat([PC.oracle_fits(lam_tr[gi], k_tr[gi.numpy()], G), PC.oracle_fits(lam_tr[ri], k_tr[ri.numpy()], R)])
    print('per-matrix fits done', flush=True)
    pool = torch.cat([group, per])
    labels = (['group, realistic-shape row, log10 κ %.1f' % x for x in PC.GROUP_LK] + ['group, generator row, log10 κ %.1f' % x for x in PC.GROUP_LK] +
              ['per-matrix fit, generator spectrum %d' % i for i in range(half)] + ['per-matrix fit, realistic-shape spectrum %d' % i for i in range(half)] +
              ['Chebyshev-PS (10)'])
    data = dict(pool=pool, labels=labels, group_lk=PC.GROUP_LK, n_group=group.shape[0])
    for name, (lam, kappa, fam) in sets.items():
        n = lam.shape[1]
        ser = PC.series_log_e2(lam)
        le = torch.stack([PC.log_e2(C, lam) for C in pool] + [PC.cheb_log_e2(lam)], 1)
        refs = {'hand-set selector, nearest rows': PC.log_e2(hand_rule(lam, True), lam),
                'hand-set selector, interpolated': PC.log_e2(hand_rule(lam, False), lam),
                'table, interpolated': PC.log_e2(T.Table()(torch.tensor(kappa, dtype=F64)).double(), lam)}
        data[name] = dict(lam=lam.float(), kappa=torch.tensor(kappa), fam=fam, ser=ser, le=le, L=PC.loss_of(le, ser[:, None], n), refs=refs, x=PC.features(lam))
        print(name, 'losses done', flush=True)
    lam_te, k_te, f_te = sets['test']
    sel = torch.cat([torch.nonzero(f_te == 0).flatten()[:PC.N_OR // 2], torch.nonzero(f_te == 1).flatten()[:PC.N_OR // 2]])
    Co = torch.cat([PC.oracle_fits(lam_te[sel[:PC.N_OR // 2]], k_te[sel[:PC.N_OR // 2].numpy()], G), PC.oracle_fits(lam_te[sel[PC.N_OR // 2:]], k_te[sel[PC.N_OR // 2:].numpy()], R)])
    data['test']['oracle_idx'] = sel
    data['test']['oracle_le'] = PC.log_e2(Co, lam_te[sel])
    torch.save(data, os.path.join(OUT, 'data.pt'))
    print('built', flush=True)


def evaluate():
    data = torch.load(os.path.join(OUT, 'data.pt'))
    net, m = PC.load_net(data)
    te = data['test']
    lam, kappa, le, L, fam = te['lam'].double(), te['kappa'].numpy(), te['le'], te['L'], te['fam'].numpy()
    a = PC.choose(net, m, te['x'])
    idx = torch.arange(len(a))
    ng, npool = data['n_group'], data['pool'].shape[0]
    les = {'classifier': le[idx, a], 'pool ceiling': le[idx, L.argmin(1)], 'Chebyshev-PS (10)': le[:, -1], 'series (1024 terms)': te['ser']}
    les.update(te['refs'])
    errs = {k: PC.rel_err(v, lam) for k, v in les.items()}
    eo = torch.full((len(a),), float('nan'), dtype=F64)
    eo[te['oracle_idx']] = PC.rel_err(te['oracle_le'], lam[te['oracle_idx']])
    errs['per-matrix oracle (128 test spectra)'] = eo
    an = a.numpy()
    kind = np.where(an < ng // 2, 'realistic-shape rows', np.where(an < ng, 'generator rows', np.where(an < ng + (npool - ng) // 2, 'per-matrix, generator',
                                                                                                         np.where(an < npool, 'per-matrix, realistic-shape', 'Chebyshev'))))
    res = dict(variant=m['variant'], variants=m['all_variants'], epoch=m['epoch'], val_regret=m['val_regret'], distinct=int(len(np.unique(an))), bands={}, choices={})
    f = math.log(lam.shape[1] * PC.DELTA_F ** 2)
    res['worse'] = {k: float((torch.clamp(v, min=f) > torch.clamp(te['ser'], min=f)).double().mean()) for k, v in les.items()}
    lk = np.log10(kappa)
    for fi, fn in enumerate(FAMS):
        res['choices'][fn] = {k: float((kind[fam == fi] == k).mean()) for k in np.unique(kind)}
        for lo, hi, b in PC.BANDS:
            s = torch.tensor((lk >= lo) & (lk < hi) & (fam == fi))
            r = {k: float(np.nanmedian(v[s].numpy())) for k, v in errs.items()}
            r['classifier / hand-set selector, nearest rows'] = float((errs['classifier'][s] / errs['hand-set selector, nearest rows'][s]).median())
            r['pool ceiling / classifier'] = float((errs['pool ceiling'][s] / errs['classifier'][s]).median())
            res['bands']['%s, %s' % (fn, b)] = r
    res['dense'] = dense(net, m, data)
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    report(res)


def dense(net, m, data):
    R, G, th = tables()
    pool = data['pool']
    out = []
    for fam, b, path in OG.families():
        Cm = np.load(path)
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        for kap in [10 ** (k + d) for k in OG.DECADES for d in OG.OFFSETS]:
            lam_r = (w.max() - kap * w.min()) / (kap - 1)
            if lam_r <= 0:
                continue
            top = w.max() + lam_r
            lam_n = np.sort((w + lam_r) / top)[::-1].copy()
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A_s = torch.tensor((Cm + lam_r * np.eye(Cm.shape[0])) / top / 2.0, device=dev, dtype=F32)
            l = torch.tensor(lam_n / 2.0)[None]
            j = int(PC.choose(net, m, PC.features(l))[0])
            e = {}
            if j < pool.shape[0]:
                e['classifier'] = O.dense_error(A_s, pool[j][None], 2.0, L_ref, nref)
            else:
                e['classifier'] = float(np.linalg.norm(PC.CP.log_cheb_matrix(A_s * 2, float(lam_n[-1]), 1.0, 10).double().cpu().numpy() - L_ref) / nref)
            e['hand-set selector, nearest rows'] = O.dense_error(A_s, hand_rule(l, True), 2.0, L_ref, nref)
            e['hand-set selector, interpolated'] = O.dense_error(A_s, hand_rule(l, False), 2.0, L_ref, nref)
            e['table, interpolated'] = O.dense_error(A_s, T.Table()(torch.tensor([kap], dtype=F64)), 2.0, L_ref, nref)
            out.append(dict(family=fam, base=b, kappa=kap, on_grid=abs(math.log10(kap) - round(math.log10(kap))) < 1e-9, choice=data['labels'][j], err=e))
            del A_s
    return out


def report(res):
    L = ['# Pool classifier, case 2 (generator and realistic-shape spectra): results', '', 'Tool `phase1_logm/tools/step2/pool_classifier2.py`. Variant %s '
         '(validation argmax regret %.3f, chosen on validation among %s), epoch %d; %d distinct candidates.' % (
             res['variant'], res['val_regret'], res['variants'], res['epoch'], res['distinct']), '',
         'Choices on test spectra: ' + '; '.join('%s: %s' % (f, ', '.join('%s %.1f%%' % (k, 100 * v) for k, v in c.items())) for f, c in res['choices'].items()), '',
         '## Test spectra: median relative error of log A per family and κ band', '']
    keys = list(next(iter(res['bands'].values())))
    L += ['| | ' + ' | '.join(res['bands']) + ' |', '|---|' + '---|' * len(res['bands'])]
    for k in keys:
        L.append('| %s | %s |' % (k, ' | '.join(('%.2f' if ' / ' in k else '%.2e') % v[k] for v in res['bands'].values())))
    L += ['', 'Worse than s_1024 (floored): ' + ', '.join('%s %.2f%%' % (k, 100 * v) for k, v in res['worse'].items()), '',
          '## Dataset matrices (dense float32), per κ: median error; median per-matrix ratio to the hand-set selector (nearest rows)', '']
    meths = list(res['dense'][0]['err'])
    for fams, name in ((('T94', 'held-out'), 'T94 + held-out'), (('validation family',), 'validation family')):
        x = [r for r in res['dense'] if r['family'] in fams]
        L += ['### %s' % name, '', '| κ | grid | matrices | ' + ' | '.join(meths) + ' | classifier / hand-set selector |', '|---|---|---|' + '---|' * (len(meths) + 1)]
        for kap in sorted({r['kappa'] for r in x}):
            y = [r for r in x if r['kappa'] == kap]
            L.append('| %.3g | %s | %d | %s | %.2f |' % (kap, 'on' if y[0]['on_grid'] else 'off', len(y), ' | '.join('%.2e' % np.median([r['err'][k] for r in y]) for k in meths),
                                                      np.median([r['err']['classifier'] / r['err']['hand-set selector, nearest rows'] for r in y])))
        for grid in (True, False):
            y = [r for r in x if r['on_grid'] == grid]
            L.append('| all %s-grid | | %d | | | | | %.2f |' % ('on' if grid else 'off', len(y), np.median([r['err']['classifier'] / r['err']['hand-set selector, nearest rows'] for r in y])))
        L.append('')
    ch = {}
    for r in res['dense']:
        k = r['choice'].split(',')[0] + (', ' + r['choice'].split(',')[1].strip().split(' ')[0] if ',' in r['choice'] else '')
        ch[k] = ch.get(k, 0) + 1
    L.append('Choices on the dataset matrices: %s' % ch)
    open(os.path.join(OUT, 'results.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['build', 'train', 'eval', 'all', 'report'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.stage in ('build', 'all'):
        build()
    if a.stage in ('train', 'all'):
        for v in ('regret', 'entropy', 'ce'):
            PC.train(v)
    if a.stage in ('eval', 'all'):
        evaluate()
    if a.stage == 'report':
        report(json.load(open(os.path.join(OUT, 'results.json'))))


if __name__ == '__main__':
    main()
