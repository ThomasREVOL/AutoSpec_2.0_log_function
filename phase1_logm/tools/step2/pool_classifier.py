#!/usr/bin/env python
"""Step 2 pool, case 1: a classifier over a pool of recurrences for one shape family (the realistic-shape generator).
Design and hypotheses: phase1_logm/results/step2_pool.md, "Step 2, case 1".

Pool: 43 group fits (the selector's realistic-shape rows, job_summary/2026-11-18/realistic_table/table_R.json, at log10
kappa 2.0 to 6.2 by 0.1), 128 per-matrix fits (oracle from the table on 128 training spectra: Adam 500 at 1e-3, batched
L-BFGS 500), Chebyshev-PS at 10 products. Losses: log r + 0.3 max(0, log r)^2, r = squared error over s_1024's, both
floored at n delta_f^2; float32 at the eigenvalues. Classifier: 9 cheap inputs, MLP 128 x 128, softmax over the pool,
expected capped regret, argmax at inference.

    python phase1_logm/tools/step2/pool_classifier.py [--stage build|train|eval|all] [--smoke]
Outputs in job_summary/2026-11-24/pool_case1/.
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
import feature_table as FT  # noqa: E402
import realistic_table as RTB  # noqa: E402
import offgrid_check as OG  # noqa: E402
import cheb_ps as CP  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
from model.logm_stage3 import moment_features  # noqa: E402
from utils.logm_loss import DELTA_F, log_reference_error  # noqa: E402

F64, F32 = torch.float64, torch.float32
T, I, O = FT.T, FT.I, FT.O
dev = O.device
SMOKE = '--smoke' in sys.argv
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'pool_case1_smoke' if SMOKE else 'pool_case1')
N_TRAIN, N_VAL, N_TEST, N_PM, N_OR = (256, 128, 128, 8, 8) if SMOKE else (4096, 1024, 1024, 128, 128)
OR_STEPS = 5 if SMOKE else 500
EPOCHS = 5 if SMOKE else 300
RT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-18', 'realistic_table')
GROUP_LK = [round(x, 2) for x in np.arange(2.0, 6.2 + 1e-9, 0.1)]
CAP = 10.0
BANDS = [(2, 3, '1e2 to 1e3'), (3, 4, '1e3 to 1e4'), (4, 5, '1e4 to 1e5'), (5, 6.3, '1e5 to 1e6')]


def spectra(n, seed):
    base = RTB.real_base(n, seed)
    lk = np.random.default_rng(seed + 1).uniform(2.0, 6.0, n)
    return (torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5).double(), 10 ** lk


def log_e2(C, lam):
    """log squared error at the eigenvalues, float32 recurrence; C (T, 13) for every spectrum or (B, T, 13)."""
    out = []
    for i in range(0, lam.shape[0], 1024):
        l = lam[i:i + 1024].to(dev, F32)
        c = C.to(dev, F32)
        c = c.expand(l.shape[0], -1, -1) if c.dim() == 2 else c[i:i + 1024]
        with torch.no_grad():
            out.append(O.objective(c, l).double().cpu())
    return torch.cat(out)


def cheb_log_e2(lam):
    d = CP.plan(10)[0]
    out = []
    for i in range(0, lam.shape[0], 1024):
        l = lam[i:i + 1024].to(dev)
        lo, hi = l[:, -1:], l[:, :1]
        with torch.no_grad():
            X = FA.clenshaw(l.to(F32), lo.to(F32), hi.to(F32), FA.cheb_coeffs(lo, hi, d).to(F32)).double()
            out.append(torch.log(((X - torch.log(l)) ** 2).sum(1)).cpu())
    return torch.cat(out)


def series_log_e2(lam):
    return torch.cat([log_reference_error(c.to(dev), torch.ones_like(c, device=dev), 1024).cpu() for c in lam.split(1024)])


def loss_of(le, ser, n):
    f = math.log(n * DELTA_F ** 2)
    lr = torch.clamp(le, min=f) - torch.clamp(ser, min=f)
    L = lr + 0.3 * torch.relu(lr) ** 2
    return torch.where(torch.isfinite(L), L, torch.full_like(L, 1e3))


def rel_err(le, lam):
    return torch.exp(0.5 * le) / torch.log(lam / lam[:, :1]).norm(dim=1)


def features(lam):
    lam = lam.double().cpu()
    x = lam / lam[:, :1]
    kappa = x[:, 0] / x[:, -1]
    phi = moment_features(lam, None)[:, :2]
    top = torch.log(x[:, 1:5])
    bot = torch.stack([torch.log(lam[:, -2] / lam[:, -1]), torch.log(lam[:, -5] / lam[:, -1])], 1)
    return torch.cat([torch.log10(kappa)[:, None], phi, top, bot], 1).float()


def oracle_fits(lam, kappa, R):
    C0 = R(torch.tensor(kappa, dtype=F64)).to(dev)
    Ca, va = O.adam(C0, lam.to(dev), OR_STEPS, 1e-3)
    C, _ = T.lbfgs_batched(Ca, va, lam.to(dev), torch.ones(lam.shape[0], device=dev, dtype=F64), OR_STEPS)
    return C.double().cpu()


def build():
    os.makedirs(OUT, exist_ok=True)
    R = T.Table(os.path.join(RT, 'table_R.json'))
    sets = {'train': spectra(N_TRAIN, 201), 'val': spectra(N_VAL, 203), 'test': spectra(N_TEST, 205)}
    group = R(torch.tensor([10 ** x for x in GROUP_LK], dtype=F64)).double()
    lam_tr, k_tr = sets['train']
    per = oracle_fits(lam_tr[:N_PM], k_tr[:N_PM], R)
    print('per-matrix fits done', flush=True)
    pool = torch.cat([group, per])                                       # recurrence candidates; Chebyshev-PS is the last column
    labels = ['group, log10 κ %.1f' % x for x in GROUP_LK] + ['per-matrix fit %d (log10 κ %.2f)' % (i, math.log10(k_tr[i])) for i in range(N_PM)] + ['Chebyshev-PS (10)']
    data = dict(pool=pool, labels=labels, group_lk=GROUP_LK)
    for name, (lam, kappa) in sets.items():
        n = lam.shape[1]
        ser = series_log_e2(lam)
        le = torch.stack([log_e2(C, lam) for C in pool] + [cheb_log_e2(lam)], 1)          # (N, candidates)
        refs = {'table, interpolated': log_e2(T.Table()(torch.tensor(kappa, dtype=F64)).double(), lam),
                'selector rows, interpolated': log_e2(R(torch.tensor(kappa, dtype=F64)).double(), lam),
                'selector rows, nearest': log_e2(OG.Nearest(R)(torch.tensor(kappa, dtype=F64)).double(), lam)}
        data[name] = dict(lam=lam.float(), kappa=torch.tensor(kappa), ser=ser, le=le, L=loss_of(le, ser[:, None], n), refs=refs, x=features(lam))
        print(name, 'losses done', flush=True)
    lam_te, k_te = sets['test']
    Co = oracle_fits(lam_te[:N_OR], k_te[:N_OR], R)
    data['test']['oracle_le'] = log_e2(Co, lam_te[:N_OR])
    torch.save(data, os.path.join(OUT, 'data.pt'))
    print('built', flush=True)


class Net(torch.nn.Module):
    def __init__(self, d_in, m):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(d_in, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, m))
        torch.nn.init.zeros_(self.f[-1].weight)
        torch.nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return self.f(x)


def train(variant='regret'):
    """variant: 'regret' (expected capped regret), 'entropy' (minus tau H(p), tau from 1 to 0 over the first two thirds),
    'ce' (cross-entropy to each spectrum's best candidate for the first third, then expected regret)."""
    data = torch.load(os.path.join(OUT, 'data.pt'))
    tr, va = data['train'], data['val']
    mu, sd = tr['x'].mean(0), tr['x'].std(0) + 1e-6
    reg = lambda L: torch.clamp(L - L.min(1, keepdim=True).values, max=CAP)  # noqa: E731
    Xtr, Rtr = ((tr['x'] - mu) / sd).to(dev), reg(tr['L']).float().to(dev)
    Xva, Rva = ((va['x'] - mu) / sd).to(dev), reg(va['L']).float().to(dev)
    torch.manual_seed(0)
    net = Net(Xtr.shape[1], Rtr.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best = (float('inf'), None, -1)
    for ep in range(EPOCHS):
        perm = torch.randperm(Xtr.shape[0], device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            z = net(Xtr[b])
            p = torch.softmax(z, 1)
            loss = (p * Rtr[b]).sum(1).mean()
            if variant == 'entropy':
                tau = max(0.0, 1.0 - ep / (2 * EPOCHS / 3))
                loss = loss + tau * (p * torch.log_softmax(z, 1)).sum(1).mean()
            elif variant == 'ce' and ep < EPOCHS // 3:
                loss = torch.nn.functional.cross_entropy(z, Rtr[b].argmin(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a = net(Xva).argmax(1)
            v = Rva[torch.arange(len(a)), a].mean().item()
            distinct = len(torch.unique(a))
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
        if ep % 25 == 0 or ep == EPOCHS - 1:
            print('epoch %d: train expected regret %.4f, validation argmax regret %.4f, distinct candidates %d' % (ep, loss.item(), v, distinct), flush=True)
    torch.save(dict(state=best[1], mu=mu, sd=sd, epoch=best[2], val_regret=best[0], variant=variant), os.path.join(OUT, 'model_%s.pt' % variant))
    print('kept epoch %d (validation argmax regret %.4f)' % (best[2], best[0]), flush=True)


def load_net(data):
    # the variant with the lowest validation argmax regret (validation spectra only, never the test sets)
    ms = [torch.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT)) if f.startswith('model_')]
    m = min(ms, key=lambda x: x['val_regret'])
    m['all_variants'] = {x['variant']: x['val_regret'] for x in ms}
    net = Net(9, data['pool'].shape[0] + 1)
    net.load_state_dict(m['state'])
    return net.eval(), m


def choose(net, m, x):
    with torch.no_grad():
        return net((x - m['mu']) / m['sd']).argmax(1)


def evaluate():
    data = torch.load(os.path.join(OUT, 'data.pt'))
    net, m = load_net(data)
    te = data['test']
    lam, kappa, le, L = te['lam'].double(), te['kappa'].numpy(), te['le'], te['L']
    a = choose(net, m, te['x'])
    ng = len(data['group_lk'])
    idx = torch.arange(len(a))
    near = torch.tensor([int(np.argmin(np.abs(np.array(data['group_lk']) - math.log10(k)))) for k in kappa])
    best = L.argmin(1)
    les = {'classifier': le[idx, a], 'nearest group row (same pool)': le[idx, near], 'pool ceiling': le[idx, best],
           'Chebyshev-PS (10)': le[:, -1], 'series (1024 terms)': te['ser']}
    les.update(te['refs'])
    errs = {k: rel_err(v, lam) for k, v in les.items()}
    n_or = te['oracle_le'].shape[0]
    errs_or = rel_err(te['oracle_le'], lam[:n_or])
    f = math.log(lam.shape[1] * DELTA_F ** 2)
    worse = {k: float((torch.clamp(v, min=f) > torch.clamp(te['ser'], min=f)).double().mean()) for k, v in les.items()}
    kinds = np.where(a.numpy() < ng, 'group', np.where(a.numpy() < data['pool'].shape[0], 'per-matrix', 'Chebyshev'))
    res = dict(variant=m['variant'], variants=m['all_variants'], epoch=m['epoch'], val_regret=m['val_regret'], choices={k: float((kinds == k).mean()) for k in ('group', 'per-matrix', 'Chebyshev')},
               distinct=int(len(torch.unique(a))), worse=worse, bands={})
    lk = np.log10(kappa)
    for lo, hi, b in BANDS:
        s = torch.tensor((lk >= lo) & (lk < hi))
        r = {k: float(v[s].median()) for k, v in errs.items()}
        so = s[:n_or]
        r['per-matrix oracle (128 spectra)'] = float(errs_or[so].median()) if so.any() else float('nan')
        r['classifier / nearest group row'] = float((errs['classifier'][s] / errs['nearest group row (same pool)'][s]).median())
        r['classifier / selector rows, nearest'] = float((errs['classifier'][s] / errs['selector rows, nearest'][s]).median())
        r['pool ceiling / classifier'] = float((errs['pool ceiling'][s] / errs['classifier'][s]).median())
        res['bands'][b] = r
    pm = kinds == 'per-matrix'
    if pm.any():
        res['per-matrix chosen: classifier / nearest group row'] = float((errs['classifier'][torch.tensor(pm)] / errs['nearest group row (same pool)'][torch.tensor(pm)]).median())
    res['dense'] = dense(net, m, data)
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    report(res)


def dense(net, m, data):
    R = T.Table(os.path.join(RT, 'table_R.json'))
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
            j = int(choose(net, m, features(torch.tensor(lam_n / 2.0)[None]))[0])
            k_t = torch.tensor([kap], dtype=F64)
            e = {}
            if j < pool.shape[0]:
                e['classifier'] = O.dense_error(A_s, pool[j][None], 2.0, L_ref, nref)
            else:
                e['classifier'] = float(np.linalg.norm(CP.log_cheb_matrix(A_s * 2, float(lam_n[-1]), 1.0, 10).double().cpu().numpy() - L_ref) / nref)
            e['selector rows, nearest'] = O.dense_error(A_s, OG.Nearest(R)(k_t), 2.0, L_ref, nref)
            e['selector rows, interpolated'] = O.dense_error(A_s, R(k_t), 2.0, L_ref, nref)
            e['table, interpolated'] = O.dense_error(A_s, T.Table()(k_t), 2.0, L_ref, nref)
            out.append(dict(family=fam, base=b, kappa=kap, on_grid=abs(math.log10(kap) - round(math.log10(kap))) < 1e-9, choice=data['labels'][j], err=e))
            del A_s
    return out


def report(res):
    L = ['# Pool classifier, case 1 (realistic-shape generator): results', '', 'Tool `phase1_logm/tools/step2/pool_classifier.py`. Kept epoch %d '
         '(validation argmax regret %.3f; variant %s, chosen on validation among %s). Choices on test spectra: %s; %d distinct candidates.' % (
             res['epoch'], res['val_regret'], res['variant'], res['variants'], ', '.join('%s %.1f%%' % (k, 100 * v) for k, v in res['choices'].items()), res['distinct']), '',
         '## Test spectra (1,024): median relative error of log A per κ band', '']
    keys = list(next(iter(res['bands'].values())))
    L += ['| | ' + ' | '.join(b for _, _, b in BANDS) + ' |', '|---|' + '---|' * len(BANDS)]
    for k in keys:
        L.append('| %s | %s |' % (k, ' | '.join(('%.2f' if ' / ' in k else '%.2e') % res['bands'][b][k] for _, _, b in BANDS)))
    L += ['', 'Worse than s_1024 (floored): ' + ', '.join('%s %.2f%%' % (k, 100 * v) for k, v in res['worse'].items())]
    if 'per-matrix chosen: classifier / nearest group row' in res:
        L.append('Where a per-matrix fit is chosen: classifier / nearest group row %.2f (median)' % res['per-matrix chosen: classifier / nearest group row'])
    L += ['', '## Dataset matrices (dense float32), per κ: median error; median per-matrix ratio to the selector table at nearest rows', '']
    meths = list(res['dense'][0]['err'])
    for fams, name in ((('T94', 'held-out'), 'T94 + held-out'), (('validation family',), 'validation family')):
        x = [r for r in res['dense'] if r['family'] in fams]
        L += ['### %s' % name, '', '| κ | grid | matrices | ' + ' | '.join(meths) + ' | classifier / selector nearest |', '|---|---|---|' + '---|' * (len(meths) + 1)]
        for kap in sorted({r['kappa'] for r in x}):
            y = [r for r in x if r['kappa'] == kap]
            L.append('| %.3g | %s | %d | %s | %.2f |' % (kap, 'on' if y[0]['on_grid'] else 'off', len(y), ' | '.join('%.2e' % np.median([r['err'][m] for r in y]) for m in meths),
                                                      np.median([r['err']['classifier'] / r['err']['selector rows, nearest'] for r in y])))
        for grid in (True, False):
            y = [r for r in x if r['on_grid'] == grid]
            L.append('| all %s-grid | | %d | | | | | %.2f |' % ('on' if grid else 'off', len(y), np.median([r['err']['classifier'] / r['err']['selector rows, nearest'] for r in y])))
        L.append('')
    ch = {}
    for r in res['dense']:
        kind = 'group' if r['choice'].startswith('group') else 'per-matrix' if r['choice'].startswith('per') else 'Chebyshev'
        ch[kind] = ch.get(kind, 0) + 1
    L.append('- Choices on the dataset matrices: %s' % ch)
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
            train(v)
    if a.stage in ('eval', 'all'):
        evaluate()
    if a.stage == 'report':
        report(json.load(open(os.path.join(OUT, 'results.json'))))


if __name__ == '__main__':
    main()
