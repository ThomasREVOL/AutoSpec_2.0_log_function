#!/usr/bin/env python
"""Random-matrix suite, item 2 (design and hypotheses: phase1_logm/results/step2_rmt.md, "Item 2"): one flat pool (rows
per subfamily, single-matrix fits, the existing rows and case 2's fits, Chebyshev-PS), classifiers on several arms
(everything; the tail index; one family at a time), evaluation on test spectra and on the dataset matrices.

    python phase1_logm/tools/step2/rmt_pool.py --stage rows --subs 0,1   # rows of subfamilies 0 and 1 (resumable)
    python phase1_logm/tools/step2/rmt_pool.py --stage single|sets|build|train|eval|report
    --smoke: rows at 3 κ, 16 spectra per row, small sets, few steps, into rmt_pool_smoke/
Subfamilies: 0 Marchenko-Pastur, 1 spiked, 2 HTMP ν < 4, 3 HTMP ν ≥ 4, 4 low rank plus noise, 5 clustered,
6 polynomial decay, 7 isolated-top spectra, 8 original-generator spectra. Outputs in job_summary/2026-11-25/rmt_pool/.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rmt_suite as S  # noqa: E402
import pool_classifier as PC  # noqa: E402
import pool_classifier2 as PC2  # noqa: E402

F64, F32 = torch.float64, torch.float32
T, I, O, FT, RTB, OG, CP = PC.T, PC.I, PC.O, PC.FT, PC.RTB, PC.OG, PC.CP
dev = PC.dev
SMOKE = '--smoke' in sys.argv
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-25', 'rmt_pool_smoke' if SMOKE else 'rmt_pool')
CASE2 = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'pool_case2')
NAMES = S.SUBS + ['isolated-top spectra', 'original-generator spectra']
FAMILY = [0, 1, 2, 2, 3, 4, 5, 6, 7]
FAMS = ['Marchenko-Pastur', 'spiked', 'HTMP', 'low rank plus noise', 'clustered', 'polynomial decay', 'isolated-top spectra', 'original-generator spectra']
ROW_LK = [2.0, 4.0, 6.0] if SMOKE else [round(x, 2) for x in np.arange(2.0, 6.2 + 1e-9, 0.1)]
N_ROW, CHUNK = (16, 3) if SMOKE else (128, 12)
N_SET = dict(train=64, val=32, test=32) if SMOKE else dict(train=1024, val=256, test=512)
N_SINGLE, N_ORACLE = (4, 2) if SMOKE else (64, 16)
STEPS = 5 if SMOKE else 500
EPOCHS = 5 if SMOKE else 300
CAP = 10.0


def lognorm(lam):
    return torch.log(lam / lam[:, :1]).norm(dim=1)


def mean_obj(C, lam):
    with torch.no_grad():
        L = lam.to(dev)
        return float((O.objective(C.to(dev).expand(L.shape[0], -1, -1), L) - 2 * torch.log(lognorm(L))).mean())


def rows(subs):
    os.makedirs(OUT, exist_ok=True)
    R, G, _ = PC2.tables()
    tab = T.Table()
    for s in subs:
        path = os.path.join(OUT, 'rows_%d.json' % s)
        done = json.load(open(path)) if os.path.exists(path) else {}
        todo = [j for j in range(len(ROW_LK)) if str(j) not in done]
        print('%s: %d rows to fit (%d done)' % (S.SUBS[s], len(todo), len(done)), flush=True)
        for c0 in range(0, len(todo), CHUNK):
            t0, part = time.time(), todo[c0:c0 + CHUNK]
            lams, C0s, info = [], [], []
            for j in part:
                kap = 10 ** ROW_LK[j]
                d = S.draw2(S.SUBS[s], N_ROW, 10000 + 100 * s + j, n=1000, kappa=kap)
                lam = torch.tensor(np.stack([l for l, _, _ in d]))
                k = torch.tensor([kap], dtype=F64)
                starts = {'table': tab(k)[0], 'isolated-top rows': R(k)[0], 'original-generator rows': G(k)[0]}
                v = {a: mean_obj(c.double()[None], lam) for a, c in starts.items()}
                b = min(v, key=v.get)
                lams.append(lam)
                C0s.append(starts[b].double())
                info.append(dict(start=b, start_values=v, fallback=int(sum(p['way'] != 'ridge' for _, _, p in d))))
            t1 = time.time()
            C, v0, v1 = FT.fit_groups(torch.stack(C0s), torch.cat(lams), len(part))
            for j, c, a, b, inf in zip(part, C, v0, v1, info):
                done[str(j)] = dict(lk=ROW_LK[j], C=c.tolist(), before=float(a), after=float(b), **inf)
                print('%s row log10 κ %.1f: from %s, %.4f -> %.4f (power fallback %d of %d)' % (S.SUBS[s], ROW_LK[j], inf['start'], a, b, inf['fallback'], N_ROW), flush=True)
            json.dump(done, open(path, 'w'))
            print('chunk of %d: %.0f s (spectra %.0f s, fit %.0f s)' % (len(part), time.time() - t0, t1 - t0, time.time() - t1), flush=True)


def row_table(s):
    d = json.load(open(os.path.join(OUT, 'rows_%d.json' % s)))
    js = sorted(d, key=lambda j: d[j]['lk'])
    return np.array([d[j]['lk'] for j in js]), torch.tensor([d[j]['C'] for j in js], dtype=F64)


def nearest(tbl, kappa):
    lk, C = tbl
    return C[np.abs(np.log10(np.asarray(kappa, dtype=float))[:, None] - lk[None]).argmin(1)]


def make_sets():
    """Classifier spectra: per split, blocks of one subfamily and one n (λ, κ, subfamily, tail index, fallback flag)."""
    path = os.path.join(OUT, 'sets.pt')
    if os.path.exists(path):
        return torch.load(path)
    os.makedirs(OUT, exist_ok=True)
    sets = {}
    for si, split in enumerate(('train', 'val', 'test')):
        blocks = []
        for s in range(9):
            N = N_SET[split] // (2 if s in (2, 3) else 1)
            if s < 7:
                d = S.draw2(S.SUBS[s], N, 20000 + 1000 * si + s)
                for n in sorted({p['n'] for _, _, p in d}):
                    x = [(l, k, p) for l, k, p in d if p['n'] == n]
                    blocks.append(dict(lam=torch.tensor(np.stack([l for l, _, _ in x])), kappa=torch.tensor([k for _, k, _ in x], dtype=F64), sub=s,
                                       nu=torch.tensor([p.get('tail_index', float('nan')) for _, _, p in x], dtype=F64),
                                       fallback=torch.tensor([p['way'] != 'ridge' for _, _, p in x])))
            else:
                seed = 30000 + 1000 * si + s
                if s == 7:
                    base = RTB.real_base(N, seed)
                else:
                    torch.manual_seed(seed)
                    base = I.shape_pool(2 * N, seed)[:N].double()
                lk = np.random.default_rng(seed + 1).uniform(2.0, 6.0, N)
                lam = (torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5).double()
                blocks.append(dict(lam=lam, kappa=torch.tensor(10 ** lk, dtype=F64), sub=s, nu=torch.full((N,), float('nan'), dtype=F64),
                                   fallback=torch.zeros(N, dtype=torch.bool)))
            print(split, NAMES[s], 'drawn', flush=True)
        sets[split] = blocks
    torch.save(sets, path)
    return sets


def block_1000(blocks, s):
    return [b for b in blocks if b['sub'] == s and b['lam'].shape[1] == 1000][0]


def fit_single(C0, lam):
    Ca, va = O.adam(C0.to(dev), lam.to(dev), STEPS, 1e-3)
    C, _ = T.lbfgs_batched(Ca, va, lam.to(dev), torch.ones(lam.shape[0], device=dev, dtype=F64), STEPS)
    return C.double().cpu()


def single():
    """Single-matrix fits on training spectra (n = 1000) from the family's nearest row; per-matrix oracle on test spectra."""
    sets = make_sets()
    R, G, _ = PC2.tables()
    out = {}
    for s in range(9):
        for split, N in (('train', N_SINGLE), ('test', N_ORACLE)):
            if split == 'train' and s >= 7:
                continue                                                  # case 2's fits are reused
            N = N // (2 if s in (2, 3) else 1)
            b = block_1000(sets[split], s)
            lam, kap = b['lam'][:N].double(), b['kappa'][:N].numpy()
            C0 = nearest(row_table(s), kap) if s < 7 else (R if s == 7 else G)(torch.tensor(kap, dtype=F64)).double()
            t0 = time.time()
            out['%s %d' % (split, s)] = fit_single(C0, lam)
            print('%s %s: %d fits, %.0f s' % (split, NAMES[s], N, time.time() - t0), flush=True)
    torch.save(out, os.path.join(OUT, 'single.pt'))


def build():
    sets = make_sets()
    R, G, _ = PC2.tables()
    sg = torch.load(os.path.join(OUT, 'single.pt'))
    c2 = torch.load(os.path.join(CASE2, 'data.pt'))
    cands, owner, labels, kind, rlk = [], [], [], [], []
    for s in range(7):
        lk, C = row_table(s)
        cands.append(C)
        owner += [s] * len(lk)
        rlk += list(lk)
        labels += ['%s row, log10 κ %.1f' % (S.SUBS[s], x) for x in lk]
    gk = torch.tensor([10 ** x for x in PC.GROUP_LK], dtype=F64)
    for s, Tb in ((7, R), (8, G)):
        cands.append(Tb(gk).double())
        owner += [s] * len(gk)
        rlk += list(PC.GROUP_LK)
        labels += ['%s row, log10 κ %.1f' % (NAMES[s], x) for x in PC.GROUP_LK]
    kind += ['row'] * len(owner)
    for s in range(7):
        C = sg['train %d' % s]
        cands.append(C)
        owner += [s] * len(C)
        labels += ['%s single fit %d' % (S.SUBS[s], i) for i in range(len(C))]
    ng = c2['n_group']
    half = (c2['pool'].shape[0] - ng) // 2                                  # case 2: generator fits first, then isolated-top
    cands += [c2['pool'][ng + half:].double(), c2['pool'][ng:ng + half].double()]
    owner += [7] * half + [8] * half
    labels += ['isolated-top single fit %d' % i for i in range(half)] + ['original-generator single fit %d' % i for i in range(half)]
    kind += ['single'] * (len(owner) - len(kind))
    rlk += [float('nan')] * (len(owner) - len(rlk))
    pool = torch.cat(cands)
    owner.append(-1)
    labels.append('Chebyshev-PS (10)')
    kind.append('Chebyshev')
    rlk.append(float('nan'))
    data = dict(pool=pool, owner=torch.tensor(owner), labels=labels, kind=kind, row_lk=torch.tensor(rlk, dtype=F64))
    tab = T.Table()
    for split, blocks in sets.items():
        acc = {k: [] for k in ('x', 'le', 'ser', 'L', 'kappa', 'sub', 'nu', 'n', 'lnorm', 'fallback', 'ref_sel', 'ref_tab')}
        starts, off = {}, 0
        for b in blocks:
            lam = b['lam'].double()
            n = lam.shape[1]
            starts[(b['sub'], n)] = off
            off += len(lam)
            ser = PC.series_log_e2(lam)
            le = torch.stack([PC.log_e2(C, lam) for C in pool] + [PC.cheb_log_e2(lam)], 1)
            acc['x'].append(PC.features(lam))
            acc['le'].append(le)
            acc['ser'].append(ser)
            acc['L'].append(PC.loss_of(le, ser[:, None], n))
            acc['kappa'].append(b['kappa'])
            acc['sub'].append(torch.full((len(lam),), b['sub']))
            acc['nu'].append(b['nu'])
            acc['n'].append(torch.full((len(lam),), n))
            acc['lnorm'].append(lognorm(lam))
            acc['fallback'].append(b['fallback'])
            acc['ref_sel'].append(PC.log_e2(PC2.hand_rule(lam, True), lam))
            acc['ref_tab'].append(PC.log_e2(tab(b['kappa']).double(), lam))
        data[split] = {k: torch.cat(v) for k, v in acc.items()}
        if split == 'test':
            idx, les = [], []
            for s in range(9):
                C = sg['test %d' % s]
                st = starts[(s, 1000)]
                idx.append(torch.arange(st, st + len(C)))
                les.append(PC.log_e2(C, block_1000(blocks, s)['lam'][:len(C)].double()))
            data['test']['oracle_idx'] = torch.cat(idx)
            data['test']['oracle_le'] = torch.cat(les)
        print(split, 'losses done', flush=True)
    torch.save(data, os.path.join(OUT, 'data.pt'))
    print('built: %d candidates' % (pool.shape[0] + 1), flush=True)


def arms():
    A = {'everything': (list(range(9)), list(range(9))),
         'HTMP ν ≥ 4 only': ([3], [3]), 'HTMP ν < 4 only': ([2], [2]),
         'everything but HTMP ν < 4': ([s for s in range(9) if s != 2],) * 2,
         'everything but HTMP ν ≥ 4': ([s for s in range(9) if s != 3],) * 2}
    for f, name in enumerate(FAMS):
        subs = [s for s in range(9) if FAMILY[s] == f]
        A['only ' + name] = (subs, subs)
    return A


def train_arm(data, train_subs, pool_subs, variant):
    cols = torch.tensor([j for j, o in enumerate(data['owner'].tolist()) if o in pool_subs or o == -1])
    tr, va = data['train'], data['val']
    mtr, mva = torch.isin(tr['sub'], torch.tensor(train_subs)), torch.isin(va['sub'], torch.tensor(train_subs))
    X, Xv = tr['x'][mtr], va['x'][mva]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    reg = lambda L: torch.clamp(L - L.min(1, keepdim=True).values, max=CAP)  # noqa: E731
    Xtr, Rtr = ((X - mu) / sd).to(dev), reg(tr['L'][mtr][:, cols]).float().to(dev)
    Xva, Rva = ((Xv - mu) / sd).to(dev), reg(va['L'][mva][:, cols]).float().to(dev)
    torch.manual_seed(0)
    net = PC.Net(9, len(cols)).to(dev)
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
                loss = loss + max(0.0, 1.0 - ep / (2 * EPOCHS / 3)) * (p * torch.log_softmax(z, 1)).sum(1).mean()
            elif variant == 'ce' and ep < EPOCHS // 3:
                loss = torch.nn.functional.cross_entropy(z, Rtr[b].argmin(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = Rva[torch.arange(Xva.shape[0]), net(Xva).argmax(1)].mean().item()
        if v < best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, ep)
    return dict(state=best[1], mu=mu, sd=sd, cols=cols, epoch=best[2], val_regret=best[0], variant=variant)


def train():
    data = torch.load(os.path.join(OUT, 'data.pt'))
    models = {}
    for name, (ts, ps) in arms().items():
        t0 = time.time()
        ms = [train_arm(data, ts, ps, v) for v in ('regret', 'entropy', 'ce')]
        m = min(ms, key=lambda x: x['val_regret'])                      # the arm's own validation spectra only
        m['all_variants'] = {x['variant']: x['val_regret'] for x in ms}
        models[name] = m
        print('%s: %s (validation regret %s), %.0f s' % (name, m['variant'], {k: round(v, 3) for k, v in m['all_variants'].items()}, time.time() - t0), flush=True)
    torch.save(models, os.path.join(OUT, 'models.pt'))


def choose(m, x):
    net = PC.Net(9, len(m['cols']))
    net.load_state_dict(m['state'])
    net.eval()
    with torch.no_grad():
        return m['cols'][net((x.float() - m['mu'].cpu()) / m['sd'].cpu()).argmax(1)]


def med(x):
    x = x[torch.isfinite(x)]
    return float(x.median()) if len(x) else float('nan')


def evaluate():
    data = torch.load(os.path.join(OUT, 'data.pt'))
    models = torch.load(os.path.join(OUT, 'models.pt'))
    te = data['test']
    N, sub, lk = len(te['sub']), te['sub'], torch.log10(te['kappa'])
    idx = torch.arange(N)
    rel = lambda le: torch.exp(0.5 * le) / te['lnorm']  # noqa: E731
    floor = torch.log(te['n'].double() * PC.DELTA_F ** 2)
    worse = lambda le: (torch.clamp(le, min=floor) > torch.clamp(te['ser'], min=floor)).double()  # noqa: E731
    le, owner, rl = te['le'], data['owner'], data['row_lk']
    ch = {name: choose(m, te['x']) for name, m in models.items()}
    E = {name: rel(le[idx, a]) for name, a in ch.items()}

    def nearest_row(owners):
        cand = torch.nonzero(torch.isin(owner, torch.tensor(owners)) & torch.isfinite(rl)).flatten()
        d = (lk[:, None] - rl[cand][None]).abs()
        best = torch.full((N,), float('inf'), dtype=F64)
        for o in owners:                                                 # best of the owners' nearest rows
            co = torch.nonzero(owner[cand] == o).flatten()
            j = cand[co][d[:, co].argmin(1)]
            best = torch.minimum(best, rel(le[idx, j]))
        return best
    own = torch.zeros(N, dtype=F64)
    for s in range(9):
        m = sub == s
        own[m] = nearest_row([s])[m]
    existing = nearest_row([7, 8])
    ref = dict(classifier=E['everything'], **{'own family\'s nearest row': own, 'existing rows (better of the two generators\' nearest rows)': existing,
               'pool ceiling': rel(le.min(1).values), 'hand-set selector, nearest rows': rel(te['ref_sel']), 'table, interpolated': rel(te['ref_tab']),
               'Chebyshev-PS (10)': rel(le[:, -1]), 'series (1024 terms)': rel(te['ser'])})
    eo = torch.full((N,), float('nan'), dtype=F64)
    eo[te['oracle_idx']] = torch.exp(0.5 * te['oracle_le']) / te['lnorm'][te['oracle_idx']]
    ref['per-matrix oracle (subsample)'] = eo
    res = dict(variants={k: dict(variant=m['variant'], val=m['all_variants'], epoch=m['epoch']) for k, m in models.items()}, n_candidates=le.shape[1])
    res['in_distribution'] = {NAMES[s]: {k: med(v[sub == s]) for k, v in ref.items()} for s in range(9)}
    for s in range(9):
        m = sub == s
        r = res['in_distribution'][NAMES[s]]
        r['classifier / own nearest row'] = med(E['everything'][m] / own[m])
        r['classifier / hand-set selector'] = med(E['everything'][m] / ref['hand-set selector, nearest rows'][m])
        r['own nearest row / existing rows'] = med(own[m] / existing[m])
        r['pool ceiling / classifier'] = med(ref['pool ceiling'][m] / E['everything'][m])
        r['worse than the series, classifier'] = float(worse(le[idx, ch['everything']])[m].mean())
        r['worse than the series, hand-set selector'] = float(worse(te['ref_sel'])[m].mean())
        r['power fallback share'] = float(te['fallback'][m].double().mean())
        r['bands'] = {b: dict(classifier_over_own_row=med(E['everything'][m & (lk >= lo) & (lk < hi)] / own[m & (lk >= lo) & (lk < hi)]),
                              own_row_over_existing=med(own[m & (lk >= lo) & (lk < hi)] / existing[m & (lk >= lo) & (lk < hi)]),
                              classifier=med(E['everything'][m & (lk >= lo) & (lk < hi)])) for lo, hi, b in PC.BANDS}
    # tail index
    h, l_ = sub == 2, sub == 3
    res['tail_index'] = {
        'trained on ν ≥ 4, tested on ν < 4 / trained on ν < 4': med(E['HTMP ν ≥ 4 only'][h] / E['HTMP ν < 4 only'][h]),
        'trained on ν < 4, tested on ν ≥ 4 / trained on ν ≥ 4': med(E['HTMP ν < 4 only'][l_] / E['HTMP ν ≥ 4 only'][l_]),
        'everything but ν < 4, on ν < 4 / everything': med(E['everything but HTMP ν < 4'][h] / E['everything'][h]),
        'everything but ν ≥ 4, on ν ≥ 4 / everything': med(E['everything but HTMP ν ≥ 4'][l_] / E['everything'][l_]),
        'medians': {a: {'ν < 4': med(E[a][h]), 'ν ≥ 4': med(E[a][l_])} for a in ('HTMP ν < 4 only', 'HTMP ν ≥ 4 only', 'everything', 'everything but HTMP ν < 4', 'everything but HTMP ν ≥ 4')}}
    nu = te['nu']
    res['tail_index']['by ν'] = [dict(nu=(float(a), float(b)), **{k: med(E[k][(nu >= a) & (nu < b)]) for k in ('HTMP ν < 4 only', 'HTMP ν ≥ 4 only', 'everything')})
                                 for a, b in zip([1.5, 2, 2.5, 3, 4, 5, 6.5, 8], [2, 2.5, 3, 4, 5, 6.5, 8, 10.01])]
    # mismatch: one-family arms on every family, relative to that family's own one-family arm
    fam = torch.tensor([FAMILY[s] for s in sub.tolist()])
    res['mismatch'] = {f: {g: med(E['only ' + f][fam == gi] / E['only ' + g][fam == gi]) for gi, g in enumerate(FAMS)} for f in FAMS}
    res['mismatch_medians'] = {f: {g: med(E['only ' + f][fam == gi]) for gi, g in enumerate(FAMS)} for f in FAMS}
    res['mismatch']['everything'] = {g: med(E['everything'][fam == gi] / E['only ' + g][fam == gi]) for gi, g in enumerate(FAMS)}
    # pool usage (everything arm, test spectra)
    a = ch['everything']
    used = torch.zeros(le.shape[1], dtype=torch.bool)
    used[a] = True
    usage = {}
    for o in range(-1, 9):
        for k in ('row', 'single', 'Chebyshev'):
            cm = torch.tensor([(owner[j] == o) and data['kind'][j] == k for j in range(le.shape[1])])
            if cm.any():
                usage['%s, %s' % (NAMES[o] if o >= 0 else 'Chebyshev', k)] = dict(candidates=int(cm.sum()), used=int((cm & used).sum()), chosen_share=float(cm[a].double().mean()))
    res['usage'] = usage
    res['distinct'] = int(used.sum())
    res['dense'] = dense(data, models)
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    report(res)


def dense(data, models):
    pool = data['pool']
    ref = {}
    for r in csv.DictReader(open(os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'mainplot_12k.csv'))):
        ref.setdefault((r['set'], r['base'], '%.4g' % float(r['kappa'])), {})[r['method']] = float(r['error'])
    c2 = {(r['family'], r['base'], '%.4g' % r['kappa']): r['err']['classifier'] for r in json.load(open(os.path.join(CASE2, 'results.json')))['dense']}
    use = {k: m for k, m in models.items() if k == 'everything' or k.startswith('only ')}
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
            A_s = torch.tensor((Cm + lam_r * np.eye(len(w))) / top / 2.0, device=dev, dtype=F32)
            l = torch.tensor(lam_n / 2.0)[None]
            x = PC.features(l)
            cache, e, choice = {}, {}, {}
            for name, m in use.items():
                j = int(choose(m, x)[0])
                if j not in cache:
                    if j < pool.shape[0]:
                        cache[j] = O.dense_error(A_s, pool[j][None], 2.0, L_ref, nref)
                    else:
                        cache[j] = float(np.linalg.norm(CP.log_cheb_matrix(A_s * 2, float(lam_n[-1]), 1.0, 10).double().cpu().numpy() - L_ref) / nref)
                e[name] = cache[j]
                choice[name] = data['labels'][j]
            le_all = torch.cat([PC.log_e2(pool, l.expand(pool.shape[0], -1)), PC.cheb_log_e2(l)])
            e['pool ceiling (at the eigenvalues)'] = float(torch.exp(0.5 * le_all.min()) / lognorm(l)[0])
            key = (fam, b, '%.4g' % kap)
            e.update(ref.get(key, {}))
            if key in c2:
                e['case 2 classifier'] = c2[key]
            out.append(dict(family=fam, base=b, kappa=kap, on_grid=abs(math.log10(kap) - round(math.log10(kap))) < 1e-9, err=e, choice=choice))
            del A_s
        print('dense:', fam, b, flush=True)
    return out


def report(res):
    f2 = lambda v: '%.2f' % v if v == v else ''  # noqa: E731
    L = ['# Random-matrix suite, item 2: results', '', 'Tool `phase1_logm/tools/step2/rmt_pool.py`; %d candidates. Variants (chosen on each arm\'s validation spectra): %s.' % (
        res['n_candidates'], '; '.join('%s %s' % (k, v['variant']) for k, v in res['variants'].items())), '',
         '## In distribution ("everything" arm), test spectra, all κ: median relative error of log A', '']
    keys = [k for k in next(iter(res['in_distribution'].values())) if k != 'bands']
    L += ['| | ' + ' | '.join(res['in_distribution']) + ' |', '|---|' + '---|' * len(res['in_distribution'])]
    for k in keys:
        L.append('| %s | %s |' % (k, ' | '.join(('%.2f' if (' / ' in k or 'share' in k or 'worse' in k) else '%.2e') % v[k] for v in res['in_distribution'].values())))
    L += ['', '## Per κ band: classifier / own family\'s nearest row (own nearest row / existing rows)', '', '| subfamily | ' + ' | '.join(b for _, _, b in PC.BANDS) + ' |', '|---|' + '---|' * len(PC.BANDS)]
    for s, v in res['in_distribution'].items():
        L.append('| %s | %s |' % (s, ' | '.join('%s (%s)' % (f2(x['classifier_over_own_row']), f2(x['own_row_over_existing'])) for x in v['bands'].values())))
    t = res['tail_index']
    L += ['', '## Tail index', ''] + ['- %s: %.2f' % (k, v) for k, v in t.items() if isinstance(v, float)]
    L += ['', '| arm | median on ν < 4 | median on ν ≥ 4 |', '|---|---|---|'] + ['| %s | %.2e | %.2e |' % (a, v['ν < 4'], v['ν ≥ 4']) for a, v in t['medians'].items()]
    L += ['', '| ν | ' + ' | '.join(k for k in t['by ν'][0] if k != 'nu') + ' |', '|---|---|---|---|'] + [
        '| %.1f to %.1f | %s |' % (*r['nu'], ' | '.join('%.2e' % v for k, v in r.items() if k != 'nu')) for r in t['by ν']]
    L += ['', '## Mismatch: arm built on one family (rows) tested on each family (columns), median error / that family\'s own one-family arm', '',
          '| built on | ' + ' | '.join(FAMS) + ' |', '|---|' + '---|' * len(FAMS)]
    for f, v in res['mismatch'].items():
        L.append('| %s | %s |' % (f, ' | '.join(f2(v[g]) for g in FAMS)))
    L += ['', '## Pool usage ("everything" arm, test spectra): %d distinct candidates used' % res['distinct'], '', '| group | candidates | used | share of choices |', '|---|---|---|---|']
    L += ['| %s | %d | %d | %.1f%% |' % (k, v['candidates'], v['used'], 100 * v['chosen_share']) for k, v in res['usage'].items()]
    L += ['', '## Dataset matrices (dense float32): median error per κ', '']
    meths = ['everything', 'case 2 classifier', 'selector table, nearest rows', 'table, interpolated', 'Chebyshev-PS (10)', 'series (1024 terms)', 'eigh float32', 'pool ceiling (at the eigenvalues)']
    for fams, name in ((('validation family',), 'validation family'), (('T94', 'held-out'), 'T94 + held-out (final test)')):
        x = [r for r in res['dense'] if r['family'] in fams]
        L += ['### %s' % name, '', '| κ | grid | matrices | ' + ' | '.join(meths) + ' | everything / selector |', '|---|---|---|' + '---|' * (len(meths) + 1)]
        for kap in sorted({r['kappa'] for r in x}):
            y = [r for r in x if r['kappa'] == kap]
            L.append('| %.3g | %s | %d | %s | %.2f |' % (kap, 'on' if y[0]['on_grid'] else 'off', len(y), ' | '.join('%.2e' % np.median([r['err'].get(k, np.nan) for r in y]) for k in meths),
                                                       np.median([r['err']['everything'] / r['err']['selector table, nearest rows'] for r in y])))
        arms_ = [k for k in x[0]['err'] if k == 'everything' or k.startswith('only ')] + ['case 2 classifier']
        L += ['', '| median ratio to the selector table (nearest rows) | on-grid | between rows |', '|---|---|---|']
        for k in arms_:
            L.append('| %s | %s |' % (k, ' | '.join(f2(np.median([r['err'][k] / r['err']['selector table, nearest rows'] for r in x if r['on_grid'] == g and k in r['err']])) for g in (True, False))))
        L.append('')
    open(os.path.join(OUT, 'results.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['rows', 'single', 'sets', 'build', 'train', 'eval', 'report', 'after_rows'])
    ap.add_argument('--subs', default='0,1,2,3,4,5,6')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.stage == 'rows':
        rows([int(s) for s in a.subs.split(',')])
    if a.stage == 'sets':
        make_sets()
    if a.stage in ('single', 'after_rows'):
        single()
    if a.stage in ('build', 'after_rows'):
        build()
    if a.stage in ('train', 'after_rows'):
        train()
    if a.stage in ('eval', 'after_rows'):
        evaluate()
    if a.stage == 'report':
        report(json.load(open(os.path.join(OUT, 'results.json'))))


if __name__ == '__main__':
    main()
