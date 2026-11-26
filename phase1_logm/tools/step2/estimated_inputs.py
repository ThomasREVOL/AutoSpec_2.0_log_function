#!/usr/bin/env python
"""The learned selector on estimated inputs (design and hypotheses: phase1_logm/results/step2_estimated.md).

    python phase1_logm/tools/step2/estimated_inputs.py --stage subsets   # step 1: which of the nine inputs matter
    python phase1_logm/tools/step2/estimated_inputs.py --stage safety    # step 3: the safety rule for the pool
Starts from job_summary/2026-11-25/rmt_pool/data.pt (the "everything" arm of the random-matrix suite, item 2); imports
rmt_pool.py without changing it. Outputs in job_summary/2026-11-25/estimated/.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rmt_pool as RP  # noqa: E402

PC, O, CP, OG = RP.PC, RP.O, RP.CP, RP.OG
dev, F32, F64 = RP.dev, torch.float32, torch.float64
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-25', 'estimated')
SUBSETS = {'A: all nine': list(range(9)), 'B: without the smallest-eigenvalue ratios': list(range(7)),
           'C: without the top ratios': [0, 1, 2, 7, 8], 'D: log κ, φ1, φ2 only': [0, 1, 2]}
NAMES = RP.NAMES


def load_data():
    return torch.load(os.path.join(RP.OUT, 'data.pt'), weights_only=False)


def regret(L, cols):
    L = L[:, cols]
    return torch.clamp(L - L.min(1, keepdim=True).values, max=RP.CAP)


def fit(Xtr, Rtr, Xva, Rva, variant, seed=0):
    """The training loop of rmt_pool.train_arm, for any inputs; best epoch by validation regret."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = ((Xtr - mu) / sd).float().to(dev), ((Xva - mu) / sd).float().to(dev)
    Rtr, Rva = Rtr.float().to(dev), Rva.float().to(dev)
    torch.manual_seed(seed)
    net = PC.Net(Xtr.shape[1], Rtr.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best = (float('inf'), None, -1)
    E = RP.EPOCHS
    for ep in range(E):
        perm = torch.randperm(Xtr.shape[0], device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            z = net(Xtr[b])
            p = torch.softmax(z, 1)
            loss = (p * Rtr[b]).sum(1).mean()
            if variant == 'entropy':
                loss = loss + max(0.0, 1.0 - ep / (2 * E / 3)) * (p * torch.log_softmax(z, 1)).sum(1).mean()
            elif variant == 'ce' and ep < E // 3:
                loss = torch.nn.functional.cross_entropy(z, Rtr[b].argmin(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = Rva[torch.arange(Xva.shape[0]), net(Xva).argmax(1)].mean().item()
        if v < best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, ep)
    return dict(state=best[1], mu=mu, sd=sd, epoch=best[2], val_regret=best[0], variant=variant, d_in=Xtr.shape[1])


def fit_variants(Xtr, Rtr, Xva, Rva, cols, seed=0):
    ms = [fit(Xtr, Rtr, Xva, Rva, v, seed) for v in ('regret', 'entropy', 'ce')]
    m = min(ms, key=lambda x: x['val_regret'])
    m['all_variants'] = {x['variant']: round(x['val_regret'], 4) for x in ms}
    m['cols'] = cols
    return m


def choose(m, x):
    net = PC.Net(m['d_in'], len(m['cols']))
    net.load_state_dict(m['state'])
    net.eval()
    with torch.no_grad():
        return m['cols'][net(((x - m['mu']) / m['sd']).float()).argmax(1)]


def rel_of(split, j):
    return torch.exp(0.5 * split['le'][torch.arange(len(j)), j]) / split['lnorm']


def per_sub(split, e):
    return {NAMES[s]: float(e[split['sub'] == s].median()) for s in range(9)}


def dense_mats(fams=('validation family',)):
    """Dataset matrices (as rmt_pool.dense): per matrix the scaled float32 matrix (λmax = 1), its sorted eigenvalues,
    the reference log and its norm."""
    for fam, b, path in OG.families():
        if fam not in fams:
            continue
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
            A1 = torch.tensor((Cm + lam_r * np.eye(len(w))) / top, device=dev, dtype=F32)
            yield dict(family=fam, base=b, kappa=kap, on_grid=abs(math.log10(kap) - round(math.log10(kap))) < 1e-9,
                       lam_n=lam_n, L_ref=L_ref, nref=np.linalg.norm(L_ref), A1=A1)


def dense_error(pool, j, M, lmax=1.0, lmin=None):
    """Error of log A for candidate j on the dense matrix M, with the input rescaled by an estimate of λmax."""
    if j < pool.shape[0]:
        return O.dense_error(M['A1'] * (0.5 / lmax), pool[j][None], 2.0 * lmax, M['L_ref'], M['nref'])
    lo = float(M['lam_n'][-1]) if lmin is None else lmin
    return float(np.linalg.norm(CP.log_cheb_matrix(M['A1'], lo, lmax, 10).double().cpu().numpy() - M['L_ref']) / M['nref'])


def dense_exact(pool, models, fams=('validation family',)):
    """Dataset matrices (default: the validation family), exact inputs: the error of each model's choice per matrix."""
    out = []
    for M in dense_mats(fams):
        x = PC.features(torch.tensor(M['lam_n'] / 2.0)[None])
        cache, e = {}, {}
        for name, m in models.items():
            j = int(choose(m, x[:, m['xcols']])[0])
            if j not in cache:
                cache[j] = dense_error(pool, j, M)
            e[name] = cache[j]
        out.append(dict(family=M['family'], base=M['base'], kappa=M['kappa'], on_grid=M['on_grid'], err=e))
        del M['A1']
    return out


def dense_ratio(rows, name, ref):
    r = {}
    for g, lab in ((True, 'on rows'), (False, 'between rows')):
        v = [x['err'][name] / x['err'][ref] for x in rows if x['on_grid'] == g]
        r[lab] = float(np.median(v))
    return r


def subsets():
    os.makedirs(OUT, exist_ok=True)
    data = load_data()
    tr, va = data['train'], data['val']
    cols = torch.arange(tr['le'].shape[1])
    Rtr, Rva = regret(tr['L'], cols), regret(va['L'], cols)
    models = {}
    runs = list(SUBSETS.items()) + [('A, second seed', list(range(9)))]
    for name, xc in runs:
        t0 = time.time()
        m = fit_variants(tr['x'][:, xc], Rtr, va['x'][:, xc], Rva, cols, seed=1 if 'second' in name else 0)
        m['xcols'] = xc
        models[name] = m
        print('%s: %s %s, %.0f s' % (name, m['variant'], m['all_variants'], time.time() - t0), flush=True)
    torch.save(models, os.path.join(OUT, 'step1_models.pt'))
    res = dict(variants={k: m['all_variants'] for k, m in models.items()}, val={}, ratio={}, gmean={})
    for name, m in models.items():
        e = rel_of(va, choose(m, va['x'][:, m['xcols']]))
        res['val'][name] = per_sub(va, e)
    a = res['val']['A: all nine']
    for name in models:
        res['ratio'][name] = {s: res['val'][name][s] / a[s] for s in a}
        res['gmean'][name] = float(np.exp(np.mean(np.log(list(res['ratio'][name].values())))))
    ok = [n for n in SUBSETS if res['gmean'][n] <= 1.05]
    res['kept'] = min(ok, key=lambda n: (len(SUBSETS[n]), res['gmean'][n]))
    print('dense validation family ...', flush=True)
    rows = dense_exact(data['pool'], models)
    res['validation_family'] = {name: dense_ratio(rows, name, 'A: all nine') for name in models}
    res['dense_rows'] = rows
    json.dump(res, open(os.path.join(OUT, 'step1.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'dense_rows'}, indent=1, ensure_ascii=False))


def group_name(data, j):
    o, k = int(data['owner'][j]), data['kind'][j]
    return 'Chebyshev-PS' if o < 0 else '%s, %s' % (NAMES[o], k)


def safety():
    data = load_data()
    s1 = json.load(open(os.path.join(OUT, 'step1.json')))
    xc = SUBSETS[s1['kept']]
    tr, va, te = data['train'], data['val'], data['test']
    rel = torch.exp(0.5 * tr['le']) / tr['lnorm'][:, None]
    bad_a = ~torch.isfinite(rel).all(0) | (torch.nan_to_num(rel, nan=float('inf')) > 1).any(0)
    floor = torch.log(tr['n'].double() * PC.DELTA_F ** 2)[:, None]
    worse = torch.clamp(torch.nan_to_num(tr['le'], nan=float('inf')), min=floor) > torch.clamp(tr['ser'][:, None], min=floor)
    share = torch.stack([worse[tr['sub'] == s].double().mean(0) for s in range(9)])
    bad_b = (share > 0.01).any(0)
    unsafe = bad_a | bad_b
    safe = torch.nonzero(~unsafe).flatten()
    groups = {}
    for j in range(len(unsafe)):
        g = groups.setdefault(group_name(data, j), dict(candidates=0, removed=0, error_above_1=0, worse_than_series=0))
        g['candidates'] += 1
        g['removed'] += int(unsafe[j])
        g['error_above_1'] += int(bad_a[j])
        g['worse_than_series'] += int(bad_b[j])
    torch.save(safe, os.path.join(OUT, 'safe_cols.pt'))
    print('unsafe: %d of %d (error above 1: %d; worse than the series on > 1%%: %d)' % (int(unsafe.sum()), len(unsafe), int(bad_a.sum()), int(bad_b.sum())), flush=True)
    m = fit_variants(tr['x'][:, xc], regret(tr['L'], safe), va['x'][:, xc], regret(va['L'], safe), safe)
    m['xcols'] = xc
    m1 = torch.load(os.path.join(OUT, 'step1_models.pt'), weights_only=False)[s1['kept']]
    torch.save(m, os.path.join(OUT, 'step3_model.pt'))
    res = dict(rule='unsafe if the relative error of log A exceeds 1 on any training spectrum, or worse than the series '
                    'on more than 1% of the training spectra of any subfamily', kept_subset=s1['kept'],
               removed=int(unsafe.sum()), of=len(unsafe), groups=groups, variant=m['all_variants'])
    ser_te = torch.exp(0.5 * te['ser']) / te['lnorm']
    for name, mm in (('safe pool', m), ('full pool', m1)):
        e = rel_of(te, choose(mm, te['x'][:, xc]))
        res.setdefault('test', {})[name] = per_sub(te, e)
        res.setdefault('test_worse_than_series', {})[name] = int((e > ser_te).sum())
    res['test_ratio'] = {s: res['test']['safe pool'][s] / res['test']['full pool'][s] for s in res['test']['safe pool']}
    rows = dense_exact(data['pool'], {'safe pool': m, 'full pool': m1})
    res['validation_family'] = dense_ratio(rows, 'safe pool', 'full pool')
    res['validation_family_worse_than_series'] = 'see step 2 (series errors come from mainplot_12k.csv)'
    res['dense_rows'] = rows
    json.dump(res, open(os.path.join(OUT, 'step3.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'dense_rows'}, indent=1, ensure_ascii=False))


KS = [8, 16, 30, 50]
REPEATS, SEEDS = 4, dict(train=1000, val=2000, test=3000, dense=777)


def lanczos(matvec, V0, k):
    th, wt, _, _ = lanczos_res(matvec, V0, k)
    return th, wt


def lanczos_res(matvec, V0, k):
    """k Lanczos steps, float32, full reorthogonalization (two passes); V0 (B, n) float32 on the device.
    Returns the Ritz values (B, k) descending, their weights (squared first components of the Ritz vectors), and the
    residual norm of the top Ritz pair β_k |u_k1| (no extra product: β_k is the norm left after the last step), float64."""
    B, n = V0.shape
    Q = torch.zeros(B, k, n, device=V0.device, dtype=F32)
    q = V0 / V0.norm(dim=1, keepdim=True)
    al, be = [], []
    for j in range(k):
        Q[:, j] = q
        w = matvec(q)
        al.append((q * w).sum(1))
        for _ in range(2):
            w = w - torch.einsum('bk,bkn->bn', torch.einsum('bkn,bn->bk', Q[:, :j + 1], w), Q[:, :j + 1])
        b = w.norm(dim=1).clamp_min(1e-30)
        if j < k - 1:
            be.append(b)
            q = w / b[:, None]
    a, bb = torch.stack(al, 1).double(), torch.stack(be, 1).double()
    Tm = torch.diag_embed(a) + torch.diag_embed(bb, 1) + torch.diag_embed(bb, -1)
    th, U = torch.linalg.eigh(Tm)
    res = b.double() * U[:, -1, -1].abs()
    return th.flip(1).clamp_min(1e-30), (U[:, 0, :] ** 2).flip(1), res, b.double()


def inputs_E(th, tr, fro2, n, xc):
    """Step 1's inputs from Ritz values (descending), the exact trace and squared Frobenius norm."""
    kap = (th[:, 0] / th[:, -1]).clamp_min(1.2)
    lk = torch.log(kap)
    phi1 = -torch.log(tr / (n * th[:, 0])) / lk
    phi2 = -torch.log(fro2 / (n * th[:, 0] ** 2)) / (2 * lk)
    top = torch.log(th[:, 1:5] / th[:, :1])
    bot = torch.stack([torch.log(th[:, -2] / th[:, -1]), torch.log(th[:, -5] / th[:, -1])], 1)
    return torch.cat([torch.log10(kap)[:, None], phi1[:, None], phi2[:, None], top, bot], 1)[:, xc].float().cpu()


def inputs_L(th, wt, tr, fro2, n):
    """The raw probe: ln θi/θ1 (i = 2..k), the k weights, φ1 and φ2 with the estimated κ."""
    lk = torch.log((th[:, 0] / th[:, -1]).clamp_min(1.2))
    phi1 = -torch.log(tr / (n * th[:, 0])) / lk
    phi2 = -torch.log(fro2 / (n * th[:, 0] ** 2)) / (2 * lk)
    return torch.cat([torch.log(th[:, 1:] / th[:, :1]), wt, phi1[:, None], phi2[:, None]], 1).float().cpu()


def probe_spectra(lam, k, seed):
    """Lanczos on diagonal spectra lam (N, n), λmax = 0.5; per spectrum (θ, weights, trace, ‖·‖F²)."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    ths, wts = [], []
    B = max(32, 2 ** 18 // lam.shape[1])
    for i in range(0, lam.shape[0], B):
        l = lam[i:i + B].to(dev, F32)
        V0 = torch.randn(l.shape, generator=g, dtype=F32).to(dev)
        th, wt = lanczos(lambda q: l * q, V0, k)
        ths.append(th.cpu())
        wts.append(wt.cpu())
    lam64 = lam.double()
    return torch.cat(ths), torch.cat(wts), lam64.sum(1), (lam64 ** 2).sum(1)


def split_probes(blocks, k, seed, repeats=1):
    """Probes for every row of a split (rows in the order of data.pt: the blocks in order), `repeats` start vectors."""
    out = []
    for r in range(repeats):
        th, wt, tr, fr, nn = [], [], [], [], []
        for bi, b in enumerate(blocks):
            t, w, a, f = probe_spectra(b['lam'], k, seed + 7919 * r + 31 * bi)
            th.append(t), wt.append(w), tr.append(a), fr.append(f), nn.append(torch.full((len(a),), b['lam'].shape[1], dtype=F64))
        out.append(tuple(torch.cat(x) for x in (th, wt, tr, fr, nn)))
    return out


def est_error(pool, le, lnorm, blocks, j, th1):
    """Relative error of the chosen candidates with the input rescaled by the estimated λmax (θ1). Chebyshev-PS keeps
    its exact-bound loss (counted)."""
    e = torch.empty(len(j), dtype=F64)
    off, n_cheb = 0, 0
    for b in blocks:
        N = b['lam'].shape[0]
        jj, s = j[off:off + N], th1[off:off + N]
        isc = jj >= pool.shape[0]
        n_cheb += int(isc.sum())
        lam = b['lam'].double() * (0.5 / s)[:, None]
        le_b = le[off:off + N][torch.arange(N), jj].clone()
        if (~isc).any():
            le_b[~isc] = PC.log_e2(pool[jj[~isc]], lam[~isc])
        e[off:off + N] = torch.exp(0.5 * le_b) / lnorm[off:off + N]
        off += N
    return e, n_cheb


def estimate():
    data = load_data()
    sets = RP.make_sets()
    s1 = json.load(open(os.path.join(OUT, 'step1.json')))
    xc = SUBSETS[s1['kept']]
    safe = torch.load(os.path.join(OUT, 'safe_cols.pt'))
    ex = torch.load(os.path.join(OUT, 'step3_model.pt'), weights_only=False)
    tr, va, te = data['train'], data['val'], data['test']
    pool = data['pool']
    Rtr, Rva = regret(tr['L'], safe), regret(va['L'], safe)
    models, res = {}, dict(kept_subset=s1['kept'], k=KS, arms={})
    ex_te = rel_of(te, choose(ex, te['x'][:, xc]))
    res['exact_test'] = per_sub(te, ex_te)
    for k in KS:
        t0 = time.time()
        P_tr = split_probes(sets['train'], k, SEEDS['train'], REPEATS)
        (P_va,), (P_te,) = split_probes(sets['val'], k, SEEDS['val']), split_probes(sets['test'], k, SEEDS['test'])
        assert P_tr[0][0].shape[0] == len(tr['sub']) and P_te[0].shape[0] == len(te['sub'])     # rows in data.pt order
        print('k = %d: probes %.0f s' % (k, time.time() - t0), flush=True)
        for arm in ('E', 'L'):
            f = (lambda P: inputs_E(P[0], P[2], P[3], P[4], xc)) if arm == 'E' else (lambda P: inputs_L(P[0], P[1], P[2], P[3], P[4]))
            Xtr = torch.cat([f(P) for P in P_tr])
            t1 = time.time()
            m = fit_variants(Xtr, Rtr.repeat(REPEATS, 1), f(P_va), Rva, safe)
            m['arm'], m['k'] = arm, k
            models['%s%d' % (arm, k)] = m
            j = choose(m, f(P_te))
            e, nc = est_error(pool, te['le'], te['lnorm'], sets['test'], j, P_te[0][:, 0])
            res['arms']['%s%d' % (arm, k)] = dict(variant=m['all_variants'], test=per_sub(te, e), chebyshev_picks=nc,
                                                  test_ratio_to_exact={s: v / res['exact_test'][s] for s, v in per_sub(te, e).items()})
            print('%s, k = %d: %s, %.0f s; test / exact %s' % (arm, k, m['variant'], time.time() - t1,
                                                               {s: round(v, 2) for s, v in res['arms']['%s%d' % (arm, k)]['test_ratio_to_exact'].items()}), flush=True)
        torch.save(models, os.path.join(OUT, 'step2_models.pt'))
    res['dense'] = dense_estimated(pool, ex, models, xc)
    json.dump(res, open(os.path.join(OUT, 'step2.json'), 'w'), indent=1)


def dense_estimated(pool, ex, models, xc):
    import csv
    ref = {}
    for r in csv.DictReader(open(os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'mainplot_12k.csv'))):
        ref.setdefault((r['set'], r['base'], '%.4g' % float(r['kappa'])), {})[r['method']] = float(r['error'])
    out = []
    for M in dense_mats(('T94', 'held-out', 'validation family')):
        A1, n = M['A1'], M['A1'].shape[0]
        tr, fro2 = torch.trace(A1.double()).cpu()[None], (A1.double() ** 2).sum().cpu()[None]
        nn = torch.full((1,), n, dtype=F64)
        g = torch.Generator(device='cpu').manual_seed(SEEDS['dense'])
        V0 = torch.randn((1, n), generator=g, dtype=F32).to(dev)
        x = PC.features(torch.tensor(M['lam_n'] / 2.0)[None])
        cache, e, est = {}, {}, {}
        j = int(choose(ex, x[:, xc])[0])
        e['exact inputs'] = cache.setdefault((j, 1.0), dense_error(pool, j, M))
        for k in KS:
            th, wt = lanczos(lambda q: (A1 @ q.T).T, V0, k)
            th, wt = th.cpu(), wt.cpu()
            est[k] = dict(lmax=float(th[0, 0]), lmin_over_true=float(th[0, -1] / M['lam_n'][-1]))
            for arm in ('E', 'L'):
                m = models['%s%d' % (arm, k)]
                xin = inputs_E(th, tr, fro2, nn, xc) if arm == 'E' else inputs_L(th, wt, tr, fro2, nn)
                j = int(choose(m, xin)[0])
                key = (j, float(th[0, 0]))
                if key not in cache:
                    cache[key] = dense_error(pool, j, M, lmax=float(th[0, 0]), lmin=float(th[0, -1]))
                e['%s%d' % (arm, k)] = cache[key]
        e.update(ref.get((M['family'], M['base'], '%.4g' % M['kappa']), {}))
        out.append(dict(family=M['family'], base=M['base'], kappa=M['kappa'], on_grid=M['on_grid'], err=e, estimate=est))
        del M['A1'], A1
        print(M['family'], M['base'], '%.3g' % M['kappa'], 'done', flush=True)
    return out


def own_lk(data):
    """log10 κ each candidate was fitted for: rows their row κ; single fits the κ of their training spectrum; NaN for
    Chebyshev-PS. Same order as rmt_pool.build."""
    sets = RP.make_sets()
    lk = data['row_lk'].clone()
    singles = [torch.log10(RP.block_1000(sets['train'], s)['kappa'][:RP.N_SINGLE // (2 if s in (2, 3) else 1)].double()) for s in range(7)]
    half = PC.N_PM // 2
    c2 = np.random.default_rng(301 + 1).uniform(2.0, 6.0, PC.N_TRAIN)        # case 2's training κ (pool_classifier2.spectra)
    singles += [torch.tensor(c2[PC.N_TRAIN // 2:PC.N_TRAIN // 2 + half]), torch.tensor(c2[:half])]   # isolated-top fits, then generator fits
    s = torch.cat(singles)
    nr = int(torch.isfinite(lk[:-1]).sum())
    assert nr + len(s) + 1 == len(lk)
    lk[nr:nr + len(s)] = s
    return lk


def safety2():
    """Rule 2 (step2_estimated.md): each candidate judged on the training spectra within W decades of its own κ."""
    data = load_data()
    s1 = json.load(open(os.path.join(OUT, 'step1.json')))
    xc = SUBSETS[s1['kept']]
    tr, va, te = data['train'], data['val'], data['test']
    olk = own_lk(data)
    m1 = torch.load(os.path.join(OUT, 'step1_models.pt'), weights_only=False)[s1['kept']]
    jv = choose(m1, va['x'][:, xc])
    d = (torch.log10(va['kappa'].double()) - olk[jv]).abs()
    d = d[torch.isfinite(d)]
    W = math.ceil(float(torch.quantile(d, 0.99)) * 10 - 1e-9) / 10
    print('pick distance on validation spectra: median %.2f, 99%% %.2f; window W = %.1f' % (float(d.median()), float(torch.quantile(d, 0.99)), W), flush=True)
    lkt = torch.log10(tr['kappa'].double())
    near = ((lkt[:, None] - olk[None]).abs() <= W) | ~torch.isfinite(olk)[None]          # (spectra, candidates)
    rel = torch.nan_to_num(torch.exp(0.5 * tr['le']) / tr['lnorm'][:, None], nan=float('inf'))
    bad_a = ((rel > 1) & near).any(0)
    floor = torch.log(tr['n'].double() * PC.DELTA_F ** 2)[:, None]
    worse = (torch.clamp(torch.nan_to_num(tr['le'], nan=float('inf')), min=floor) > torch.clamp(tr['ser'][:, None], min=floor)) & near
    bad_b = torch.zeros(len(olk), dtype=torch.bool)
    for s in range(9):
        ms = tr['sub'] == s
        cnt = near[ms].sum(0)
        bad_b |= (cnt >= 20) & (worse[ms].sum(0) > 0.01 * cnt)
    unsafe = bad_a | bad_b
    safe = torch.nonzero(~unsafe).flatten()
    groups = {}
    for j in range(len(unsafe)):
        g = groups.setdefault(group_name(data, j), dict(candidates=0, removed=0, error_above_1=0, worse_than_series=0))
        g['candidates'] += 1
        g['removed'] += int(unsafe[j])
        g['error_above_1'] += int(bad_a[j])
        g['worse_than_series'] += int(bad_b[j])
    torch.save(safe, os.path.join(OUT, 'safe_cols.pt'))
    print('rule 2 unsafe: %d of %d (error above 1: %d; worse than the series: %d)' % (int(unsafe.sum()), len(unsafe), int(bad_a.sum()), int(bad_b.sum())), flush=True)
    m = fit_variants(tr['x'][:, xc], regret(tr['L'], safe), va['x'][:, xc], regret(va['L'], safe), safe)
    m['xcols'] = xc
    torch.save(m, os.path.join(OUT, 'step3_model.pt'))
    res = dict(rule='rule 2: judged on the training spectra within W decades of the candidate\'s own κ; unsafe if the '
                    'relative error exceeds 1 on any of them, or worse than the series on more than 1% of a subfamily\'s '
                    '(at least 20 spectra)', W=W, kept_subset=s1['kept'], removed=int(unsafe.sum()), of=len(unsafe),
               groups=groups, variant=m['all_variants'])
    ser_te = torch.exp(0.5 * te['ser']) / te['lnorm']
    for name, mm in (('safe pool', m), ('full pool', m1)):
        e = rel_of(te, choose(mm, te['x'][:, xc]))
        res.setdefault('test', {})[name] = per_sub(te, e)
        res.setdefault('test_worse_than_series', {})[name] = int((e > ser_te).sum())
        res.setdefault('test_max', {})[name] = float(e.max())
    res['test_ratio'] = {s: res['test']['safe pool'][s] / res['test']['full pool'][s] for s in res['test']['safe pool']}
    rows = dense_exact(data['pool'], {'safe pool': m, 'full pool': m1})
    res['validation_family'] = dense_ratio(rows, 'safe pool', 'full pool')
    res['dense_rows'] = rows
    json.dump(res, open(os.path.join(OUT, 'step3_rule2.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'dense_rows'}, indent=1, ensure_ascii=False))


ALL = ('T94', 'held-out', 'validation family')


def exact9():
    """Head's adjustment 1: the reference for the 1.2 rule is all nine exact inputs, retrained on the safe pool."""
    data = load_data()
    tr, va, te = data['train'], data['val'], data['test']
    safe = torch.load(os.path.join(OUT, 'safe_cols.pt'))
    xc = list(range(9))
    m = fit_variants(tr['x'], regret(tr['L'], safe), va['x'], regret(va['L'], safe), safe)
    m['xcols'] = xc
    torch.save(m, os.path.join(OUT, 'exact9_model.pt'))
    print('all nine, safe pool: %s %s' % (m['variant'], m['all_variants']), flush=True)
    res = dict(variant=m['all_variants'], test=per_sub(te, rel_of(te, choose(m, te['x']))),
               dense=dense_exact(data['pool'], {'all nine exact': m}, ALL))
    json.dump(res, open(os.path.join(OUT, 'step2_exact9.json'), 'w'), indent=1)


def per_kappa(rows, key, fams):
    ks = sorted({r['kappa'] for r in rows if r['family'] in fams})
    return ks, {k: float(np.median([r['err'][key] for r in rows if r['family'] in fams and r['kappa'] == k and key in r['err']])) for k in ks}


def report2():
    """Step 2's tables, the 1.2 rule against all nine exact inputs (D exact as a second line), reliability."""
    r = json.load(open(os.path.join(OUT, 'step2.json')))
    e9 = json.load(open(os.path.join(OUT, 'step2_exact9.json')))
    x9 = {(d['family'], d['base'], '%.4g' % d['kappa']): d['err']['all nine exact'] for d in e9['dense']}
    rows = r['dense']
    for d in rows:
        d['err']['all nine exact'] = x9[(d['family'], d['base'], '%.4g' % d['kappa'])]
        d['err']['D exact'] = d['err'].pop('exact inputs')
    arms = ['%s%d' % (a, k) for k in KS for a in ('E', 'L')]
    lines = ['all nine exact', 'D exact'] + arms
    out = dict(rule={}, reliability={}, per_kappa={}, estimate={}, in_distribution={})
    L = ['# Step 2: estimated inputs, tables', '']
    for fams, name in ((('validation family',), 'validation family'), (('T94', 'held-out'), 'T94 + held-out')):
        ks, _ = per_kappa(rows, 'all nine exact', fams)
        med = {key: per_kappa(rows, key, fams)[1] for key in lines + ['selector table, nearest rows', 'eigh float32', 'series (1024 terms)']}
        out['per_kappa'][name] = med
        L += ['## %s: median error per κ; ratio of medians to all nine exact in brackets' % name, '',
              '| κ | rows | ' + ' | '.join(lines) + ' | selector, nearest rows | eigh float32 |', '|---|---|' + '---|' * (len(lines) + 2)]
        for k in ks:
            on = abs(math.log10(k) - round(math.log10(k))) < 1e-9
            L.append('| %.3g | %s | %s | %.1e | %.1e |' % (k, 'on' if on else 'between', ' | '.join(
                '%.1e (%.2f)' % (med[key][k], med[key][k] / med['all nine exact'][k]) for key in lines), med['selector table, nearest rows'][k], med['eigh float32'][k]))
        L.append('')
        if name == 'validation family':
            for ref in ('all nine exact', 'D exact'):
                out['rule'][ref] = {a: dict(max_ratio=max(med[a][k] / med[ref][k] for k in ks),
                                            gmean_ratio=float(np.exp(np.mean([math.log(med[a][k] / med[ref][k]) for k in ks])))) for a in arms}
    for a in arms + ['all nine exact', 'D exact', 'selector table, nearest rows']:
        v = [(d['err'][a], d['err']['series (1024 terms)']) for d in rows]
        out['reliability'][a] = dict(worst=max(x for x, _ in v), worse_than_series=sum(x > s for x, s in v), of=len(v))
    ok = [a for a in arms if out['rule']['all nine exact'][a]['max_ratio'] <= 1.2]
    pick = (min(ok, key=lambda a: (int(a[1:]), out['rule']['all nine exact'][a]['gmean_ratio'])) if ok else
            min(arms, key=lambda a: out['rule']['all nine exact'][a]['max_ratio']))
    out['chosen'] = dict(arm=pick, meets_rule=bool(ok), passing=ok)
    for k in KS:
        es = [(d['kappa'], d['estimate'][str(k)]) for d in rows]
        out['estimate'][k] = {'%.3g' % kap: dict(lmin_over_true_median=float(np.median([e['lmin_over_true'] for kk, e in es if kk == kap])),
                                                 lmin_over_true_max=float(np.max([e['lmin_over_true'] for kk, e in es if kk == kap])),
                                                 lmax_rel_err_max=float(np.max([abs(e['lmax'] - 1) for kk, e in es if kk == kap])))
                              for kap in sorted({d['kappa'] for d in rows})}
    te9 = e9['test']
    out['in_distribution'] = {a: {s: v / te9[s] for s, v in r['arms'][a]['test'].items()} for a in arms}
    out['in_distribution']['D exact'] = {s: v / te9[s] for s, v in r['exact_test'].items()}
    L += ['## Rule (validation family, ratio of medians per κ): max and geometric mean over κ', '',
          '| arm | max / all nine exact | gmean / all nine exact | max / D exact | worst error, 126 matrices | worse than the series |', '|---|---|---|---|---|---|']
    for a in arms:
        L.append('| %s | %.2f | %.2f | %.2f | %.2e | %d |' % (a, out['rule']['all nine exact'][a]['max_ratio'], out['rule']['all nine exact'][a]['gmean_ratio'],
                                                           out['rule']['D exact'][a]['max_ratio'], out['reliability'][a]['worst'], out['reliability'][a]['worse_than_series']))
    L += ['', 'Chosen: %s (%s).' % (pick, 'meets the 1.2 rule' if ok else 'no arm meets the 1.2 rule; the lowest maximum'), '',
          '## In distribution: test spectra, ratio of medians to all nine exact', '', '| arm | ' + ' | '.join(NAMES) + ' |', '|---|' + '---|' * 9]
    for a, v in out['in_distribution'].items():
        L.append('| %s | %s |' % (a, ' | '.join('%.2f' % v[s] for s in NAMES)))
    L += ['', '## Estimate accuracy (126 dataset matrices): λmin estimate / λmin, median (max) per κ; largest |λmax estimate − 1|', '',
          '| κ | ' + ' | '.join('k = %d' % k for k in KS) + ' |', '|---|' + '---|' * len(KS)]
    for kap in out['estimate'][KS[0]]:
        L.append('| %s | %s |' % (kap, ' | '.join('%.2f (%.1f); %.0e' % (out['estimate'][k][kap]['lmin_over_true_median'], out['estimate'][k][kap]['lmin_over_true_max'],
                                                                         out['estimate'][k][kap]['lmax_rel_err_max']) for k in KS)))
    open(os.path.join(OUT, 'step2_report.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(out, open(os.path.join(OUT, 'step2_summary.json'), 'w'), indent=1)
    print('\n'.join(L))


def rule2_unsafe(data, olk, W):
    tr = data['train']
    lkt = torch.log10(tr['kappa'].double())
    near = ((lkt[:, None] - olk[None]).abs() <= W) | ~torch.isfinite(olk)[None]
    rel = torch.nan_to_num(torch.exp(0.5 * tr['le']) / tr['lnorm'][:, None], nan=float('inf'))
    bad = ((rel > 1) & near).any(0)
    floor = torch.log(tr['n'].double() * PC.DELTA_F ** 2)[:, None]
    worse = (torch.clamp(torch.nan_to_num(tr['le'], nan=float('inf')), min=floor) > torch.clamp(tr['ser'][:, None], min=floor)) & near
    for s in range(9):
        ms = tr['sub'] == s
        cnt = near[ms].sum(0)
        bad |= (cnt >= 20) & (worse[ms].sum(0) > 0.01 * cnt)
    return bad


def feats(arm, P, xc):
    return inputs_E(P[0], P[2], P[3], P[4], xc) if arm == 'E' else inputs_L(P[0], P[1], P[2], P[3], P[4])


def dense_models(pool, specs):
    """specs: name -> (model, arm 'E' / 'L' / 'exact', k). Errors of each choice on the 126 dataset matrices."""
    out = []
    for M in dense_mats(ALL):
        A1, n = M['A1'], M['A1'].shape[0]
        tr, fro2 = torch.trace(A1.double()).cpu()[None], (A1.double() ** 2).sum().cpu()[None]
        nn = torch.full((1,), n, dtype=F64)
        V0 = torch.randn((1, n), generator=torch.Generator(device='cpu').manual_seed(SEEDS['dense']), dtype=F32).to(dev)
        e = {}
        for name, (m, arm, k, how) in specs.items():
            if arm == 'exact':
                j = int(choose(m, PC.features(torch.tensor(M['lam_n'] / 2.0)[None])[:, m['xcols']])[0])
                e[name] = dense_error(pool, j, M)
            else:
                P = tuple(t.cpu() for t in lanczos_res(lambda q: (A1 @ q.T).T, V0, k))
                P = (P[0], P[1], tr, fro2, nn, P[2], P[3])
                j = int(choose(m, feats(arm, P, m.get('xcols', list(range(3)))))[0])
                e[name] = dense_error(pool, j, M, lmax=float(scale_of(P, how, true=1.0)[0]), lmin=float(P[0][0, -1]))
        out.append(dict(family=M['family'], base=M['base'], kappa=M['kappa'], on_grid=M['on_grid'], err=e))
        del M['A1'], A1
    return out


def window(name, how):
    """Head's adjustment 2: the pick distance of the arm `name` (e.g. E50) against the true κ; rule 2 rerun if W must
    grow; evaluation with the λmax scaling `how`."""
    data = load_data()
    sets = RP.make_sets()
    s1 = json.load(open(os.path.join(OUT, 'step1.json')))
    xc = SUBSETS[s1['kept']]
    arm, k = name[0], int(name[1:])
    m = torch.load(os.path.join(OUT, 'step2_models.pt'), weights_only=False)[name]
    m['xcols'] = xc
    olk = own_lk(data)
    tr, va, te = data['train'], data['val'], data['test']
    P_va = probes_res(sets['val'], k, SEEDS['val'])
    j = choose(m, feats(arm, P_va, xc))
    d = (torch.log10(va['kappa'].double()) - olk[j]).abs()
    d = d[torch.isfinite(d)]
    q99 = float(torch.quantile(d, 0.99))
    res = dict(chosen=name, pick_distance=dict(median=float(d.median()), q99=q99, q999=float(torch.quantile(d, 0.999)), max=float(d.max())))
    print('chosen %s: pick distance against the true κ: median %.2f, 99%% %.2f, max %.2f' % (name, float(d.median()), q99, float(d.max())), flush=True)
    if q99 <= 0.5:
        res['rerun'] = False
    else:
        W = math.ceil(q99 * 10 - 1e-9) / 10
        safe = torch.nonzero(~rule2_unsafe(data, olk, W)).flatten()
        res.update(rerun=True, W=W, safe=len(safe), removed=len(olk) - len(safe))
        print('rule 2 with W = %.1f: %d safe of %d' % (W, len(safe), len(olk)), flush=True)
        P_tr = split_probes(sets['train'], k, SEEDS['train'], REPEATS)
        mW = fit_variants(torch.cat([feats(arm, P, xc) for P in P_tr]), regret(tr['L'], safe).repeat(REPEATS, 1), feats(arm, P_va, xc), regret(va['L'], safe), safe)
        mW['xcols'] = xc
        e9 = fit_variants(tr['x'], regret(tr['L'], safe), va['x'], regret(va['L'], safe), safe)
        e9['xcols'] = list(range(9))
        mW.update(arm=arm, k=k, scaling=how)
        torch.save(dict(chosen=mW, exact9=e9, safe=safe), os.path.join(OUT, 'window_models_%s_%s.pt' % (name, how)))
        P_te = probes_res(sets['test'], k, SEEDS['test'])
        old_e9 = torch.load(os.path.join(OUT, 'exact9_model.pt'), weights_only=False)
        for nm, mm in (('chosen, W = %.1f' % W, mW), ('chosen, W = 0.5', m)):
            e, _ = est_error(data['pool'], te['le'], te['lnorm'], sets['test'], choose(mm, feats(arm, P_te, xc)), scale_of(P_te, how))
            res.setdefault('test', {})[nm] = per_sub(te, e)
        for nm, mm in (('all nine exact, W = %.1f' % W, e9), ('all nine exact, W = 0.5', old_e9)):
            res['test'][nm] = per_sub(te, rel_of(te, choose(mm, te['x'])))
        rows = dense_models(data['pool'], {'chosen, W = %.1f' % W: (mW, arm, k, how), 'chosen, W = 0.5': (m, arm, k, how),
                                           'all nine exact, W = %.1f' % W: (e9, 'exact', 0, 'true')})
        ref = {}
        import csv
        for r in csv.DictReader(open(os.path.join(O.E.ROOT, 'job_summary', '2026-11-24', 'mainplot_12k.csv'))):
            ref.setdefault((r['set'], r['base'], '%.4g' % float(r['kappa'])), {})[r['method']] = float(r['error'])
        for r in rows:
            r['err'].update(ref.get((r['family'], r['base'], '%.4g' % r['kappa']), {}))
        res['dense'] = rows
        for nm in ('chosen, W = %.1f' % W, 'chosen, W = 0.5', 'all nine exact, W = %.1f' % W):
            v = [(r['err'][nm], r['err']['series (1024 terms)']) for r in rows]
            res.setdefault('reliability', {})[nm] = dict(worst=max(x for x, _ in v), worse_than_series=sum(x > s for x, s in v))
            for fams, lab in ((('validation family',), 'validation family'), (('T94', 'held-out'), 'T94 + held-out')):
                res.setdefault('per_kappa', {}).setdefault(lab, {})[nm] = per_kappa(rows, nm, fams)[1]
    res['scaling'] = how
    json.dump(res, open(os.path.join(OUT, 'window_%s_%s.json' % (name, how)), 'w'), indent=1)
    print(json.dumps({a: b for a, b in res.items() if a != 'dense'}, indent=1, ensure_ascii=False))


SCALINGS = ('true', 'residual', 'beta')     # λmax, θ1 + β_k |u_k1|, θ1 + β_k


def probes_res(blocks, k, seed):
    """As split_probes (one start vector, same draws), with the top residual and β_k: (θ, w, tr, ‖·‖F², n, res, β_k)."""
    th, wt, tr, fr, nn, rs, bk = [], [], [], [], [], [], []
    for bi, b in enumerate(blocks):
        g = torch.Generator(device='cpu').manual_seed(seed + 31 * bi)
        lam = b['lam']
        B = max(32, 2 ** 18 // lam.shape[1])
        for i in range(0, lam.shape[0], B):
            l = lam[i:i + B].to(dev, F32)
            t, w, r, be = lanczos_res(lambda q: l * q, torch.randn(l.shape, generator=g, dtype=F32).to(dev), k)
            th.append(t.cpu()), wt.append(w.cpu()), rs.append(r.cpu()), bk.append(be.cpu())
        lam64 = lam.double()
        tr.append(lam64.sum(1)), fr.append((lam64 ** 2).sum(1)), nn.append(torch.full((len(lam),), lam.shape[1], dtype=F64))
    return tuple(torch.cat(x) for x in (th, wt, tr, fr, nn, rs, bk))


def scale_of(P, how, true=0.5):
    if how == 'true':
        return torch.full_like(P[0][:, 0], true)
    return P[0][:, 0] + (P[5] if how == 'residual' else P[6])


def scalings():
    """Every arm and k under three rescalings of the input: true λmax, θ1 + residual, θ1 + β_k. Same trained models."""
    data = load_data()
    sets = RP.make_sets()
    s1 = json.load(open(os.path.join(OUT, 'step1.json')))
    xc = SUBSETS[s1['kept']]
    models = torch.load(os.path.join(OUT, 'step2_models.pt'), weights_only=False)
    va, te, pool = data['val'], data['test'], data['pool']
    res = dict(val={}, test={})
    for k in KS:
        for split, sp in (('val', va), ('test', te)):
            P = probes_res(sets[split], k, SEEDS[split])
            res[split].setdefault('lambda_max', {})[k] = dict(
                theta1_below=float((P[0][:, 0] < 0.5 * (1 - 1e-6)).double().mean()),
                residual_below=float((scale_of(P, 'residual') < 0.5 * (1 - 1e-6)).double().mean()),
                beta_overestimate_median=float((scale_of(P, 'beta') / 0.5 - 1).median()))
            for arm in ('E', 'L'):
                j = choose(models['%s%d' % (arm, k)], feats(arm, P, xc))
                for how in SCALINGS:
                    e, _ = est_error(pool, sp['le'], sp['lnorm'], sets[split], j, scale_of(P, how))
                    res[split]['%s%d|%s' % (arm, k, how)] = dict(per_sub=per_sub(sp, e), q99=float(torch.quantile(e[torch.isfinite(e)], 0.99)),
                                                                 above_1=int((~(e <= 1)).sum()))
        print('k = %d: spectra done' % k, flush=True)
    rows = []
    for M in dense_mats(ALL):
        A1, n = M['A1'], M['A1'].shape[0]
        tr, fro2 = torch.trace(A1.double()).cpu()[None], (A1.double() ** 2).sum().cpu()[None]
        nn = torch.full((1,), n, dtype=F64)
        V0 = torch.randn((1, n), generator=torch.Generator(device='cpu').manual_seed(SEEDS['dense']), dtype=F32).to(dev)
        cache, e, est = {}, {}, {}
        for k in KS:
            th, wt, r, be = (t.cpu() for t in lanczos_res(lambda q: (A1 @ q.T).T, V0, k))
            P = (th, wt, tr, fro2, nn, r, be)
            est[k] = dict(theta1=float(th[0, 0]), residual=float(r[0]), beta=float(be[0]), lmin_over_true=float(th[0, -1] / M['lam_n'][-1]))
            for arm in ('E', 'L'):
                j = int(choose(models['%s%d' % (arm, k)], feats(arm, P, xc))[0])
                for how in SCALINGS:
                    s = float(scale_of(P, how, true=1.0)[0])
                    key = (j, round(s, 9), float(th[0, -1]))
                    if key not in cache:
                        cache[key] = dense_error(pool, j, M, lmax=s, lmin=float(th[0, -1]))
                    e['%s%d|%s' % (arm, k, how)] = cache[key]
        rows.append(dict(family=M['family'], base=M['base'], kappa=M['kappa'], on_grid=M['on_grid'], err=e, estimate=est))
        del M['A1'], A1
    res['dense'] = rows
    json.dump(res, open(os.path.join(OUT, 'step2_scalings.json'), 'w'), indent=1)
    print('dense done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['subsets', 'safety', 'safety2', 'estimate', 'exact9', 'report2', 'window', 'scalings'])
    ap.add_argument('--arm', default='E50')
    ap.add_argument('--scaling', default='residual', choices=SCALINGS)
    a = ap.parse_args()
    if a.stage == 'window':
        return window(a.arm, a.scaling)
    {'subsets': subsets, 'safety': safety, 'safety2': safety2, 'estimate': estimate, 'exact9': exact9, 'report2': report2,
     'scalings': scalings}[a.stage]()


if __name__ == '__main__':
    main()
