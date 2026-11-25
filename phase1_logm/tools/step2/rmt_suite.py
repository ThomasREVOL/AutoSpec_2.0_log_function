#!/usr/bin/env python
"""Random-matrix training suite (design: phase1_logm/results/step2_rmt.md, "Item 1"). Six families with parameters; κ
set by a ridge shift when the spectrum's own κ allows it, otherwise by a power of the normalized spectrum; λmax = 0.5.

    sample(family, N, seed, lk=(2, 6))  -> (lam (N, n) float64 descending, kappa (N,), params list)
    python phase1_logm/tools/step2/rmt_suite.py      # item 1's plots and coverage check
Writes job_summary/2026-11-25/rmt_suite/ (spectra.png, inputs.png, coverage.json, coverage.md).
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N_DIM = 1000
FAMILIES = ['Marchenko-Pastur bulk', 'spiked', 'heavy-tailed (HTMP)', 'low rank plus noise', 'clustered', 'polynomial decay']


def _mp(n, gamma, rng, nu=None):
    m = int(round(n / gamma))
    X = rng.standard_normal((m, n)) if nu is None else rng.standard_t(nu, (m, n))
    return np.clip(np.linalg.eigvalsh(X.T @ X / m)[::-1], 0, None)


def raw(family, n, rng):
    """A spectrum of the family, descending, unnormalized, and its parameters."""
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))  # noqa: E731
    if family == 'Marchenko-Pastur bulk':
        g = float(rng.uniform(0.3, 0.999))
        return _mp(n, g, rng), dict(gamma=g)
    if family == 'spiked':
        g = float(rng.uniform(0.3, 0.95))
        lam = _mp(n, g, rng)
        k = int(round(lu(1, 10)))
        edge = (1 + math.sqrt(g)) ** 2
        s = np.array([lu(1, 100) for _ in range(k)])
        lam[:k] = np.sort(edge * (1 + s))[::-1]
        return np.sort(lam)[::-1], dict(gamma=g, spikes=k, strengths=s.tolist())
    if family == 'heavy-tailed (HTMP)':
        nu, g = float(rng.uniform(2.1, 10)), float(rng.uniform(0.3, 0.95))
        return _mp(n, g, rng, nu), dict(tail_index=nu, gamma=g)
    if family == 'low rank plus noise':
        r = int(round(lu(5, 50)))
        g, eta = float(rng.uniform(0.3, 0.95)), lu(1e-6, 1e-3)
        sig = np.sort(np.exp(rng.uniform(np.log(1e-2), 0, r)))[::-1]
        bulk = _mp(n, g, rng)
        noise = eta * bulk[:n - r] / bulk[0]
        return np.sort(np.concatenate([sig, noise]))[::-1], dict(rank=r, gamma=g, noise=eta)
    if family == 'clustered':
        c = int(rng.integers(2, 7))
        centres = 10 ** rng.uniform(-4, 0, c)
        widths = np.array([lu(1e-3, 5e-2) for _ in range(c)])
        sizes = rng.multinomial(n, rng.dirichlet(np.ones(c)))
        lam = np.concatenate([ce * np.exp(w * rng.standard_normal(s)) for ce, w, s in zip(centres, widths, sizes)])
        return np.sort(lam)[::-1], dict(clusters=c, centres=centres.tolist(), widths=widths.tolist())
    if family == 'polynomial decay':
        p = float(rng.uniform(0.5, 3))
        return np.arange(1, n + 1, dtype=float) ** (-p), dict(power=p)
    raise ValueError(family)


def to_kappa(lam, kappa):
    """Ridge shift if the spectrum's own κ is at least the target, else a power of the normalized spectrum; λmax 0.5."""
    lam = np.clip(lam / lam[0], 1e-300, None)
    k0 = lam[0] / lam[-1]
    if k0 >= kappa:
        r = (lam[0] - kappa * lam[-1]) / (kappa - 1)
        out, way = lam + r, 'ridge'
    else:
        out, way = lam ** (math.log(kappa) / math.log(k0)), 'power'
    return 0.5 * out / out[0], way


def sample(family, N, seed, lk=(2.0, 6.0), n=N_DIM, kappa=None):
    rng = np.random.default_rng(seed)
    lams, kaps, params = [], [], []
    for i in range(N):
        lam, p = raw(family, n, rng)
        k = kappa if kappa is not None else 10 ** rng.uniform(*lk)
        l, way = to_kappa(lam, k)
        p.update(way=way, kappa=k)
        lams.append(l)
        kaps.append(k)
        params.append(p)
    return torch.tensor(np.stack(lams)), np.array(kaps), params


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import offgrid_check as OG
    import pool_classifier as PC
    import realistic_table as RTB
    I = OG.I
    out = os.path.join(OG.O.E.ROOT, 'job_summary', '2026-11-25', 'rmt_suite')
    os.makedirs(out, exist_ok=True)
    grid = np.linspace(0, 1, 200)
    curve = lambda s: np.interp(grid, np.linspace(0, 1, len(s)), np.asarray(s) / s[0])  # noqa: E731
    # dataset matrices and the two current generators at a given κ
    ds = {}
    for fam, b, path in OG.families():
        Cm = np.load(path)
        w = np.clip(np.linalg.eigvalsh((Cm + Cm.T) / 2), 0, None)
        for kap in [10 ** (k + d) for k in OG.DECADES for d in OG.OFFSETS]:
            lam_r = (w.max() - kap * w.min()) / (kap - 1)
            if lam_r > 0:
                ds[(b, kap)] = np.sort((w + lam_r) / (w.max() + lam_r))[::-1] / 2
    torch.manual_seed(5)
    gen_base = I.shape_pool(400, 5)[:200].double()
    iso_base = RTB.real_base(200, 6)
    COL = dict(zip(FAMILIES, ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#e87ba4', '#eda100']))
    raws = {f: [raw(f, N_DIM, np.random.default_rng(1000 + j)) for j in range(150)] for f in FAMILIES}
    print('raw spectra drawn', flush=True)
    fig, ax = plt.subplots(2, 6, figsize=(24, 8), constrained_layout=True, sharey='row')
    for row, kap in enumerate([1e3, 1e5]):
        dsc = np.array([curve(v) for (b, k), v in ds.items() if abs(k / kap - 1) < 1e-6])
        gen = np.array([curve(I.set_kappa(p, kap).numpy()) for p in gen_base])
        iso = np.array([curve(I.set_kappa(p, kap).numpy()) for p in iso_base])
        for j, f in enumerate(FAMILIES):
            a = ax[row, j]
            C = np.array([curve(to_kappa(l, kap)[0]) for l, _ in raws[f]])
            a.fill_between(grid, np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0), color=COL[f], alpha=0.2, lw=0)
            a.plot(grid, np.median(C, 0), color=COL[f], lw=2.2, label=f)
            a.fill_between(grid, np.quantile(dsc, 0.1, 0), np.quantile(dsc, 0.9, 0), color='#555555', alpha=0.12, lw=0)
            a.plot(grid, np.median(dsc, 0), color='#222222', lw=1.8, label='dataset matrices (%d)' % len(dsc))
            a.plot(grid, np.median(gen, 0), '--', color='#2a78d6' if f != FAMILIES[0] else '#888888', lw=1, label='original-generator spectra')
            a.plot(grid, np.median(iso, 0), ':', color='#e34948', lw=1.4, label='isolated-top spectra')
            a.set_yscale('log')
            a.set_title('%s, κ = %.0e' % (f, kap), fontsize=10)
            a.grid(alpha=0.25, lw=0.5)
            if row == 1:
                a.set_xlabel('fraction of the spectrum (i / n)')
            if j == 0:
                a.set_ylabel('λ_i / λmax (median, 10 to 90%)')
            a.legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('Random-matrix suite: normalized spectra per family against the dataset matrices and the current generators', fontsize=13)
    fig.savefig(os.path.join(out, 'spectra.png'), dpi=110)
    # the nine classifier inputs, κ log-uniform in [1e2, 1e6]
    rng = np.random.default_rng(77)
    feats, meta = {}, {}
    for f in FAMILIES:
        tk = [to_kappa(l, 10 ** rng.uniform(2, 6)) for l, _ in raws[f]]
        feats[f] = PC.features(torch.tensor(np.stack([t[0] for t in tk]))).numpy()
        meta[f] = [dict(p, way=t[1]) for (_, p), t in zip(raws[f], tk)]
    lk_g = rng.uniform(2, 6, 200)
    feats['original-generator spectra'] = PC.features(torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(gen_base, lk_g)]) * 0.5).numpy()
    feats['isolated-top spectra'] = PC.features(torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(iso_base, lk_g)]) * 0.5).numpy()
    dsf = np.concatenate([PC.features(torch.tensor(v.copy())[None]).numpy() for v in ds.values()])
    names = ['log10 κ', 'φ1 (trace)', 'φ2 (Frobenius)', 'ln λ2/λ1', 'ln λ3/λ1', 'ln λ4/λ1', 'ln λ5/λ1', 'ln λ(n−1)/λn', 'ln λ(n−4)/λn']
    groups = list(feats)
    fig, ax = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
    for i, a in enumerate(ax.flat):
        a.boxplot([feats[g][:, i] for g in groups], showfliers=False, widths=0.6)
        a.scatter(np.full(len(dsf), len(groups) + 1) + np.random.default_rng(i).uniform(-0.2, 0.2, len(dsf)), dsf[:, i], s=10, color='#222222', alpha=0.6)
        a.set_xticks(range(1, len(groups) + 2))
        a.set_xticklabels([g.replace(' plus ', ' + ').replace(' spectra', '') for g in groups] + ['dataset matrices'], rotation=35, ha='right', fontsize=8)
        a.set_title(names[i])
        a.grid(alpha=0.25, lw=0.5, axis='y')
    fig.suptitle('The classifier\'s nine inputs: random-matrix families and current generators (boxes, 5 to 95% whiskers off) against the dataset matrices (dots)', fontsize=12)
    fig.savefig(os.path.join(out, 'inputs.png'), dpi=110)
    # coverage: nearest neighbour in the standardized inputs
    allf = np.concatenate([feats[g] for g in groups])
    mu, sd = allf.mean(0), allf.std(0) + 1e-9
    z = {g: (feats[g] - mu) / sd for g in groups}
    zd = (dsf - mu) / sd
    np.savez(os.path.join(out, 'features.npz'), dataset=dsf, **{g: feats[g] for g in groups})
    cov = {}
    KEY = dict(zip(FAMILIES, ['gamma', 'spikes', 'tail_index', 'rank', 'clusters', 'power']))
    for g in groups:
        D = np.linalg.norm(z[g][:, None] - z[g][None], axis=2)
        np.fill_diagonal(D, np.inf)
        thr = float(np.quantile(D.min(1), 0.95))
        Dd = np.linalg.norm(zd[:, None] - z[g][None], axis=2)
        dmin, idx = Dd.min(1), Dd.argmin(1)
        cov[g] = dict(threshold=thr, covered=float((dmin <= thr).mean()), median_ratio=float(np.median(dmin / thr)), median_distance=float(np.median(dmin)))
        if g in meta:
            nn, k = [meta[g][i] for i in idx], KEY[g]
            cov[g].update(nearest_ridge_share=float(np.mean([m['way'] == 'ridge' for m in nn])), key=k,
                          key_nearest=float(np.median([m[k] for m in nn])), key_all=float(np.median([m[k] for m in meta[g]])))
    keys = list(ds)
    anyc = np.zeros(len(keys), bool)
    for g in FAMILIES:
        D = np.linalg.norm(zd[:, None] - z[g][None], axis=2).min(1)
        anyc |= D <= cov[g]['threshold']
    cov['any random-matrix family'] = dict(covered=float(anyc.mean()), not_covered=['%s κ %.3g' % k for k, c in zip(keys, anyc) if not c])
    ways = {f: float(np.mean([to_kappa(l, 1e3)[1] == 'ridge' for l, _ in raws[f]])) for f in FAMILIES}
    json.dump(dict(coverage=cov, ridge_share_at_1e3=ways), open(os.path.join(out, 'coverage.json'), 'w'), indent=1)
    L = ['# Random-matrix suite: coverage of the dataset matrices in the nine inputs', '',
         'Nearest neighbour in the standardized inputs; covered = within the family\'s own 95th-percentile nearest-neighbour distance.', '',
         '| family | dataset matrices covered | median distance (threshold) | ridge share at κ = 1e3 | nearest built by ridge | key parameter: nearest (all) |',
         '|---|---|---|---|---|---|']
    for g in groups:
        c = cov[g]
        L.append('| %s | %.0f%% | %.2f (%.2f) | %s | %s | %s |' % (
            g, 100 * c['covered'], c['median_distance'], c['threshold'], '%.0f%%' % (100 * ways[g]) if g in ways else '',
            '%.0f%%' % (100 * c['nearest_ridge_share']) if g in ways else '', '%s %.3g (%.3g)' % (c['key'], c['key_nearest'], c['key_all']) if g in ways else ''))
    L += ['', 'Covered by at least one random-matrix family: %.0f%%; not covered: %s' % (100 * cov['any random-matrix family']['covered'], ', '.join(cov['any random-matrix family']['not_covered']) or 'none')]
    open(os.path.join(out, 'coverage.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


# ---------------------------------------------------------------------------------------------------------------------
# Version 2 (head, 24 November evening; design in step2_rmt.md, "Item 2"): κ reached through the family's own parameter,
# the ridge only lowers it, the power map is a labelled fallback; n drawn from NS; HTMP split at ν = 4.
#     python phase1_logm/tools/step2/rmt_suite.py --v2     # fallback counts, inputs, coverage (validation family only)
SUBS = ['Marchenko-Pastur', 'spiked', 'HTMP, ν < 4', 'HTMP, ν ≥ 4', 'low rank plus noise', 'clustered', 'polynomial decay']
NS = [500, 1000, 2000, 3000]
TRIES = 8
NU_SPLIT, NU_RANGE = 4.0, (1.5, 10.0)


def laguerre(n, m, rng):
    """Eigenvalues of XᵀX / m, X an m × n Gaussian matrix (m ≥ n), exact in distribution: Dumitriu and Edelman's
    bidiagonal model (β = 1), B lower bidiagonal with diagonal χ_m, ..., χ_(m−n+1) and subdiagonal χ_(n−1), ..., χ_1."""
    from scipy.linalg import eigvalsh_tridiagonal
    d = np.sqrt(rng.chisquare(m - np.arange(n)))
    s = np.sqrt(rng.chisquare(n - 1 - np.arange(n - 1)))
    lam = eigvalsh_tridiagonal(d ** 2 + np.concatenate([[0.0], s ** 2]), d[:-1] * s)
    return np.clip(lam[::-1], 0, None) / m


def _draw_m(n, kappa, rng, m_hi=None):
    """m = n / γ with γ in [max(0.3, γ_κ), 1), γ_κ = ((√κ − 1) / (√κ + 1))² (the limiting κ of the bulk is then ≥ κ);
    a retry draws m in [n, previous m], closer to square."""
    kappa = max(kappa, 1.0 + 1e-9)
    gk = ((math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)) ** 2
    hi = int(n / max(0.3, gk)) if m_hi is None else m_hi
    return int(rng.integers(n, max(n, hi) + 1))


def raw2(sub, n, kappa, rng):
    """A spectrum of the subfamily whose own κ is at least `kappa` when its parameter allows it (descending, unnormalized),
    and its parameters; after TRIES failed draws the last one is returned with fallback = 'power'."""
    lu = lambda a, b, k=None: np.exp(rng.uniform(np.log(a), np.log(b), k))  # noqa: E731
    if sub == 'polynomial decay':
        p = float(rng.uniform(0.5, 4.0))
        pe = max(p, math.log(kappa) / math.log(n))                        # a steeper decay is the family's own way up
        return np.arange(1, n + 1.0) ** -pe, dict(power=pe, power_drawn=p)
    if sub == 'low rank plus noise':
        r = int(round(float(lu(1, 100))))
        sig = np.sort(lu(1e-4, 1.0, r))[::-1]
        bulk = laguerre(n - r, int(rng.integers(n - r, int((n - r) / 0.3) + 1)), rng)
        eta = float(lu(1e-8, 1e-2))
        ee = min(eta, bulk[0] / bulk[-1] / kappa)                          # a lower noise floor is the family's own way up
        return np.sort(np.concatenate([sig / sig[0], ee * bulk / bulk[0]]))[::-1], dict(rank=r, noise=ee, noise_drawn=eta)
    m_hi = None
    for _ in range(TRIES):
        m = None
        if sub in ('Marchenko-Pastur', 'spiked'):
            if sub == 'spiked':
                k = int(round(float(lu(1, 20))))
                s = np.sort(lu(0.1, 1000.0, k))[::-1]
            m = _draw_m(n, kappa / (1 + s[0]) if sub == 'spiked' else kappa, rng, m_hi)
            lam = laguerre(n, m, rng)
            p = dict(gamma=n / m)
            if sub == 'spiked':
                lam[:k] = (1 + math.sqrt(n / m)) ** 2 * (1 + s)
                lam = np.sort(lam)[::-1]
                p.update(spikes=k, strength_max=float(s[0]))
        elif sub.startswith('HTMP'):
            nu = float(lu(NU_RANGE[0], NU_SPLIT) if '<' in sub else lu(NU_SPLIT, NU_RANGE[1]))
            m = _draw_m(n, kappa, rng, m_hi)
            X = rng.standard_t(nu, (m, n))
            lam = np.clip(np.linalg.eigvalsh(X.T @ X / m), 0, None)[::-1]
            p = dict(tail_index=nu, gamma=n / m)
        elif sub == 'clustered':
            c = int(rng.integers(2, 9))
            kown = float(lu(kappa, 100 * kappa))                              # the bottom cluster's position sets κ
            centres = np.concatenate([[1.0, 1 / kown], np.exp(rng.uniform(-math.log(kown), 0, c - 2))])
            widths = lu(1e-3, 0.1, c)
            sizes = 1 + rng.multinomial(n - c, rng.dirichlet(np.ones(c)))
            lam = np.sort(np.concatenate([ce * np.exp(w * rng.standard_normal(z)) for ce, w, z in zip(centres, widths, sizes)]))[::-1]
            p = dict(clusters=c, kappa_own=kown)
        else:
            raise ValueError(sub)
        if lam[0] >= kappa * lam[-1]:
            return lam, p
        m_hi = m
    return lam, dict(p, fallback='power')


def to_kappa2(lam, kappa):
    """Ridge (λ + r, r ≥ 0) when the spectrum's own κ is at least the target; otherwise the power map, labelled."""
    lam = np.clip(lam / lam[0], 1e-300, None)
    if lam[-1] * kappa <= 1 + 1e-9:                     # own κ set exactly by the parameter lands within rounding of 1
        out, way = lam + max(0.0, 1 - kappa * lam[-1]) / (kappa - 1), 'ridge'
    else:
        out, way = lam ** (math.log(kappa) / math.log(1 / lam[-1])), 'power (fallback)'
    return 0.5 * out / out[0], way


def draw2(sub, N, seed, lk=(2.0, 6.0), n=None, kappa=None):
    """N spectra: [(λ descending with λmax 0.5, κ, parameters with n and the way κ was set)]."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N):
        nn = n or int(rng.choice(NS))
        k = kappa if kappa is not None else float(10 ** rng.uniform(*lk))
        lam, p = raw2(sub, nn, k, rng)
        l, way = to_kappa2(lam, k)
        out.append((l, k, dict(p, n=nn, way=way)))
    return out


def feats_of(d, PC):
    """The nine inputs for a draw2 list (grouped by n internally, returned in the list's order)."""
    out = np.zeros((len(d), 9))
    for n in sorted({p['n'] for _, _, p in d}):
        idx = [i for i, (_, _, p) in enumerate(d) if p['n'] == n]
        out[idx] = PC.features(torch.tensor(np.stack([d[i][0] for i in idx]))).numpy()
    return out


def main2():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import offgrid_check as OG
    import pool_classifier as PC
    import realistic_table as RTB
    I = OG.I
    out = os.path.join(OG.O.E.ROOT, 'job_summary', '2026-11-25', 'rmt_suite_v2')
    os.makedirs(out, exist_ok=True)
    grid = np.linspace(0, 1, 200)
    curve = lambda s: np.interp(grid, np.linspace(0, 1, len(s)), np.asarray(s) / s[0])  # noqa: E731
    val = {}                       # validation family only: T94 and held-out are the final test (head, 24 November)
    for fam, b, path in OG.families():
        if fam != 'validation family':
            continue
        Cm = np.load(path)
        w = np.clip(np.linalg.eigvalsh((Cm + Cm.T) / 2), 0, None)
        for kap in [10 ** (k + d) for k in OG.DECADES for d in OG.OFFSETS]:
            r = (w.max() - kap * w.min()) / (kap - 1)
            if r > 0:
                val[(b, kap)] = np.sort((w + r) / (w.max() + r))[::-1] / 2
    torch.manual_seed(5)
    gen_base = I.shape_pool(400, 5)[:200].double()
    iso_base = RTB.real_base(200, 6)
    COL = dict(zip(SUBS, ['#2a78d6', '#eb6834', '#1baf7a', '#008300', '#6250d6', '#e87ba4', '#eda100']))
    fig, ax = plt.subplots(2, 7, figsize=(28, 8), constrained_layout=True, sharey='row')
    for row, kap in enumerate([1e3, 1e5]):
        vc = [(b, curve(v)) for (b, k), v in val.items() if abs(k / kap - 1) < 1e-6]
        gen = np.array([curve(I.set_kappa(p, kap).numpy()) for p in gen_base])
        iso = np.array([curve(I.set_kappa(p, kap).numpy()) for p in iso_base])
        for j, f in enumerate(SUBS):
            a = ax[row, j]
            d = draw2(f, 120, 900 + 10 * j + row, n=1000, kappa=kap)
            C = np.array([curve(l) for l, _, _ in d])
            a.fill_between(grid, np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0), color=COL[f], alpha=0.2, lw=0)
            a.plot(grid, np.median(C, 0), color=COL[f], lw=2.2, label='%s (power fallback %d of %d)' % (f, sum(p['way'] != 'ridge' for _, _, p in d), len(d)))
            for i, (b, v) in enumerate(vc):
                a.plot(grid, v, color='#222222', lw=1.1, ls=['-', '-.', (0, (1, 1))][i % 3], label='validation family: %s' % b)
            a.plot(grid, np.median(gen, 0), '--', color='#888888', lw=1, label='original-generator spectra (median)')
            a.plot(grid, np.median(iso, 0), ':', color='#e34948', lw=1.4, label='isolated-top spectra (median)')
            a.set_yscale('log')
            a.set_title('%s, κ = %.0e, n = 1000' % (f, kap), fontsize=10)
            a.grid(alpha=0.25, lw=0.5)
            if row == 1:
                a.set_xlabel('fraction of the spectrum (i / n)')
            if j == 0:
                a.set_ylabel('λ_i / λmax (median, 10 to 90%)')
            a.legend(fontsize=6.5, frameon=False, loc='lower left')
    fig.suptitle('Random-matrix suite, version 2 (κ from each family\'s own parameter; ridge only to lower it): normalized spectra against the validation family and the current generators', fontsize=13)
    fig.savefig(os.path.join(out, 'spectra.png'), dpi=110)
    print('spectra plotted', flush=True)
    feats, draws = {}, {}
    for j, f in enumerate(SUBS):
        draws[f] = draw2(f, 240, 700 + j)
        feats[f] = feats_of(draws[f], PC)
        print(f, 'drawn', flush=True)
    lk_g = np.random.default_rng(77).uniform(2, 6, 200)
    feats['original-generator spectra'] = PC.features(torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(gen_base, lk_g)]) * 0.5).numpy()
    feats['isolated-top spectra'] = PC.features(torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(iso_base, lk_g)]) * 0.5).numpy()
    vf = np.concatenate([PC.features(torch.tensor(v.copy())[None]).numpy() for v in val.values()])
    names = ['log10 κ', 'φ1 (trace)', 'φ2 (Frobenius)', 'ln λ2/λ1', 'ln λ3/λ1', 'ln λ4/λ1', 'ln λ5/λ1', 'ln λ(n−1)/λn', 'ln λ(n−4)/λn']
    groups = list(feats)
    fig, ax = plt.subplots(3, 3, figsize=(19, 12), constrained_layout=True)
    for i, a in enumerate(ax.flat):
        a.boxplot([feats[g][:, i] for g in groups], showfliers=False, widths=0.6, whis=(1, 99))
        a.scatter(np.full(len(vf), len(groups) + 1) + np.random.default_rng(i).uniform(-0.2, 0.2, len(vf)), vf[:, i], s=12, color='#222222', alpha=0.7)
        a.set_xticks(range(1, len(groups) + 2))
        a.set_xticklabels([g.replace(' plus ', ' + ').replace(' spectra', '') for g in groups] + ['validation family'], rotation=35, ha='right', fontsize=8)
        a.set_title(names[i])
        a.grid(alpha=0.25, lw=0.5, axis='y')
    fig.suptitle('The classifier\'s nine inputs, suite version 2 (n in %s; boxes 25 to 75%%, whiskers 1 to 99%%) against the validation family (dots)' % NS, fontsize=12)
    fig.savefig(os.path.join(out, 'inputs.png'), dpi=110)
    allf = np.concatenate([feats[g] for g in groups])
    mu, sd = allf.mean(0), allf.std(0) + 1e-9
    zd = (vf - mu) / sd
    L = ['# Random-matrix suite, version 2: power-map fallback and coverage of the validation family', '',
         'Tool `rmt_suite.py --v2`. 240 spectra per subfamily, κ log-uniform in [1e2, 1e6], n in %s. Distances: nearest neighbour in the nine '
         'inputs standardized over all groups; the validation family only (%d matrices × κ).' % (NS, len(vf)), '',
         '| group | power fallback, all | κ 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | 1e5 to 1e6 | validation family: median distance | φ1 range (1 to 99%) | ln λ2/λ1 1st percentile |',
         '|---|---|---|---|---|---|---|---|---|']
    res = {}
    for g in groups:
        z = (feats[g] - mu) / sd
        dmin = np.linalg.norm(zd[:, None] - z[None], axis=2).min(1)
        row = dict(median_distance=float(np.median(dmin)), phi1=(float(np.quantile(feats[g][:, 1], 0.01)), float(np.quantile(feats[g][:, 1], 0.99))),
                   top=float(np.quantile(feats[g][:, 3], 0.01)))
        fb = ['', '', '', '', '']
        if g in draws:
            lk = np.log10([k for _, k, _ in draws[g]])
            isf = np.array([p['way'] != 'ridge' for _, _, p in draws[g]])
            row['fallback'] = float(isf.mean())
            fb = ['%d of %d' % (isf.sum(), len(isf))] + ['%d of %d' % (isf[(lk >= a) & (lk < a + 1)].sum(), ((lk >= a) & (lk < a + 1)).sum()) for a in (2, 3, 4, 5)]
        res[g] = row
        L.append('| %s | %s | %.2f | %.3f to %.3f | %.2f |' % (g, ' | '.join(fb), row['median_distance'], *row['phi1'], row['top']))
    L += ['', 'Validation family: φ1 %.3f to %.3f, ln λ2/λ1 down to %.2f.' % (vf[:, 1].min(), vf[:, 1].max(), vf[:, 3].min())]
    json.dump(res, open(os.path.join(out, 'coverage.json'), 'w'), indent=1)
    open(os.path.join(out, 'coverage.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main2() if '--v2' in sys.argv else main()
