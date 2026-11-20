#!/usr/bin/env python
"""Plan B: a feature-conditional table (head's design, 17 November late night; phase1_logm/results/step2_plan_b.md,
"Feature-conditional table", where the design and the hypotheses were written before any fit). Does a feature of the
spectrum's shape carry information that one coefficient set per group of similar spectra can use, as kappa did for the
table?

  - kappa = 1e2, 1e3, 1e4 (lambda_max 0.5). Features, each separately: phi1 = -log(mean(lambda / lambda_max)) / ln kappa;
    iso = theta5 / theta1, the 5th and 1st Ritz values of a 16-step Lanczos (full reorthogonalization) from a Gaussian
    start (torch seed 777); on a dense matrix the same Lanczos on the matrix.
  - Bins: quartile edges per kappa and feature from 2,048 mix spectra (oracle_interval.shape_pool seed 51; half
    generator, half realistic shapes); cells: 128 at random (numpy seed 55) within each bin of another 2,048 (seed 52), so
    a cell's generator / realistic composition follows the mix in that bin.
  - Fits from the chosen table's row at that kappa: Adam 600 steps, lr 3e-3, cosine (coeff_table.adam_groups), then
    batched L-BFGS 250 iterations (coeff_table.lbfgs_batched), float64, mean log squared relative error.
      2D       one set per cell (128 spectra; 24 cells)
      1D-512   per kappa and feature, the union of its 4 cells
      1D-128   per kappa, 2 disjoint draws of 128 at random (numpy seed 54) from the union of that kappa's 8 cells
  - Evaluation: (a) 512 mix spectra per kappa (seed 53), generator half and realistic half separately, float32 recurrence
    at the eigenvalues; per-spectrum oracle (from the table; Adam 500 lr 1e-3, batched L-BFGS 500, as stage3_scales.py)
    on a 64-per-kappa subset (its first 32 generator and first 32 realistic spectra) for the share of the oracle's gain;
    (b) the validation family's matrices at those kappa (valfam_dense), dense float32, and the eigenvalue-level share with
    the transfer diagnostic's oracles (stage3_transfer.json); (c) T94 and held-out at those kappa, for the record only.
    A spectrum or matrix gets its cell by its own feature value (beyond the end edges: the end bin); a value outside the
    range of its bin's fit spectra is flagged.
  - 1D-128's error is the geometric mean of its two draws' (its spread reported separately).

    python phase1_logm/tools/step2/feature_table.py [--smoke]
Writes job_summary/2026-11-17/feature_table/ (fits.pt, results.json, feature_table.md).
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import heldout_dense as HD  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import oracle_interval as I  # noqa: E402
import realistic_dense as RD  # noqa: E402
import valfam_dense as VF  # noqa: E402
from model.logm_stage3 import moment_features  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-17', 'feature_table_smoke' if '--smoke' in sys.argv else 'feature_table')
KS = [1e2, 1e3, 1e4]
FEATS = ['phi1', 'iso']
N_EDGE, N_POOL, N_HELD, N_CELL, N_OR = 2048, 2048, 512, 128, 32
K_LANCZOS, LANCZOS_SEED = 16, 777
ADAM_STEPS, LBFGS_ITERS, OR_ADAM, OR_LBFGS = 600, 250, 500, 500
SMOKE = '--smoke' in sys.argv
if SMOKE:       # the pipeline end to end on small sizes, into feature_table_smoke/
    N_EDGE, N_POOL, N_HELD, N_CELL, N_OR = 256, 512, 64, 16, 4
    ADAM_STEPS, LBFGS_ITERS, OR_ADAM, OR_LBFGS = 5, 3, 5, 3


def mix(n, seed, kappa):
    torch.manual_seed(seed)
    return I.at_interval(I.shape_pool(n, seed), kappa, 0.5).double()


def lanczos_ritz(matvec, V0, K=K_LANCZOS):
    """Ritz values (B, K), descending, of K Lanczos steps with full reorthogonalization; V0 (B, n) float64."""
    B, n = V0.shape
    Q = torch.zeros(B, K, n, dtype=F64)
    q = V0 / V0.norm(dim=1, keepdim=True)
    al, be = [], []
    for j in range(K):
        Q[:, j] = q
        w = matvec(q)
        al.append((q * w).sum(1))
        for _ in range(2):
            w = w - torch.einsum('bk,bkn->bn', torch.einsum('bkn,bn->bk', Q[:, :j + 1], w), Q[:, :j + 1])
        if j < K - 1:
            b = w.norm(dim=1).clamp_min(1e-300)
            be.append(b)
            q = w / b[:, None]
    Tm = torch.diag_embed(torch.stack(al, 1)) + torch.diag_embed(torch.stack(be, 1), 1) + torch.diag_embed(torch.stack(be, 1), -1)
    return torch.linalg.eigvalsh(Tm).flip(-1)


def feats_spectra(lam):
    """{'phi1', 'iso'} numpy (B,) for spectra lam (B, n), descending."""
    lam = lam.double().cpu()
    g = torch.Generator().manual_seed(LANCZOS_SEED)
    th = lanczos_ritz(lambda V: lam * V, torch.randn(lam.shape, generator=g, dtype=F64))
    return dict(phi1=moment_features(lam, None)[:, 0].numpy(), iso=(th[:, 4] / th[:, 0]).numpy())


def feats_dense(A64, lam_n):
    """The same features for a dense matrix A64 (numpy, float64) with eigenvalues lam_n (descending)."""
    At = torch.tensor(A64)
    g = torch.Generator().manual_seed(LANCZOS_SEED)
    th = lanczos_ritz(lambda V: V @ At, torch.randn((1, At.shape[0]), generator=g, dtype=F64))
    return dict(phi1=float(moment_features(lam_n[None].double(), None)[0, 0]), iso=float(th[0, 4] / th[0, 0]))


def le32(C, lam):
    with torch.no_grad():
        return O.objective(C.to(device=dev, dtype=F32), lam.to(device=dev, dtype=F32)).double().cpu()


def fit_groups(C0, lam, chunk):
    """Groups of equal size m (lam rows g m to (g + 1) m), fitted in chunks of `chunk` groups."""
    G, m = C0.shape[0], lam.shape[0] // C0.shape[0]
    out, v0s, v1s = [], [], []
    for g0 in range(0, G, chunk):
        g1 = min(G, g0 + chunk)
        L = lam[g0 * m:g1 * m].to(dev)
        logn = torch.log(L / L[:, :1]).norm(dim=1)
        c0 = C0[g0:g1].to(dev)
        with torch.no_grad():
            v0 = (O.objective(c0.repeat_interleave(m, 0), L) - 2 * torch.log(logn)).view(g1 - g0, m).mean(1)
        Ca, va = T.adam_groups(c0, L, logn, ADAM_STEPS, 3e-3)
        Cl, _ = T.lbfgs_batched(Ca, va, L, logn, LBFGS_ITERS)
        with torch.no_grad():
            v1 = (O.objective(Cl.repeat_interleave(m, 0), L) - 2 * torch.log(logn)).view(g1 - g0, m).mean(1)
        out.append(Cl.double().cpu())
        v0s += v0.tolist()
        v1s += v1.tolist()
        del L
        torch.cuda.empty_cache()
    return torch.cat(out), v0s, v1s


def bin_of(x, edges):
    return int(np.digitize([x], edges)[0])


def ratio(a, b):
    return np.exp(0.5 * (np.asarray(a) - np.asarray(b)))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    tab = T.Table()
    rng = np.random.default_rng(54)
    design, groups = {}, []
    lam_cells = {}
    for k in KS:
        fE = feats_spectra(mix(N_EDGE, 51, k))
        lamP = mix(N_POOL, 52, k)
        fP = feats_spectra(lamP)
        lam_cells[k] = lamP
        d = dict(edges={}, bins={})
        used = set()
        perm = np.random.default_rng(55).permutation(N_POOL)   # the pool lists its generator half first: fill cells in random order
        for f in FEATS:
            edges = np.quantile(fE[f], [0.25, 0.5, 0.75])
            d['edges'][f] = edges.tolist()
            b = np.digitize(fP[f], edges)
            cells = []
            for i in range(4):
                idx = perm[b[perm] == i][:N_CELL]
                if len(idx) < N_CELL:
                    raise SystemExit('kappa %g %s bin %d: only %d spectra' % (k, f, i, len(idx)))
                cells.append(idx)
                used |= set(idx.tolist())
                d['bins'].setdefault(f, []).append(dict(range=[float(fP[f][idx].min()), float(fP[f][idx].max())],
                                                        generator_share=float((idx < N_POOL // 2).mean())))
                groups.append(dict(kind='2D', kappa=k, feat=f, bin=i, idx=idx))
            groups.append(dict(kind='1D-512', kappa=k, feat=f, idx=np.concatenate(cells)))
        pool = rng.permutation(sorted(used))
        for dr in range(2):
            groups.append(dict(kind='1D-128', kappa=k, draw=dr, idx=pool[dr * N_CELL:(dr + 1) * N_CELL]))
        design[k] = d
        print('kappa %g: edges %s; generator share per bin %s' % (k, json.dumps(d['edges']), json.dumps(
            {f: [round(x['generator_share'], 2) for x in d['bins'][f]] for f in FEATS})), flush=True)

    fits = {}
    for size, chunk in ((N_CELL, 15), (4 * N_CELL, 3)):
        gs = [g for g in groups if len(g['idx']) == size]
        C0 = torch.cat([tab(torch.tensor([g['kappa']], dtype=F64)).double() for g in gs])
        lam = torch.cat([lam_cells[g['kappa']][torch.tensor(g['idx'])] for g in gs])
        t1 = time.time()
        C, v0, v1 = fit_groups(C0, lam, chunk)
        for g, c, a, b in zip(gs, C, v0, v1):
            key = '%s k%.0e %s' % (g['kind'], g['kappa'], g.get('feat', 'draw%d' % g.get('draw', 0)) + ('' if g['kind'] != '2D' else ' bin%d' % g['bin']))
            fits[key] = c
            print('fit %-26s mean log e_rel^2 %.4f -> %.4f' % (key, a, b), flush=True)
        print('%d fits of %d spectra: %.0f s' % (len(gs), size, time.time() - t1), flush=True)
    torch.save(dict(fits=fits, design=design), os.path.join(OUT, 'fits.pt'))

    def coeffs(k, f, x):
        """{method: (1, T, 13)} for a spectrum or matrix at kappa k with feature values x."""
        c = {'table': tab(torch.tensor([k], dtype=F64)).double(), '1D-128 d0': fits['1D-128 k%.0e draw0' % k][None],
             '1D-128 d1': fits['1D-128 k%.0e draw1' % k][None]}
        for ff in FEATS:
            c['1D-512 ' + ff] = fits['1D-512 k%.0e %s' % (k, ff)][None]
            c['2D ' + ff] = fits['2D k%.0e %s bin%d' % (k, ff, bin_of(x[ff], design[k]['edges'][ff]))][None]
        return c

    METHODS = ['table', '1D-128 d0', '1D-128 d1', '1D-512 phi1', '1D-512 iso', '2D phi1', '2D iso']
    held = {}
    for k in KS:
        lamH = mix(N_HELD, 53, k)
        fH = feats_spectra(lamH)
        le = {m: np.zeros(N_HELD) for m in METHODS}
        bins = {f: np.digitize(fH[f], design[k]['edges'][f]) for f in FEATS}
        for m in METHODS:
            if m.startswith('2D'):
                f = m[3:]
                for i in range(4):
                    s = np.flatnonzero(bins[f] == i)
                    if len(s):
                        le[m][s] = le32(fits['2D k%.0e %s bin%d' % (k, f, i)][None].expand(len(s), -1, -1), lamH[torch.tensor(s)]).numpy()
            else:
                C = coeffs(k, FEATS[0], {ff: fH[ff][0] for ff in FEATS})[m]
                le[m] = le32(C.expand(N_HELD, -1, -1), lamH).numpy()
        le['1D-128'] = 0.5 * (le['1D-128 d0'] + le['1D-128 d1'])
        sub = np.r_[0:N_OR, N_HELD // 2:N_HELD // 2 + N_OR]
        held[k] = dict(le={m: v.tolist() for m, v in le.items()}, bins={f: v.tolist() for f, v in bins.items()}, oracle_subset=sub.tolist(),
                       feats={f: v.tolist() for f, v in fH.items()})
        held[k]['lam_sub'] = lamH[torch.tensor(sub)]
        print('kappa %g held-out evaluated; %.0f s' % (k, time.time() - t0), flush=True)

    # the per-spectrum oracle on the subset (192 spectra at once)
    lam_or = torch.cat([held[k].pop('lam_sub') for k in KS])
    kap_or = torch.tensor([k for k in KS for _ in range(2 * N_OR)], dtype=F64)
    C0 = tab(kap_or).double().to(dev)
    Ca, va = O.adam(C0, lam_or.to(dev), OR_ADAM, 1e-3)
    Co, _ = T.lbfgs_batched(Ca, va, lam_or.to(dev), torch.ones(len(kap_or), device=dev, dtype=F64), OR_LBFGS)
    le_or = le32(Co.double().cpu(), lam_or).numpy()
    for j, k in enumerate(KS):
        held[k]['le_oracle_subset'] = le_or[j * 2 * N_OR:(j + 1) * 2 * N_OR].tolist()
    print('oracle subset: %.0f s' % (time.time() - t0), flush=True)

    # dense families at those kappa
    oracle_val = {r['name']: r['le_oracle'] for r in json.load(open(os.path.join(O.E.ROOT, 'job_summary', '2026-11-17', 'stage3_transfer.json')))['rows']}
    dense = {}
    for fam, work, mats in (('validation', VF.WORK, VF.matrices(VF.WORK)), ('T94', RD.WORK, RD.matrices(RD.WORK)), ('held-out', HD.WORK, HD.matrices(HD.WORK))):
        rows, cache = [], {}
        for name, base, lam_r in mats:
            kv = float(name.split('_k')[-1])
            k = min(KS, key=lambda x: abs(math.log10(x / kv)))
            if abs(math.log10(k / kv)) > 0.01 or (SMOKE and fam != 'validation'):
                continue
            if base not in cache:
                Cm = np.load(os.path.join(work, base + '.npy'))
                Cm = (Cm + Cm.T) / 2
                w, V = np.linalg.eigh(Cm)
                cache = {base: (Cm, np.clip(w, 0, None), V)}
            Cm, w, V = cache[base]
            top = w.max() + lam_r
            lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
            A64 = (Cm + lam_r * np.eye(Cm.shape[0])) / top
            x = feats_dense(A64, lam_n)
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A_s = torch.tensor(A64 / 2.0, device=dev, dtype=F32)
            cs = coeffs(k, None, x)
            r = dict(name=name, kappa=k, feats=x, bins={}, flags={}, dense={}, le={})
            for f in FEATS:
                b = bin_of(x[f], design[k]['edges'][f])
                lo, hi = design[k]['bins'][f][b]['range']
                r['bins'][f], r['flags'][f] = b, ('below' if x[f] < lo else 'above' if x[f] > hi else '')
            for m, C in cs.items():
                r['dense'][m] = O.dense_error(A_s, C, 2.0, L_ref, nref)
                if fam == 'validation':
                    r['le'][m] = le32(C, (lam_n / 2.0)[None]).item()
            if fam == 'validation':
                r['le_oracle'] = oracle_val.get(name)
            del A_s
            rows.append(r)
            print('%-10s %-24s phi1 %.3f (bin %d%s) iso %.3f (bin %d%s) | %s' % (
                fam, name, x['phi1'], r['bins']['phi1'], ' ' + r['flags']['phi1'] if r['flags']['phi1'] else '', x['iso'], r['bins']['iso'],
                ' ' + r['flags']['iso'] if r['flags']['iso'] else '', ' '.join('%s %.2e' % kv for kv in r['dense'].items())), flush=True)
        dense[fam] = rows
    json.dump(dict(design={str(k): v for k, v in design.items()}, held={str(k): v for k, v in held.items()}, dense=dense),
              open(os.path.join(OUT, 'results.json'), 'w'))
    report(design, held, dense, time.time() - t0)


def med(x):
    return float(np.median(x)) if len(x) else float('nan')


def report(design, held, dense, secs):
    L = ['# Plan B: feature-conditional table', '', 'Tool `phase1_logm/tools/step2/feature_table.py` (%.0f min). Ratios are medians of '
         'per-spectrum (or per-matrix) error ratios; float32 recurrence at the eigenvalues for mix spectra, dense float32 for '
         'matrices. 1D-128 = geometric mean of its two draws.' % (secs / 60), '', '## Bins', '']
    for k in KS:
        for f in FEATS:
            L.append('- κ = %.0e, %s: edges %s; per bin, range of the fit spectra and generator share: %s' % (
                k, f, ', '.join('%.3f' % e for e in design[k]['edges'][f]),
                '; '.join('[%.3f, %.3f] %.2f' % (b['range'][0], b['range'][1], b['generator_share']) for b in design[k]['bins'][f])))
    L += ['', '## (a) Held-out mix spectra (512 per κ): median ratios (all / generator / realistic)', '',
          '| κ | feature | 2D / 1D-128 | 2D / 1D-512 | 1D-512 / 1D-128 | 1D-512 / table | 1D-128 d0 / d1 |', '|---|---|---|---|---|---|---|']
    H = N_HELD // 2
    for k in KS:
        le = {m: np.array(v) for m, v in held[k]['le'].items()}
        parts = lambda a, b: ' / '.join('%.3f' % med(ratio(a, b)[s]) for s in (slice(None), slice(0, H), slice(H, None)))  # noqa: E731
        for f in FEATS:
            L.append('| %.0e | %s | %s | %s | %s | %s | %s |' % (k, f, parts(le['2D ' + f], le['1D-128']), parts(le['2D ' + f], le['1D-512 ' + f]),
                                                                 parts(le['1D-512 ' + f], le['1D-128']), parts(le['1D-512 ' + f], le['table']),
                                                                 parts(le['1D-128 d0'], le['1D-128 d1'])))
    L += ['', '### Per bin and part (head\'s reading point: a gain only in the bins nearly pure in one family is a family effect)', '',
          'Median ratio (spectra). "Fit cell" = the generator share of the bin\'s 128 fit spectra (G: 0.95 or more, R: 0.05 or less).', '',
          '| κ | feature | bin | fit cell | 2D / 1D-128: all | generator part | realistic part | 2D / 1D-512: all |', '|---|---|---|---|---|---|---|---|']
    for k in KS:
        le = {m: np.array(v) for m, v in held[k]['le'].items()}
        part = np.arange(N_HELD) < H
        for f in FEATS:
            b = np.array(held[k]['bins'][f])
            for i in range(4):
                gs = design[k]['bins'][f][i]['generator_share']
                cell = lambda s: '%.3f (%d)' % (med(ratio(le['2D ' + f], le['1D-128'])[s]), s.sum()) if s.sum() else '—'  # noqa: E731
                L.append('| %.0e | %s | %d | %.2f%s | %s | %s | %s | %.3f |' % (
                    k, f, i, gs, ' G' if gs >= 0.95 else ' R' if gs <= 0.05 else '', cell(b == i), cell((b == i) & part), cell((b == i) & ~part),
                    med(ratio(le['2D ' + f], le['1D-512 ' + f])[b == i])))
    L += ['', '## Share of the per-spectrum oracle\'s gain realized (64-spectrum subset per κ; median; pooled)', '',
          '| κ | oracle / table | 1D-128 | 1D-512 phi1 | 1D-512 iso | 2D phi1 | 2D iso |', '|---|---|---|---|---|---|---|']
    for k in KS:
        sub = np.array(held[k]['oracle_subset'])
        lt, lo = np.array(held[k]['le']['table'])[sub], np.array(held[k]['le_oracle_subset'])
        cells = []
        for m in ['1D-128', '1D-512 phi1', '1D-512 iso', '2D phi1', '2D iso']:
            lm = np.array(held[k]['le'][m])[sub]
            cells.append('%.3f; %.3f' % (med((lt - lm) / (lt - lo)), (lt - lm).sum() / (lt - lo).sum()))
        L.append('| %.0e | %.3f | %s |' % (k, med(ratio(lo, lt)), ' | '.join(cells)))
    for fam in ('validation', 'T94', 'held-out'):
        rows = dense[fam]
        L += ['', '## (%s) %s matrices at κ = 1e2 to 1e4 (%d), dense float32%s' % (
            {'validation': 'b', 'T94': 'c', 'held-out': 'c'}[fam], fam, len(rows), '' if fam == 'validation' else ', for the record only'), '',
              '| matrix | φ1 (bin) | iso (bin) | 2D φ1 / 1D-128 | 2D iso / 1D-128 | 2D φ1 / 1D-512 | 2D iso / 1D-512 | 1D-512 φ1 / table | 1D-128 / table |',
              '|---|---|---|---|---|---|---|---|---|']
        q = {}
        for r in rows:
            d = r['dense']
            g128 = math.sqrt(d['1D-128 d0'] * d['1D-128 d1'])
            v = dict(p128=d['2D phi1'] / g128, i128=d['2D iso'] / g128, p512=d['2D phi1'] / d['1D-512 phi1'], i512=d['2D iso'] / d['1D-512 iso'],
                     t512=d['1D-512 phi1'] / d['table'], t128=g128 / d['table'])
            for kk, x in v.items():
                q.setdefault(kk, []).append(x)
            def fl(f):
                gs = design[r['kappa']]['bins'][f][r['bins'][f]]['generator_share']
                return '%.3f (%d%s%s)' % (r['feats'][f], r['bins'][f], ' G' if gs >= 0.95 else ' R' if gs <= 0.05 else '',
                                          ', ' + r['flags'][f] + ' its range' if r['flags'][f] else '')
            L.append('| %s | %s | %s | %s |' % (r['name'], fl('phi1'), fl('iso'), ' | '.join('%.2f' % v[kk] for kk in ('p128', 'i128', 'p512', 'i512', 't512', 't128'))))
        L.append('| median | | | %s |' % ' | '.join('%.2f' % med(q.get(kk, [])) for kk in ('p128', 'i128', 'p512', 'i512', 't512', 't128')))
        if fam == 'validation':
            sh = []
            for m in ['1D-512 phi1', '1D-512 iso', '2D phi1', '2D iso']:
                s = [(r['le']['table'] - r['le'][m]) / (r['le']['table'] - r['le_oracle']) for r in rows if r.get('le_oracle') is not None]
                sh.append('%s %.3f' % (m, med(s)))
            L += ['', 'Share of the oracle\'s gain realized (eigenvalues, float32; median): ' + ', '.join(sh)]
    open(os.path.join(OUT, 'feature_table.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def report_only():
    """The report again from results.json (no fitting)."""
    R = json.load(open(os.path.join(OUT, 'results.json')))
    report({float(k): v for k, v in R['design'].items()}, {float(k): v for k, v in R['held'].items()}, R['dense'], float('nan'))


if __name__ == '__main__':
    if '--report' in sys.argv:
        report_only()
    else:
        main()
