#!/usr/bin/env python
"""Plan B: realistic-only rows and cells, the follow-up to feature_table.py (head's approval, 18 November night; design and
hypotheses in phase1_logm/results/step2_plan_b.md, "Follow-ups", written before any fit). Is the feature-conditional
table's gain on realistic matrices the family label (a row fitted on realistic shapes only), or shape information within
the realistic part?

  - kappa = 1e3, 1e4 (lambda_max 0.5); realistic shapes only (utils.realistic_spectra.realistic_spectrum, the mix's
    realistic generator); features phi1 and iso as feature_table.py.
  - Quartile edges per kappa and feature from 2,048 realistic spectra (torch Generator seed 61); cells from another 2,048
    (seed 62), two disjoint draws of 128 per bin (numpy seed 65).
  - 1D-R-128: two disjoint draws of 128 from that pool (numpy seed 66); 1D-R-512: two disjoint draws of 512 (seed 67).
  - Fits as feature_table.py (from the chosen table's row; Adam 600 at 3e-3, cosine; batched L-BFGS 250; float64).
  - Evaluation: 512 held-out realistic spectra per kappa (seed 63), float32 recurrence at the eigenvalues; the validation
    family's matrices at kappa 1e3 and 1e4 (dense float32; the share of the oracle's gain at the eigenvalues with the
    transfer diagnostic's oracles); T94 and held-out for the record only. Also the first run's mixed fits (1D-128, 1D-512,
    2D, job_summary/2026-11-17/feature_table/fits.pt, with its own bins). X / table first; a draw-averaged result is
    the geometric mean of its two draws' errors.

    python phase1_logm/tools/step2/feature_table_r.py [--report] [--smoke]
Writes job_summary/2026-11-17/feature_table_r/ (fits.pt, results.json, feature_table_r.md).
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
import feature_table as FT  # noqa: E402
from utils.realistic_spectra import realistic_spectrum  # noqa: E402

F64 = torch.float64
O, T, I = FT.O, FT.T, FT.I
dev = FT.dev
SMOKE = '--smoke' in sys.argv            # small sizes end to end (feature_table.py reads the same flag), into feature_table_r_smoke/
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-17', 'feature_table_r_smoke' if SMOKE else 'feature_table_r')
FIRST = os.path.join(O.E.ROOT, 'job_summary', '2026-11-17', 'feature_table', 'fits.pt')
KR = [1e3, 1e4]
FEATS = FT.FEATS
N_EDGE, N_POOL, N_HELD, N_CELL = 2048, 2048, 512, 128
if SMOKE:
    N_EDGE, N_POOL, N_HELD, N_CELL = 256, 512, 32, 16
DRAWS = ('d0', 'd1')
_TAB = []


def table(k):
    if not _TAB:
        _TAB.append(T.Table())
    return _TAB[0](torch.tensor([k], dtype=F64)).double()


def real_pool(n, seed, kappa):
    gen = torch.Generator().manual_seed(seed)
    base = torch.stack([realistic_spectrum(I.DIM, gen) for _ in range(n)])
    return I.at_interval(base, kappa, 0.5).double()


def coeffs(k, x, fits, fits1, design, design1):
    """{method: (1, T, 13)} at kappa k for feature values x (realistic bins for the -R fits, the first run's bins for its
    mixed 2D cells)."""
    c = {'table': table(k)}
    for dr, d1 in zip(DRAWS, ('draw0', 'draw1')):
        c['mixed 1D-128 ' + dr] = fits1['1D-128 k%.0e %s' % (k, d1)][None]
        c['1D-R-128 ' + dr] = fits['1D-R-128 k%.0e %s' % (k, dr)][None]
        c['1D-R-512 ' + dr] = fits['1D-R-512 k%.0e %s' % (k, dr)][None]
    for f in FEATS:
        c['mixed 1D-512 ' + f] = fits1['1D-512 k%.0e %s' % (k, f)][None]
        c['mixed 2D ' + f] = fits1['2D k%.0e %s bin%d' % (k, f, FT.bin_of(x[f], design1[k]['edges'][f]))][None]
        b = FT.bin_of(x[f], design[k]['edges'][f])
        for dr in DRAWS:
            c['2D-R %s %s' % (f, dr)] = fits['2D-R k%.0e %s bin%d %s' % (k, f, b, dr)][None]
    return c


def averaged(le):
    """Adds the draw-averaged entries (mean of the two draws' log e^2: the geometric mean of their errors)."""
    for base in ['mixed 1D-128', '1D-R-128', '1D-R-512'] + ['2D-R ' + f for f in FEATS]:
        le[base] = 0.5 * (np.asarray(le[base + ' d0']) + np.asarray(le[base + ' d1']))
    return le


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    first = torch.load(FIRST)
    fits1, design1 = first['fits'], first['design']
    design, groups, pools = {}, [], {}
    for k in KR:
        fE = FT.feats_spectra(real_pool(N_EDGE, 61, k))
        lamP = real_pool(N_POOL, 62, k)
        fP = FT.feats_spectra(lamP)
        pools[k] = lamP
        perm = np.random.default_rng(65).permutation(N_POOL)
        d = dict(edges={}, bins={})
        for f in FEATS:
            edges = np.quantile(fE[f], [0.25, 0.5, 0.75])
            d['edges'][f] = edges.tolist()
            b = np.digitize(fP[f], edges)
            d['bins'][f] = []
            for i in range(4):
                sel = perm[b[perm] == i]
                if len(sel) < 2 * N_CELL:
                    raise SystemExit('kappa %g %s bin %d: only %d spectra' % (k, f, i, len(sel)))
                for j, dr in enumerate(DRAWS):
                    groups.append(dict(key='2D-R k%.0e %s bin%d %s' % (k, f, i, dr), kappa=k, idx=sel[j * N_CELL:(j + 1) * N_CELL]))
                both = sel[:2 * N_CELL]
                d['bins'][f].append(dict(range=[float(fP[f][both].min()), float(fP[f][both].max())]))
        p66, p67 = np.random.default_rng(66).permutation(N_POOL), np.random.default_rng(67).permutation(N_POOL)
        for j, dr in enumerate(DRAWS):
            groups.append(dict(key='1D-R-128 k%.0e %s' % (k, dr), kappa=k, idx=p66[j * N_CELL:(j + 1) * N_CELL]))
            groups.append(dict(key='1D-R-512 k%.0e %s' % (k, dr), kappa=k, idx=p67[j * 4 * N_CELL:(j + 1) * 4 * N_CELL]))
        design[k] = d
        print('kappa %g: realistic edges %s' % (k, json.dumps(d['edges'])), flush=True)

    fits = {}
    for size, chunk in ((N_CELL, 12), (4 * N_CELL, 2)):
        gs = [g for g in groups if len(g['idx']) == size]
        C0 = torch.cat([table(g['kappa']) for g in gs])
        lam = torch.cat([pools[g['kappa']][torch.tensor(g['idx'])] for g in gs])
        t1 = time.time()
        C, v0, v1 = FT.fit_groups(C0, lam, chunk)
        for g, c, a, b in zip(gs, C, v0, v1):
            fits[g['key']] = c
            print('fit %-28s mean log e_rel^2 %.4f -> %.4f' % (g['key'], a, b), flush=True)
        print('%d fits of %d spectra: %.0f s' % (len(gs), size, time.time() - t1), flush=True)
    torch.save(dict(fits=fits, design=design), os.path.join(OUT, 'fits.pt'))

    held = {}
    for k in KR:
        lamH = real_pool(N_HELD, 63, k)
        fH = FT.feats_spectra(lamH)
        rows = [coeffs(k, {f: fH[f][i] for f in FEATS}, fits, fits1, design, design1) for i in range(N_HELD)]
        le = {m: FT.le32(torch.cat([r[m] for r in rows]), lamH).numpy() for m in rows[0]}
        held[k] = dict(le={m: v.tolist() for m, v in averaged(le).items()},
                       bins={f: np.digitize(fH[f], design[k]['edges'][f]).tolist() for f in FEATS})
        print('kappa %g held-out realistic evaluated; %.0f s' % (k, time.time() - t0), flush=True)

    oracle_val = {r['name']: r['le_oracle'] for r in json.load(open(os.path.join(O.E.ROOT, 'job_summary', '2026-11-17', 'stage3_transfer.json')))['rows']}
    dense = {}
    for fam, work, mats in (('validation', FT.VF.WORK, FT.VF.matrices(FT.VF.WORK)), ('T94', FT.RD.WORK, FT.RD.matrices(FT.RD.WORK)),
                            ('held-out', FT.HD.WORK, FT.HD.matrices(FT.HD.WORK))):
        rows, cache = [], {}
        for name, base, lam_r in mats:
            kv = float(name.split('_k')[-1])
            if min(abs(math.log10(kv / k)) for k in KR) > 0.01 or (SMOKE and fam != 'validation'):
                continue
            k = min(KR, key=lambda x: abs(math.log10(x / kv)))
            if base not in cache:
                Cm = np.load(os.path.join(work, base + '.npy'))
                Cm = (Cm + Cm.T) / 2
                w, V = np.linalg.eigh(Cm)
                cache = {base: (Cm, np.clip(w, 0, None), V)}
            Cm, w, V = cache[base]
            top = w.max() + lam_r
            lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
            A64 = (Cm + lam_r * np.eye(Cm.shape[0])) / top
            x = FT.feats_dense(A64, lam_n)
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A_s = torch.tensor(A64 / 2.0, device=dev, dtype=torch.float32)
            cs = coeffs(k, x, fits, fits1, design, design1)
            r = dict(name=name, kappa=k, feats=x, bins={}, flags={}, dense={}, le={})
            for f in FEATS:
                b = FT.bin_of(x[f], design[k]['edges'][f])
                lo, hi = design[k]['bins'][f][b]['range']
                r['bins'][f], r['flags'][f] = b, ('below' if x[f] < lo else 'above' if x[f] > hi else '')
            for m, C in cs.items():
                r['dense'][m] = O.dense_error(A_s, C, 2.0, L_ref, nref)
                if fam == 'validation':
                    r['le'][m] = FT.le32(C, (lam_n / 2.0)[None]).item()
            if fam == 'validation':
                r['le_oracle'] = oracle_val.get(name)
            del A_s
            rows.append(r)
            print('%-10s %-24s phi1 %.3f (R bin %d%s) iso %.3f (R bin %d%s)' % (
                fam, name, x['phi1'], r['bins']['phi1'], ' ' + r['flags']['phi1'] if r['flags']['phi1'] else '', x['iso'], r['bins']['iso'],
                ' ' + r['flags']['iso'] if r['flags']['iso'] else ''), flush=True)
        dense[fam] = rows
    json.dump(dict(design={str(k): v for k, v in design.items()}, held={str(k): v for k, v in held.items()}, dense=dense, minutes=(time.time() - t0) / 60),
              open(os.path.join(OUT, 'results.json'), 'w'))
    report()


def report():
    R = json.load(open(os.path.join(OUT, 'results.json')))
    design = {float(k): v for k, v in R['design'].items()}
    held = {float(k): v for k, v in R['held'].items()}
    med, ratio = FT.med, FT.ratio
    L = ['# Plan B: realistic-only rows and cells (follow-up to the feature-conditional table)', '',
         'Tool `phase1_logm/tools/step2/feature_table_r.py` (%.0f min). κ = 1e3 and 1e4. Medians of per-spectrum (per-matrix) '
         'error ratios. "Mixed" = the first run\'s fits (half generator, half realistic). A draw-averaged entry is the geometric '
         'mean of its two draws\' errors.' % R.get('minutes', float('nan')), '', '## Realistic-only bins', '']
    for k in KR:
        for f in FEATS:
            L.append('- κ = %.0e, %s: edges %s; fit range per bin %s' % (k, f, ', '.join('%.3f' % e for e in design[k]['edges'][f]),
                                                                        '; '.join('[%.3f, %.3f]' % tuple(b['range']) for b in design[k]['bins'][f])))
    HEAD = ['mixed 1D-128', 'mixed 1D-512 phi1', 'mixed 2D phi1', 'mixed 2D iso', '1D-R-128', '1D-R-512', '2D-R phi1', '2D-R iso']
    L += ['', '## Held-out realistic spectra (512 per κ), float32 at the eigenvalues', '', '### X / table', '',
          '| κ | ' + ' | '.join(HEAD) + ' |', '|---|' + '---|' * len(HEAD)]
    for k in KR:
        le = {m: np.array(v) for m, v in held[k]['le'].items()}
        L.append('| %.0e | %s |' % (k, ' | '.join('%.3f' % med(ratio(le[m], le['table'])) for m in HEAD)))
    L += ['', '### Controls and spreads', '', '| κ | 2D-R φ1 / 1D-R-128 | 2D-R iso / 1D-R-128 | 1D-R-512 / mixed 1D-512 | 1D-R-512 / 1D-R-128 | '
          'spread d0 / d1: 1D-R-128 | 1D-R-512 | 2D-R φ1 | 2D-R iso |', '|---|---|---|---|---|---|---|---|---|']
    for k in KR:
        le = {m: np.array(v) for m, v in held[k]['le'].items()}
        r = lambda a, b: '%.3f' % med(ratio(le[a], le[b]))  # noqa: E731
        L.append('| %.0e | %s | %s | %s | %s | %s | %s | %s | %s |' % (k, r('2D-R phi1', '1D-R-128'), r('2D-R iso', '1D-R-128'), r('1D-R-512', 'mixed 1D-512 phi1'),
                                                                     r('1D-R-512', '1D-R-128'), r('1D-R-128 d0', '1D-R-128 d1'), r('1D-R-512 d0', '1D-R-512 d1'),
                                                                     r('2D-R phi1 d0', '2D-R phi1 d1'), r('2D-R iso d0', '2D-R iso d1')))
    L += ['', '### Per realistic bin: 2D-R / 1D-R-128 (spectra) and the bin\'s draw spread d0 / d1', '']
    for k in KR:
        le = {m: np.array(v) for m, v in held[k]['le'].items()}
        for f in FEATS:
            b = np.array(held[k]['bins'][f])
            L.append('- κ = %.0e, %s: %s' % (k, f, '; '.join('bin %d %.3f (%d; spread %.3f)' % (
                i, med(ratio(le['2D-R ' + f], le['1D-R-128'])[b == i]), (b == i).sum(), med(ratio(le['2D-R %s d0' % f], le['2D-R %s d1' % f])[b == i]))
                for i in range(4))))
    for fam in ('validation', 'T94', 'held-out'):
        rows = R['dense'][fam]
        DH = ['mixed 2D phi1', 'mixed 2D iso', '1D-R-128', '1D-R-512', '2D-R phi1', '2D-R iso']
        L += ['', '## %s matrices at κ = 1e3 and 1e4 (%d), dense float32%s' % (fam, len(rows), '' if fam == 'validation' else ', for the record only'), '',
              '| matrix | φ1 (R bin) | iso (R bin) | ' + ' | '.join('%s / table' % m for m in DH) + ' | 2D-R φ1 / 1D-R-128 | 2D-R iso / 1D-R-128 | 1D-R-512 / mixed 1D-512 | 1D-R-512 d0 / d1 |',
              '|---|---|---|' + '---|' * (len(DH) + 4)]
        q = {}
        for r in rows:
            d = r['dense']
            g = lambda m: math.sqrt(d[m + ' d0'] * d[m + ' d1']) if m + ' d0' in d else d[m]  # noqa: E731
            v = [g(m) / d['table'] for m in DH] + [g('2D-R phi1') / g('1D-R-128'), g('2D-R iso') / g('1D-R-128'),
                                                   g('1D-R-512') / d['mixed 1D-512 phi1'], d['1D-R-512 d0'] / d['1D-R-512 d1']]
            for i, x in enumerate(v):
                q.setdefault(i, []).append(x)
            fl = lambda f: '%.3f (%d%s)' % (r['feats'][f], r['bins'][f], ', ' + r['flags'][f] + ' its range' if r['flags'][f] else '')  # noqa: E731
            L.append('| %s | %s | %s | %s |' % (r['name'], fl('phi1'), fl('iso'), ' | '.join('%.2f' % x for x in v)))
        L.append('| median | | | %s |' % ' | '.join('%.2f' % med(q[i]) for i in sorted(q)))
        if fam == 'validation':
            sh = []
            for m in ['1D-R-128', '1D-R-512', '2D-R phi1', '2D-R iso', 'mixed 2D phi1', 'mixed 2D iso']:
                s = []
                for r in rows:
                    lm = 0.5 * (r['le'][m + ' d0'] + r['le'][m + ' d1']) if m + ' d0' in r['le'] else r['le'][m]
                    s.append((r['le']['table'] - lm) / (r['le']['table'] - r['le_oracle']))
                sh.append('%s %.2f' % (m, med(s)))
            L += ['', 'Share of the oracle\'s gain realized (eigenvalues, float32; median): ' + ', '.join(sh)]
    open(os.path.join(OUT, 'feature_table_r.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    if '--report' in sys.argv:
        report()
    else:
        main()
