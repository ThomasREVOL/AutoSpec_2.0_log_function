#!/usr/bin/env python
"""Step 2 pool, step 1 (granularity): how much is lost when one table row, without interpolation, serves every matrix in
a kappa interval of width w (a decade, a third, a tenth, a twentieth of a decade), against the full table with
interpolation. Design and hypotheses: phase1_logm/results/step2_pool.md, "Step 1".

Pools: the chosen table (job_summary/2026-11-16/plan_b/table.json) and the selector table's realistic-shape rows
(job_summary/2026-11-18/realistic_table/table_R.json). Each interval of log10 kappa in [0.1, 6.2] is served by the row
nearest to its centre. Variants: that row for every matrix of the interval (no interpolation), and linear interpolation
in log10 kappa between the pool's rows. Reference: the same table, full, with its interpolation.
Matrices: 2,048 generator and 2,048 realistic-shape spectra (oracle_interval.shape_pool seed 101; realistic_spectrum
seed 102), kappa log-uniform in [10^0.1, 10^6.2] (numpy seed 103), lambda_max 0.5, float32 recurrence at the eigenvalues;
the validation family, T94 and held-out (dense float32, as valfam_dense.errors).

    python phase1_logm/tools/step2/pool_granularity.py
Writes job_summary/2026-11-24/pool_granularity.json and .md.
"""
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

F64, F32 = torch.float64, torch.float32
T, I, O, VF, RD, HD = FT.T, FT.I, FT.O, FT.VF, FT.RD, FT.HD
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-24')
WIDTHS = [(1.0, 'a decade'), (1 / 3, 'a third'), (0.1, 'a tenth'), (0.05, 'a twentieth')]
BANDS = [(0.0, 2.0, 'below 1e2'), (2.0, 3.0, '1e2 to 1e3'), (3.0, 4.0, '1e3 to 1e4'), (4.0, 5.0, '1e4 to 1e5'), (5.0, 7.0, '1e5 and up')]
TABLES = {'table': os.path.join(T.OUT, 'table.json'), 'realistic-shape rows': os.path.join(O.E.ROOT, 'job_summary', '2026-11-18', 'realistic_table', 'table_R.json')}


class Pool:
    """One row per interval of width w (the full table's row nearest to the interval's centre)."""

    def __init__(self, tab, w):
        # intervals centred on table rows (lo + w i): a twentieth is exactly the table's rows, a tenth every other row
        # (a first version centred them between rows, where ties sent two intervals to one row and dropped others)
        lo, hi = 0.1, 6.2
        m = int(math.floor((hi - lo) / w + 1e-9)) + 1
        centres = lo + w * np.arange(m)
        rows = np.array([int(np.argmin(np.abs(tab.lk.numpy() - c))) for c in centres])
        self.lo, self.w, self.m = lo, w, m
        self.lk = tab.lk.numpy()[rows]
        self.C = tab(torch.tensor(10 ** self.lk, dtype=F64)).double()          # (m, T, 13): those rows
        self.uk, idx = np.unique(self.lk, return_index=True)                    # knots for the interpolated variant
        self.UC = self.C[torch.tensor(idx)]

    def nearest(self, kappa):
        i = np.clip(np.round((np.log10(np.asarray(kappa, dtype=float)) - self.lo) / self.w).astype(int), 0, self.m - 1)
        return self.C[torch.tensor(i)]

    def interp(self, kappa):
        lk = np.log10(np.asarray(kappa, dtype=float))
        j = np.clip(np.searchsorted(self.uk, lk) - 1, 0, len(self.uk) - 2)
        wgt = torch.tensor(np.clip((lk - self.uk[j]) / (self.uk[j + 1] - self.uk[j]), 0, 1))[:, None, None]
        return (1 - wgt) * self.UC[torch.tensor(j)] + wgt * self.UC[torch.tensor(j + 1)]


def methods():
    out = {}
    for tn, path in TABLES.items():
        tab = T.Table(path)
        out[(tn, 'full', '-')] = lambda k, tab=tab: tab(torch.as_tensor(k, dtype=F64)).double()
        for w, wn in WIDTHS:
            p = Pool(tab, w)
            out[(tn, wn, 'one row')] = p.nearest
            out[(tn, wn, 'interpolated')] = p.interp
    return out


def spectra():
    torch.manual_seed(101)
    gen = I.shape_pool(4096, 101)[:2048].double()
    rea = RTB.real_base(2048, 102)
    lk = np.random.default_rng(103).uniform(0.1, 6.2, 2048)
    return {name: (torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5, 10 ** lk) for name, base in (('generator', gen), ('realistic-shape', rea))}


def dense_sets(ms):
    out = {}
    for fam, work, mats in (('validation family', VF.WORK, VF.matrices(VF.WORK)), ('T94', RD.WORK, RD.matrices(RD.WORK)), ('held-out', HD.WORK, HD.matrices(HD.WORK))):
        rows, cache = [], {}
        for name, base, lam_r in mats:
            if base not in cache:
                Cm = np.load(os.path.join(work, base + '.npy'))
                Cm = (Cm + Cm.T) / 2
                w, V = np.linalg.eigh(Cm)
                cache = {base: (Cm, np.clip(w, 0, None), V)}
            Cm, w, V = cache[base]
            top = w.max() + lam_r
            kappa = float((w.max() + lam_r) / (w.min() + lam_r))
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            nref = np.linalg.norm(L_ref)
            A_s = torch.tensor((Cm + lam_r * np.eye(Cm.shape[0])) / top / 2.0, device=dev, dtype=F32)
            rows.append(dict(name=name, kappa=kappa, err={'%s|%s|%s' % k: O.dense_error(A_s, f(np.array([kappa])), 2.0, L_ref, nref) for k, f in ms.items()}))
            del A_s
            print(fam, name, flush=True)
        out[fam] = rows
    return out


def band_of(kappa):
    lk = math.log10(kappa)
    return next(b for lo, hi, b in BANDS if lo - 1e-9 <= lk < hi)


def main():
    ms = methods()
    res = {}
    for name, (lam, kappa) in spectra().items():
        le = {'%s|%s|%s' % k: FT.le32(f(kappa), lam).numpy() for k, f in ms.items()}
        res[name] = dict(kappa=kappa.tolist(), le={k: v.tolist() for k, v in le.items()})
        print(name, 'done', flush=True)
    dense = dense_sets(ms)
    summary = {}
    for name in res:
        k = np.array(res[name]['kappa'])
        bands = np.array([band_of(x) for x in k])
        for tn in TABLES:
            ref = np.array(res[name]['le']['%s|full|-' % tn])
            for key in res[name]['le']:
                if not key.startswith(tn + '|') or key.endswith('full|-'):
                    continue
                r = np.exp(0.5 * (np.array(res[name]['le'][key]) - ref))
                summary.setdefault(name, {})[key] = {b: float(np.median(r[bands == b])) for _, _, b in BANDS if (bands == b).any()}
    for fam, rows in dense.items():
        bands = np.array([band_of(r['kappa']) for r in rows])
        for tn in TABLES:
            ref = np.array([r['err']['%s|full|-' % tn] for r in rows])
            for key in rows[0]['err']:
                if not key.startswith(tn + '|') or key.endswith('full|-'):
                    continue
                r = np.array([x['err'][key] for x in rows]) / ref
                summary.setdefault(fam, {})[key] = {b: float(np.median(r[bands == b])) for _, _, b in BANDS if (bands == b).any()}
    json.dump(dict(summary=summary, dense=dense), open(os.path.join(OUT, 'pool_granularity.json'), 'w'), indent=1)
    L = ['# Pool granularity: error / full table (median per κ band)', '', 'Tool `phase1_logm/tools/step2/pool_granularity.py`. '
         '"one row": the interval\'s row for every matrix in it; "interpolated": linear in log κ between the pool\'s rows. '
         'Worst = the largest band median from κ = 1e2 up.', '']
    for name, s in summary.items():
        L += ['## %s' % name, '', '| rows | width | variant | ' + ' | '.join(b for _, _, b in BANDS) + ' | worst from 1e2 |', '|---|---|---|' + '---|' * (len(BANDS) + 1)]
        for key, v in s.items():
            tn, wn, var = key.split('|')
            worst = max(x for b, x in v.items() if b != 'below 1e2')
            L.append('| %s | %s | %s | %s | %.2f |' % (tn, wn, var, ' | '.join('%.2f' % v[b] if b in v else '' for _, _, b in BANDS), worst))
        L.append('')
    open(os.path.join(OUT, 'pool_granularity.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
