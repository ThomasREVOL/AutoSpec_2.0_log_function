#!/usr/bin/env python
"""Plan B: a realistic-only table and a family selector (head's approval, 18 November; design, choice rules and
hypotheses in phase1_logm/results/step2_plan_b.md, "Realistic-only table and family selector", written before any fit).

Stages (each resumable; outputs in job_summary/2026-11-18/realistic_table/):
  fit_real    RT: every row of the chosen table (job_summary/2026-11-16/plan_b/table.json) refitted on 512 realistic
              shapes (realistic_spectrum, Generator seed 71, the same base shapes set to each row's kappa, lambda_max 0.5)
              from the current row, per family where the row is used (the row at a family switch once per family);
              feature_table.fit_groups (Adam 600 at 3e-3, batched L-BFGS 250, float64). Saved after every chunk.
  fit_gen     G: the same on 128 generator spectra per row (oracle_interval.shape_pool's generator half, seed 85).
  threshold   theta(kappa) for the selector: at log10 kappa 0.1 to 6.1 by 0.25 and 6.2, phi1 of 1,024 generator spectra
              (shape_pool seed 81) and 1,024 realistic shapes (seed 82); theta = the threshold with the fewest
              misclassified (the middle of the run of best thresholds); misclassification rate recorded.
  choose_gen  the generator rows: the current table or G, on 1,024 fresh generator spectra (shape_pool seed 83,
              log10 kappa uniform in [0.1, 6.2], numpy seed 84): G if its median per-spectrum error ratio to the
              table is below 1.
  eval        RT alone, SEL-T (selector: RT where phi1 >= theta(kappa), the current table otherwise), SEL-G (G as the
              generator rows, if fitted and chosen), and TAB (the current table through the same code, a check):
              the validation family (all 12 matrices, dense float32), T94 and held-out (ft_eval.realistic: dense
              float32, Chebyshev-PS products to match, divergences), the built set (stage3_eval.built: bands,
              failures against s_1024, the float32-relative target below 1e2).
phi1 = -log(mean(lambda / lambda_max)) / ln kappa (logm_stage3.moment_features), on a dense matrix the trace.

    python phase1_logm/tools/step2/realistic_table.py --stage fit_real|fit_gen|threshold|choose_gen|eval [--smoke]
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
import feature_table as FT  # noqa: E402
import feature_table_r as FR  # noqa: E402
import ft_eval as FE  # noqa: E402
import stage3_eval as SE  # noqa: E402
from model.logm_stage3 import moment_features  # noqa: E402

F64, F32 = torch.float64, torch.float32
T, I, O, VF, RD, HD = FT.T, FT.I, FT.O, FT.VF, FT.RD, FT.HD
SMOKE = '--smoke' in sys.argv
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-18', 'realistic_table_smoke' if SMOKE else 'realistic_table')
TABLE = os.path.join(T.OUT, 'table.json')
N_REAL, N_GEN, CHUNK_REAL, CHUNK_GEN = (32, 16, 4, 4) if SMOKE else (512, 128, 3, 12)
TH_GRID = [round(x, 2) for x in np.arange(0.1, 6.1 + 1e-9, 0.25)] + [6.2]
N_TH, N_CHOOSE = (64, 64) if SMOKE else (1024, 1024)


def real_base(n, seed):
    """n realistic shapes, descending, lambda_max 1, kappa unset (as feature_table_r.real_pool before at_interval)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.stack([FR.realistic_spectrum(I.DIM, gen) for _ in range(n)]).double()


def load_table():
    return json.load(open(TABLE))


def groups_of(t):
    """[(row j, family index)] for every family that uses row j (the intervals on either side)."""
    N, ifam = len(t['lk']), t['interval_family']
    out = []
    for j in range(N):
        used = ({ifam[j - 1]} if j > 0 else set()) | ({ifam[j]} if j < N - 1 else set())
        out += [(j, fi) for fi in sorted(used)]
    # rows below kappa = 1e2 keep the current table (18 November: there a chunk of 3 rows took up to 4 h, and the
    # kappa = 1e2 probe showed mixed rows pinned); RT and G refit from log10 kappa 2.0 up
    out = [(j, fi) for j, fi in out if t['lk'][j] >= 2.0 - 1e-9]
    return out[::20] if SMOKE else out


def fit_rows(kind):
    """kind 'real' (RT) or 'gen' (G); resumable: the fitted groups are kept in <kind>_fit.json."""
    os.makedirs(OUT, exist_ok=True)
    t = load_table()
    path = os.path.join(OUT, '%s_fit.json' % kind)
    done = json.load(open(path)) if os.path.exists(path) else {}
    if kind == 'real':
        base, chunk = real_base(N_REAL, 71), CHUNK_REAL
    else:
        torch.manual_seed(85)
        base, chunk = I.shape_pool(2 * N_GEN, 85)[:N_GEN].double(), CHUNK_GEN
    gs = [g for g in groups_of(t) if '%d %d' % g not in done]
    print('%s: %d groups to fit (%d done)' % (kind, len(gs), len(done)), flush=True)
    for c0 in range(0, len(gs), chunk):
        t0, part = time.time(), gs[c0:c0 + chunk]
        C0 = torch.stack([torch.tensor(t['C'][t['families'][fi]][j], dtype=F64) for j, fi in part])
        lam = torch.cat([I.at_interval(base, 10 ** t['lk'][j], 0.5).double() for j, fi in part])
        C, v0, v1 = FT.fit_groups(C0, lam, len(part))
        for (j, fi), c, a, b in zip(part, C, v0, v1):
            done['%d %d' % (j, fi)] = dict(lk=t['lk'][j], family=t['families'][fi], C=c.tolist(), start=a, end=b)
            print('%s row lk %.2f %s: mean log e_rel^2 %.4f -> %.4f%s' % (kind, t['lk'][j], t['families'][fi], a, b,
                                                                       '  (did not move)' if b >= a else ''), flush=True)
        json.dump(done, open(path, 'w'))
        print('chunk of %d: %.0f s' % (len(part), time.time() - t0), flush=True)
    table_out = dict(t, C={f: [list(r) for r in t['C'][f]] for f in t['families']})
    for key, r in done.items():
        j, fi = map(int, key.split())
        table_out['C'][t['families'][fi]][j] = r['C']
    table_out['refit'] = dict(kind=kind, n=N_REAL if kind == 'real' else N_GEN, rows=len(done),
                              not_moved=sorted([r['lk'] for r in done.values() if r['end'] >= r['start']]))
    json.dump(table_out, open(os.path.join(OUT, 'table_%s.json' % ('R' if kind == 'real' else 'G')), 'w'))
    print('%s: %d rows refitted; did not move: %s' % (kind, len(done), table_out['refit']['not_moved']), flush=True)


def phi1(lam):
    return moment_features(lam.double().cpu(), None)[:, 0].numpy()


def threshold():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(81)
    gen = I.shape_pool(2 * N_TH, 81)[:N_TH].double()
    real = real_base(N_TH, 82)
    rows = []
    for lk in TH_GRID:
        g, r = phi1(I.at_interval(gen, 10 ** lk, 0.5)), phi1(I.at_interval(real, 10 ** lk, 0.5))
        v = np.sort(np.concatenate([g, r]))
        cand = np.concatenate([[v[0] - 1e-9], (v[1:] + v[:-1]) / 2, [v[-1] + 1e-9]])
        err = np.array([(g >= c).sum() + (r < c).sum() for c in cand])
        best = np.flatnonzero(err == err.min())
        th = float(cand[best[len(best) // 2]])
        rows.append(dict(lk=lk, theta=th, misclassified=float(err.min() / (len(g) + len(r))), gen_max=float(g.max()), real_min=float(r.min()),
                         gen_median=float(np.median(g)), real_median=float(np.median(r))))
        print('log10 kappa %.2f: theta %.4f, misclassified %.2f%% | generator max %.4f, realistic min %.4f' % (
            lk, th, 100 * rows[-1]['misclassified'], g.max(), r.min()), flush=True)
    json.dump(rows, open(os.path.join(OUT, 'threshold.json'), 'w'), indent=1)


class Theta:
    def __init__(self):
        rows = json.load(open(os.path.join(OUT, 'threshold.json')))
        self.lk, self.th = np.array([r['lk'] for r in rows]), np.array([r['theta'] for r in rows])

    def __call__(self, kappa):
        return np.interp(np.log10(np.asarray(kappa, dtype=float)), self.lk, self.th)


class TabModel(torch.nn.Module):
    """Coefficients from tables: `real` for every spectrum, or, with `gen` and `theta`, `gen` where phi1 < theta(kappa).
    Called as the evaluation tools call a model: m(lam, coeff_only=True)[1] = list of T (B, 13) tensors."""

    def __init__(self, real, gen=None, theta=None):
        super().__init__()
        self.real, self.gen, self.theta = real, gen, theta
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, lam, coeff_only=True, mask=None):
        l64 = lam.double().cpu()
        kappa = l64[:, 0] / l64[:, -1]
        C = self.real(kappa)
        if self.gen is not None:
            g = torch.tensor(phi1(l64) < self.theta(kappa.numpy()))
            if g.any():
                C[g] = self.gen(kappa[g])
        C = C.to(lam.device)
        return None, [C[:, t] for t in range(C.shape[1])], None


def choose_gen():
    tab, G = T.Table(), T.Table(os.path.join(OUT, 'table_G.json'))
    torch.manual_seed(83)
    base = I.shape_pool(2 * N_CHOOSE, 83)[:N_CHOOSE].double()
    lk = np.random.default_rng(84).uniform(0.1, 6.2, N_CHOOSE)
    lam = torch.stack([I.set_kappa(p, 10 ** k) for p, k in zip(base, lk)]) * 0.5
    kappa = torch.tensor(10 ** lk)
    r = FT.ratio(FT.le32(G(kappa), lam).numpy(), FT.le32(tab(kappa), lam).numpy())
    bands = [(0, 2, 'below 1e2'), (2, 3, '1e2 to 1e3'), (3, 4, '1e3 to 1e4'), (4, 5, '1e4 to 1e5'), (5, 7, 'above 1e5')]
    out = dict(median=float(np.median(r)), worse=float((r > 1).mean()),
               bands={b: float(np.median(r[(lk >= lo) & (lk < hi)])) for lo, hi, b in bands}, chosen='G' if np.median(r) < 1 else 'table')
    json.dump(out, open(os.path.join(OUT, 'gen_choice.json'), 'w'), indent=1)
    print('G / table on fresh generator spectra: median %.3f (worse on %.0f%%); per band %s -> generator rows: %s' % (
        out['median'], 100 * out['worse'], json.dumps({k: round(v, 3) for k, v in out['bands'].items()}), out['chosen']), flush=True)


def models():
    tab, R, th = T.Table(), T.Table(os.path.join(OUT, 'table_R.json')), Theta()
    m = {'TAB': TabModel(tab), 'RT': TabModel(R), 'SEL-T': TabModel(R, tab, th)}
    gc = os.path.join(OUT, 'gen_choice.json')
    if os.path.exists(gc) and json.load(open(gc))['chosen'] == 'G':
        m['SEL-G'] = TabModel(R, T.Table(os.path.join(OUT, 'table_G.json')), th)
    return m


def evaluate(sets):
    ms = models()
    path = os.path.join(OUT, 'eval.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    runs = {(n, 0): dict(eps=0.0, kind='plateau', both={'plateau': (m.to(FE.device), F64)}) for n, m in ms.items()}
    FE.ARMS, FE.SEEDS = tuple(ms), [0]
    for s in sets:
        t0 = time.time()
        if s == 'valfam':
            res = VF.errors({n: m.to(FE.device) for n, m in ms.items()})
            R[s] = [dict(name=k, kappa=v[0], err=v[1]) for k, v in res.items()]
        elif s in ('t94', 'heldout'):
            cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
            st1 = json.load(open(os.path.join(T.OUT, 'table_eval.json')))
            stage1 = {r['name']: r for x in ('t94', 'heldout') for r in st1.get(x, [])}
            R[s] = FE.realistic(runs, RD.WORK if s == 't94' else HD.WORK, RD.matrices if s == 't94' else HD.matrices, stage1, cfg_i, s)
        elif s == 'built':
            R[s] = SE.built(runs)
        json.dump(R, open(path, 'w'))
        print('%s done in %.0f s' % (s, time.time() - t0), flush=True)
    report(R, list(ms))


def report(R, names):
    K5 = [1e2, 1e3, 1e4, 1e5, 1e6]
    near = lambda x, k: abs(x / k - 1) < 0.5  # noqa: E731
    L = ['# Plan B: realistic-only table (RT) and family selector (SEL)', '', 'Tool `phase1_logm/tools/step2/realistic_table.py`. '
         'TAB is the current table run through the same code (a check: / table should be 1.00). Medians of per-matrix ratios.', '']
    for kind, fn in (('RT', 'table_R.json'), ('G', 'table_G.json')):
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            rf = json.load(open(p))['refit']
            L.append('- %s: %d row fits on %d spectra each; rows that did not move (log10 κ): %s' % (kind, rf['rows'], rf['n'], rf['not_moved'] or 'none'))
    p = os.path.join(OUT, 'threshold.json')
    if os.path.exists(p):
        th = json.load(open(p))
        L.append('- θ(κ): misclassified %s' % ', '.join('%.2f: %.1f%%' % (r['lk'], 100 * r['misclassified']) for r in th if r['misclassified'] > 0) +
                 ' (0 elsewhere)' if any(r['misclassified'] > 0 for r in th) else '- θ(κ): the mix\'s halves separate at every κ of the grid')
    p = os.path.join(OUT, 'gen_choice.json')
    if os.path.exists(p):
        gc = json.load(open(p))
        L.append('- Generator rows: G / table on fresh generator spectra median %.3f (per band %s): %s chosen' % (
            gc['median'], ', '.join('%s %.2f' % kv for kv in gc['bands'].items()), gc['chosen']))
    if 'valfam' in R:
        L += ['', '## Validation family (12 matrices, dense float32): X / table', '', '| model | ' + ' | '.join('%.0e' % k for k in K5) + ' | κ ≤ 1e4 | all | worse than the table |',
              '|---|' + '---|' * (len(K5) + 3)]
        for n in names:
            q = [(r['kappa'], r['err'][n] / r['err']['table']) for r in R['valfam']]
            L.append('| %s | %s | %.2f | %.2f | %d of %d |' % (n, ' | '.join('%.2f' % np.median([v for x, v in q if near(x, k)]) for k in K5),
                                                         np.median([v for x, v in q if x < 3e4]), np.median([v for _, v in q]), sum(v > 1 for _, v in q), len(q)))
        L += ['', '| matrix | κ | table error | ' + ' | '.join(names) + ' |', '|---|---|---|' + '---|' * len(names)]
        for r in R['valfam']:
            L.append('| %s | %.0e | %.2e | %s |' % (r['name'], r['kappa'], r['err']['table'], ' | '.join('%.2f' % (r['err'][n] / r['err']['table']) for n in names)))
    for s, title in (('t94', 'T94 (25 matrices): the final test'), ('heldout', 'Held-out (13 matrices): the final test')):
        if s not in R:
            continue
        recs = R[s]
        L += ['', '## %s; dense float32; X / table' % title, '', '| model | ' + ' | '.join('%.0e' % k for k in K5) + ' | κ ≤ 1e4 | worse than the table (κ ≤ 1e4) | diverged |',
              '|---|' + '---|' * (len(K5) + 3)]
        for n in names:
            k_ = '%s s0 plateau' % n
            q = [(x['kappa'], x['err'][k_] / x['stage1']['table']) for x in recs]
            L.append('| %s | %s | %.2f | %d of %d | %d |' % (n, ' | '.join('%.2f' % np.median([v for x, v in q if near(x, k)]) for k in K5),
                                                         np.median([v for x, v in q if x < 3e4]), sum(v > 1 for x, v in q if x < 3e4),
                                                         sum(x < 3e4 for x, _ in q), sum(not (x_['err'][k_] <= 1) for x_ in recs)))
        L += ['', 'Chebyshev-PS products to match, per κ (1e2 to 1e6): ' + '; '.join(
            '%s %s' % (n, ', '.join('%.0f' % np.median([x['products'][n][0] for x in recs if near(x['kappa'], k)]) for k in K5)) for n in names) +
            '; table ' + ', '.join('%.0f' % np.median([x['stage1']['products']['table'][0] for x in recs if near(x['kappa'], k)]) for k in K5)]
    if 'built' in R:
        L += ['', '## Built set (10,240 spectra): band median / table; worse than s_1024; below 1e2 the float32-relative target', '',
              '| κ band | ' + ' | '.join(names) + ' | table |', '|---|' + '---|' * (len(names) + 1)]
        for b, r in R['built'].items():
            cells = ['%.2f, %.1f%%%s' % (r['%s s0 plateau' % n]['over_table'], r['%s s0 plateau' % n]['worse'],
                                         ' (target %.1f%%)' % r['%s s0 plateau' % n]['target'] if b.startswith('below') else '') for n in names]
            L.append('| %s | %s | %.1f%%%s |' % (b, ' | '.join(cells), r['table']['worse'], ' (target %.1f%%)' % r['table']['target'] if b.startswith('below') else ''))
    open(os.path.join(OUT, 'realistic_table.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['fit_real', 'fit_gen', 'threshold', 'choose_gen', 'eval', 'report'])
    ap.add_argument('--sets', nargs='+', default=['valfam', 't94', 'heldout', 'built'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.stage == 'fit_real':
        fit_rows('real')
    elif a.stage == 'fit_gen':
        fit_rows('gen')
    elif a.stage == 'threshold':
        threshold()
    elif a.stage == 'choose_gen':
        choose_gen()
    elif a.stage == 'eval':
        evaluate(a.sets)
    else:
        report(json.load(open(os.path.join(OUT, 'eval.json'))), list(models()))


if __name__ == '__main__':
    main()
