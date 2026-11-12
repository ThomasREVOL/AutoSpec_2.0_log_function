#!/usr/bin/env python
"""Evaluation of the realistic-training runs (arms A, B, C1, C2; phase1_logm/results/step2_realistic_training.md,
hypotheses 1 to 7), against s2_first at the same seeds.

Models are read from folders laid out as job_summary/<date>/<name>/ (index.txt "<model file> <run dir>", <stem>_stdout.log
beside each <stem>_plateau_model.pth). The arm is read from each log's Arguments line:
  A  realistic share 0.5, input extremes;  B  realistic share 0.5, input interval;
  C1 realistic share 0, moments K > 0;     C2 realistic share 0.5, moments K > 0.
A moment model is a MomentBackbone (src/model/logm_moments.py). Each model is called as its trainer calls it: the full
scaled spectrum, the interval (lambda_max x5, lambda_min x5) for B, the moments log(tr(A^k)/n) from the exact eigenvalues
(no Hutchinson noise). The baseline s2_first (seeds as given by --seeds) is evaluated with its input as trained ("s2")
and with the interval input ("s2int", T94's post-hoc variant).

1. Built set (kappa_bands.py's 10,240 spectra of dimension 1000, seed 20261110): per kappa band and arm, the median over
   seeds of the band-median relative Frobenius error of log A (lambda_max = 1), and the products Chebyshev with the true
   extremes (Paterson-Stockmeyer) needs to reach it; per model, the mean digits over s_1024 and the share worse than
   s_1024.
2. T94's 25 realistic dense matrices (realistic_dense.py's bases, job_summary/2026-11-11/realistic_dense/*.npy; ridge to
   kappa 1e2 ... 1e6, divided by lambda_max; u seeded by the matrix's name, as T94): per matrix and model, the relative
   Frobenius error of log A by the dense recurrence (float32), against Q diag(log lambda) Q^T in float64 (T94 checked it
   against scipy logm); divergences (error above 1); per arm, the median over seeds, and the products Chebyshev and ISS-NS
   need to reach it.

    python phase1_logm/tools/step2/step2r_eval.py --models job_summary/<date>/s2r_A job_summary/<date>/s2r_B ...
           [--baseline job_summary/2026-11-10/s2_first] [--out MD] [--json JSON] [--large N]
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import QuadraticBackbone  # noqa: E402
from model.logm_features import FEATURES  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
from condition_number import draw  # noqa: E402
import kappa_bands as KB  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import realistic_dense as RD  # noqa: E402

F64 = torch.float64
device = KB.device
LN10 = math.log(10)
ARMS = ['s2', 's2int', 'A', 'B', 'C1', 'C2', 'Q', 'R']     # Q, R: quantile and Ritz inputs (train_logm_step2f.py)


class Called(torch.nn.Module):
    """A trained model called as its trainer calls it (network_input of train_logm_step2r.py), so that the tools of
    fixed_accuracy.py and kappa_bands.py (model(c, coeff_only=True)) apply unchanged."""

    def __init__(self, m, mode):
        super().__init__()
        self.m, self.mode = m, mode

    def forward(self, lam, coeff_only=True, mask=None):
        x = lam
        if self.mode == 'interval':
            x = lam.clone()
            x[:, :5] = lam[:, :1]
            x[:, -5:] = lam[:, -1:]
        return self.m(lam, model_input=x, coeff_only=True, mask=mask)


def arm_of(a):
    share, mode, K = a.get('realistic_share', 0), a.get('input_mode', 'extremes'), a.get('moments', 0)
    if a.get('features') in ('quantiles', 'ritz'):
        return 'Q' if a['features'] == 'quantiles' else 'R'
    if K:
        return 'C1' if share == 0 else 'C2'
    if share == 0:
        return 's2int' if mode == 'interval' else 's2'
    return 'B' if mode == 'interval' else 'A'


def load(folders, seeds=None, baseline=False):
    """{tag "<arm> s<seed>": (Called model, dtype, arm, seed)}."""
    out = {}
    for folder in folders:
        with open(os.path.join(folder, 'index.txt')) as f:
            names = [line.split(maxsplit=1)[0] for line in f if line.strip()]
        for name in names:
            stem = name[:-len('_plateau_model.pth')]
            with open(os.path.join(folder, stem + '_stdout.log')) as f:
                head = [next(f) for _ in range(3)]
            if not head[0].startswith('=====> Step 2 trainer'):
                raise SystemExit('%s/%s is not a step 2 log' % (folder, stem))
            a = json.loads(re.search(r'Arguments: (\{.*\})', head[1]).group(1))
            if a['transition'] != 'quadratic' or (seeds and a['seed'] not in seeds):
                continue
            dtype = torch.float32 if a['dtype'] == 'single' else F64
            kw = dict(hid_dim=a['hid_dim'], input_dim=a['input_dim'], mlp_block=a['mlp_block'], transition=a['transition'],
                      state_norm='exact', input_transform=a['input_transform'])
            cls = FEATURES[a.get('features', 'moments')]
            m = cls(T=a['T'], n_moments=a['moments'], **kw) if a.get('moments') else QuadraticBackbone(T=a['T'], **kw)
            m.load_state_dict(torch.load(os.path.join(folder, name), map_location='cpu'))
            m = m.to(device=device, dtype=dtype).eval()
            arms = [arm_of(a)]
            if baseline:
                arms = ['s2', 's2int']
            for arm in arms:
                mode = 'interval' if arm in ('B', 's2int') else a.get('input_mode', 'extremes')
                tag = '%s s%d' % (arm, a['seed'])
                if tag in out:
                    raise SystemExit('two models with the tag %s (%s)' % (tag, folder))
                out[tag] = (Called(m, mode).eval(), dtype, arm, a['seed'])
    return out


def built(models, num):
    lam_raw = draw(KB.SEED, num, 1000)
    lam = KB.scaled(lam_raw)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    groups = [(KB.band_name(lo, hi), (kappa >= lo) & (kappa < hi)) for lo, hi in KB.BANDS]
    groups = [(g, s) for g, s in groups if int(s.sum())]
    rel = {k: FA.model_errors(m, dt, lam, logn) for k, (m, dt, _, _) in models.items()}
    loge = {k: KB.model_log_e(m, dt, lam) for k, (m, dt, _, _) in models.items()}
    ser = KB.series_log_e(lam, 1024)
    cl = [p for p in FA.LADDER if p <= FA.CHEB_MAX_P]
    cheb = FA.chebyshev_errors(lam, logn, cl)

    def cheb_for(sel, t):
        for li, c in enumerate(cl):
            if (cheb[li, sel] <= t).double().mean().item() >= 0.5:
                return c
        return None

    out = {'bands': {}, 'per_model': {}}
    for g, s in groups:
        row = {'matrices': int(s.sum())}
        for arm in ARMS:
            ks = [k for k, v in models.items() if v[2] == arm]
            if ks:
                t = float(np.median([rel[k][s].median().item() for k in ks]))
                row[arm] = dict(error=t, cheb=cheb_for(s, t))
        out['bands'][g] = row
    for g, s in groups + [('all', torch.ones_like(kappa, dtype=torch.bool))]:
        out['per_model'][g] = {k: dict(digits=(-(loge[k][s] - ser[s]) / LN10).mean().item(),
                                       worse=100.0 * (loge[k][s] > ser[s]).double().mean().item()) for k in models}
    return out


def realistic(models, work):
    cfg_i = torch.load(RD.ISS_CONFIGS)['cfg_i']
    t94 = {r['name']: r for r in json.load(open(os.path.join(work, 'eval.json')))['results']}
    results, cache = [], {}
    for name, base, lam_r in RD.matrices(work):
        if base not in cache:
            C = np.load(os.path.join(work, base + '.npy'))
            C = (C + C.T) / 2
            w, V = np.linalg.eigh(C)
            cache = {base: (C, np.clip(w, 0, None), V)}
        C, w, V = cache[base]
        n = C.shape[0]
        top = w.max() + lam_r
        A = (C + lam_r * np.eye(n)) / top
        lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
        kappa = (lam_n[0] / lam_n[-1]).item()
        L_ref = (V * np.log((w + lam_r) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        logn = torch.log(lam_n).norm().item()
        scale = RD.u_scale(name, 1.0)
        lam_s = lam_n / scale
        Ad32 = torch.tensor(A / scale, device=device, dtype=torch.float32)
        errs = {}
        for tag, (m, mdt, _, _) in models.items():
            with torch.no_grad():
                _, coeffs, _ = m(lam_s[None].to(device=device, dtype=mdt), coeff_only=True)
                X, l1, _ = apply_quadratic_dense(Ad32, [c_[0] for c_ in coeffs], state_norm='exact', return_scale=True)
                L = (X.double() * torch.exp(l1.double())).cpu().numpy() + math.log(scale) * np.eye(n)
            errs[tag] = float(np.linalg.norm(L - L_ref) / nref) if np.isfinite(L).all() else float('inf')
        med = {arm: float(np.median([e for t, e in errs.items() if models[t][2] == arm]))
               for arm in ARMS if any(v[2] == arm for v in models.values())}
        prods = dict(zip(med, RD.products(lam_s, lam_n, logn, cfg_i, list(med.values()))))
        r = dict(name=name, base=base, n=n, kappa=kappa, top5=float(lam_n[4] / lam_n[0]), errors=errs, median=med,
                 products={k: [p[0], p[1]] for k, p in prods.items()},
                 t94={k: v for k, v in t94[name]['errors'].items() if ' T10 ' in k} if name in t94 else {},
                 t94_int={k: v for k, v in t94[name]['errors_int'].items() if ' T10 ' in k} if name in t94 else {})
        results.append(r)
        print('%-22s kappa %.2g | %s' % (name, kappa, ' | '.join('%s %.1e' % (k, v) for k, v in med.items())), flush=True)
    return results


def report(models, B, R, out_md):
    arms = [a for a in ARMS if any(v[2] == a for v in models.values())]
    fmt = lambda c: '-' if c is None else str(c)  # noqa: E731
    e_fmt = lambda e: ('**%.1e**' if e > 1 else '%.1e') % e  # noqa: E731
    L = ['# Step 2 trained on realistic spectrum shapes: evaluation', '',
         'Tool: `phase1_logm/tools/step2/step2r_eval.py`. Models: %s. s2 = s2_first as trained, s2int = s2_first with the '
         'interval input (T94\'s post-hoc variant). Moments from the exact eigenvalues.' % ', '.join(models), '',
         '## 1. Built set (dimension 1000): median error per band (median over seeds), and the products Chebyshev with the '
         'true extremes (PS) needs for it', '',
         '| kappa band | matrices | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for g, row in B['bands'].items():
        L.append('| %s | %d | %s |' % (g, row['matrices'], ' | '.join(
            '%.1e / %s' % (row[a]['error'], fmt(row[a]['cheb'])) if a in row else '-' for a in arms)))
    for key, title, f in [('digits', 'Mean digits over s_1024, per model', '%.2f'), ('worse', 'Worse than s_1024 (share), per model', '%.1f%%')]:
        L += ['', '### ' + title, '', '| kappa band | ' + ' | '.join(models) + ' |', '|---|' + '---|' * len(models)]
        for g, row in B['per_model'].items():
            L.append('| %s | %s |' % (g, ' | '.join(f % row[k][key] for k in models)))
    L += ['', '## 2. T94\'s realistic dense matrices: relative error of log A (dense recurrence, float32; bold above 1)', '',
          '| matrix | kappa | l5/lmax | ' + ' | '.join(models) + ' |', '|---|---|---|' + '---|' * len(models)]
    for r in R:
        L.append('| %s | %.2g | %.3f | %s |' % (r['name'], r['kappa'], r['top5'], ' | '.join(e_fmt(r['errors'][k]) for k in models)))
    L += ['', '### Divergences (error above 1), models x matrices', '', '| arm | kappa <= 1e5 | kappa 1e6 | all |', '|---|---|---|---|']
    for a in arms:
        ks = [k for k in models if models[k][2] == a]
        lo = sum(r['errors'][k] > 1 for r in R for k in ks if r['kappa'] < 3e5)
        hi = sum(r['errors'][k] > 1 for r in R for k in ks if r['kappa'] >= 3e5)
        nlo = sum(1 for r in R if r['kappa'] < 3e5) * len(ks)
        nhi = sum(1 for r in R if r['kappa'] >= 3e5) * len(ks)
        L.append('| %s | %d of %d | %d of %d | %d of %d |' % (a, lo, nlo, hi, nhi, lo + hi, nlo + nhi))
    L += ['', '### Median over seeds, and the products Chebyshev (true extremes, PS) / ISS-NS need for it', '',
          '| matrix | kappa | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for r in R:
        L.append('| %s | %.2g | %s |' % (r['name'], r['kappa'], ' | '.join(
            '%s: %s / %s' % (e_fmt(r['median'][a]), fmt(r['products'][a][0]), fmt(r['products'][a][1])) for a in arms)))
    L += ['', '### Median over the matrices of the per-matrix arm medians, and ratios', '', '| arm | kappa <= 1e5 | kappa 1e6 | all |', '|---|---|---|---|']
    for a in arms:
        v = lambda sel: float(np.median([r['median'][a] for r in R if sel(r)]))  # noqa: E731
        L.append('| %s | %.1e | %.1e | %.1e |' % (a, v(lambda r: r['kappa'] < 3e5), v(lambda r: r['kappa'] >= 3e5), v(lambda r: True)))
    pairs = [('A', 's2int'), ('A', 'B'), ('C2', 'A'), ('C1', 's2'), ('B', 's2int'), ('Q', 'B'), ('R', 'B'), ('Q', 's2int'), ('R', 's2int')]
    L += ['', 'Per-matrix ratio of arm medians (first / second): median and range over the matrices at kappa <= 1e5.', '',
          '| pair | median | min | max |', '|---|---|---|---|']
    for x, y in pairs:
        if x in arms and y in arms:
            q = [r['median'][x] / r['median'][y] for r in R if r['kappa'] < 3e5 and math.isfinite(r['median'][x] / r['median'][y])]
            if q:
                L.append('| %s / %s | %.2f | %.2f | %.2f |' % (x, y, float(np.median(q)), min(q), max(q)))
    chk = []
    for r in R:
        for k, (_, _, arm, seed) in models.items():
            ref = r['t94'] if arm == 's2' else r['t94_int'] if arm == 's2int' else {}
            y = ref.get('q T10 w0.3 s%d' % seed)
            if y is not None and y < 1:
                chk.append(abs(r['errors'][k] / y - 1))
    if chk:
        L += ['', 'Check: s2 and s2int here against T94\'s eval.json, per seed (non-divergent pairs): largest relative difference '
              '%.0e.' % max(chk)]
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--baseline', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[8000, 8100])
    ap.add_argument('--work', default=RD.WORK)
    ap.add_argument('--large', type=int, default=KB.LARGE)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-12', 'step2r_eval.md'))
    ap.add_argument('--skip_built', action='store_true')
    a = ap.parse_args()
    models = load([a.baseline], seeds=a.seeds, baseline=True)
    models.update(load(a.models, seeds=a.seeds))
    models = dict(sorted(models.items(), key=lambda kv: (ARMS.index(kv[1][2]), kv[1][3])))
    print('models:', ', '.join(models), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    B = {'bands': {}, 'per_model': {}} if a.skip_built else built(models, a.large)
    R = realistic(models, a.work)
    with open(a.out[:-3] + '.json', 'w') as f:
        json.dump(dict(built=B, realistic=R), f, indent=1)
    report(models, B, R, a.out)


if __name__ == '__main__':
    main()
