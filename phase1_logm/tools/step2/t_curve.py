#!/usr/bin/env python
"""The learned method's own curve of products against accuracy, and the penalty-weight comparison (the runs of
10 November evening: T = 6, 15, 20 and penalty weight 1, seeds 8000 and 8100; sessions/tasks/2026-11-10_tonight_runs.md).

Models are read from one or more folders laid out as job_summary/<date>/<name>/ (index.txt "<model file> <run dir>",
<stem>_stdout.log beside each <stem>_plateau_model.pth). Each is tagged by its configuration, read from its log's
Arguments line: "q T<T> w<w> s<seed>", so runs of the same seed with different T or w do not collide (the tag of
kappa_bands.load_models is the seed alone). A recurrence of T steps costs T matrix products (apply_quadratic_dense).

On kappa_bands.py's set (10,240 spectra of dimension 1000, seed 20261110; --per_size adds the training-sizes set):
  1. the curve: per kappa band and configuration (T, w), the median over seeds of the band-median relative Frobenius error
     of log A (lambda_max = 1, as fixed_accuracy.py), and the products Chebyshev on the exact interval (by
     Paterson-Stockmeyer) and ISS-NS (part A's configurations) need to reach that error, for the median matrix of the
     band; the ratio of those products to T;
  2. against s_1024: mean digits over s_1024, and the share of matrices worse than s_1024 and worse than s_11, per band,
     per model (seeds separately), so that w = 1 and w = 0.3 compare at T = 10.

    python phase1_logm/tools/step2/t_curve.py --models DIR [DIR ...] [--out MD] [--per_size N]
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
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2'):
    sys.path.insert(0, os.path.join(ROOT, d))
from model.logm_model import QuadraticBackbone  # noqa: E402
from condition_number import draw  # noqa: E402
import kappa_bands as KB  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import iss_ns as ISS  # noqa: E402

device = KB.device
LN10 = math.log(10)


def load_tagged(folders):
    """{tag: (model, dtype, config)} with tag "q T<T> w<w> s<seed>" (or "l ..." for the linear arm)."""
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
            dtype = torch.float32 if a['dtype'] == 'single' else torch.float64
            m = QuadraticBackbone(T=a['T'], hid_dim=a['hid_dim'], input_dim=a['input_dim'], mlp_block=a['mlp_block'],
                                  transition=a['transition'], state_norm='exact', input_transform=a['input_transform'])
            m.load_state_dict(torch.load(os.path.join(folder, name), map_location='cpu'))
            tag = '%s T%d w%g s%d' % (a['transition'][0], a['T'], a['penalty_weight'], a['seed'])
            if tag in out:
                raise SystemExit('two models with the tag %s (%s)' % (tag, folder))
            out[tag] = (m.to(device=device, dtype=dtype).eval(), dtype, (a['transition'][0], a['T'], a['penalty_weight']))
    return dict(sorted(out.items(), key=lambda kv: (kv[1][2], kv[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-11', 'step2_t_curve.md'))
    ap.add_argument('--large', type=int, default=KB.LARGE)
    ap.add_argument('--iss_configs', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))
    a = ap.parse_args()
    models = load_tagged(a.models)
    configs = sorted({v[2] for v in models.values()})
    print('models:', ', '.join(models), flush=True)
    lam_raw = draw(KB.SEED, a.large, 1000)
    lam = KB.scaled(lam_raw)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    groups = [(KB.band_name(lo, hi), (kappa >= lo) & (kappa < hi)) for lo, hi in KB.BANDS]
    groups = [(g, s) for g, s in groups if int(s.sum())]
    # relative errors and log e per model
    rel = {k: FA.model_errors(m, dt, lam, logn) for k, (m, dt, _) in models.items()}
    loge = {k: KB.model_log_e(m, dt, lam) for k, (m, dt, _) in models.items()}
    ser, s11 = KB.series_log_e(lam, 1024), KB.series_log_e(lam, 11)
    # classical errors on the same matrices
    cl = [p for p in FA.LADDER if p <= FA.CHEB_MAX_P]
    cheb = FA.chebyshev_errors(lam, logn, cl)
    cfg_i = torch.load(a.iss_configs)['cfg_i']
    iss = FA.iss_errors(lam, logn, cfg_i)
    iss_cost = [ISS.cost(*cfg_i[b]) for b in sorted(cfg_i)]

    def products_for(err, costs, sel, t):
        for li, c in enumerate(costs):
            if (err[li, sel] <= t).double().mean().item() >= 0.5:
                return c
        return None

    fmt = lambda c, cap: '> %d' % cap if c is None else str(c)  # noqa: E731
    lines = ['# Step 2: the learned method\'s curve of products against accuracy, and the penalty weight', '',
             'Tool: `phase1_logm/tools/step2/t_curve.py`. Models: %s. Set: %d spectra of dimension 1000 (seed %d). Relative '
             'Frobenius error of log A (lambda_max = 1); a recurrence of T steps costs T products.' % (
                 ', '.join(models), a.large, KB.SEED), '',
             '## 1. The curve: median error per band (median over seeds), and the products Chebyshev and ISS-NS need for it', '',
             '| kappa band | ' + ' | '.join('%s, T = %d, w = %g: error / Chebyshev / ISS-NS' % (
                 'linear' if arm == 'l' else 'quadratic', T, w) for arm, T, w in configs) + ' |',
             '|---|' + '---|' * len(configs)]
    for g, s in groups:
        cells = []
        for cfg in configs:
            ks = [k for k, v in models.items() if v[2] == cfg]
            t = float(np.median([rel[k][s].median().item() for k in ks]))
            pc = products_for(cheb, cl, s, t)
            pi = products_for(iss, iss_cost, s, t)
            cells.append('%.1e / %s / %s' % (t, fmt(pc, FA.CHEB_MAX_P), fmt(pi, 160)))
        lines.append('| %s | %s |' % (g, ' | '.join(cells)))
    lines += ['', 'Each cell: the learned error at T products / the products Chebyshev (true extremes, Paterson-Stockmeyer) '
              'needs to reach it / the products ISS-NS needs.', '',
              '## 2. Against s_1024, per model', '']
    rows = groups + [('all', torch.ones_like(kappa, dtype=torch.bool))]
    for title, cell in [('Mean digits over s_1024', lambda k, s: '%.2f' % (-(loge[k][s] - ser[s]) / LN10).mean().item()),
                        ('Worse than s_1024 (share of the band)',
                         lambda k, s: '%.1f%%' % (100.0 * (loge[k][s] > ser[s]).double().mean().item())),
                        ('Worse than s_11 (matrices)', lambda k, s: '%d' % int((loge[k][s] > s11[s]).sum()))]:
        lines += ['### ' + title, '', '| kappa band | matrices | ' + ' | '.join(models) + ' |', '|---|---|' + '---|' * len(models)]
        for g, s in rows:
            lines.append('| %s | %d | %s |' % (g, int(s.sum()), ' | '.join(cell(k, s) for k in models)))
        lines.append('')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
