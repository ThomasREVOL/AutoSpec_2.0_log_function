#!/usr/bin/env python
"""The margin of the range threshold tau (step 2's degeneration log and optional hinge; DESIGN_STEP2_draft section 5)
on the healthy step 1 models, before any use of the hinge (head, 9 November).

R_t = log10( max_i |q_t(lambda_i)| / low_i |q_t(lambda_i)| ) per matrix and step (src/utils/logm_loss.py,
state_ranges), on the states q_t = p1 after step t of run_exact, in float64. Three variants:
  - 'q, min': the definition the step 2 trainer logs;
  - 'q, 10%': the 10% quantile instead of the minimum (robust to a root of the polynomial on an eigenvalue);
  - 'q lambda, min': the step 1 measure of 8 November (step1_warmup.md), on q_t times lambda.
Per model, the largest R_t over steps and spectra, and the 99.9th percentile over spectra of max_t R_t; then the same for
the two wrecked no-warm-up runs (seeds 8300 and 8500 of q1300_inlog_w0001), to show the separation.

Spectra: generate_linsolve at dimension 1000 (512) and at the five training sizes (128 each), scaled as in step 1
(divided by lambda_max times a factor in [1/1.75, 1.75]).

    python phase1_logm/tools/step2/range_margin.py [--out MD]
"""
import argparse
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.logm_loss import state_ranges  # noqa: E402
from model.logm_model import run_exact  # noqa: E402
import matrix_product_baselines as M  # noqa: E402

JS = os.path.join(ROOT, 'job_summary')
DIRS = ['2026-11-04/q1300_exact', '2026-11-05/q1300_neu1', '2026-11-06/q1300_inlog', '2026-11-06/q1300_inlog_neu03',
        '2026-11-06/q1300_k1e3', '2026-11-06/q1300_h64', '2026-11-06/q1300_neu03', '2026-11-07/q1300_inlog',
        '2026-11-07/q1300_inlog_neu03', '2026-11-08/q1300_inlog_w0001']
UNHEALTHY = ('inlog_neu03_seed_8100', 'w0001_seed_8300', 'w0001_seed_8500')   # stuck, and the two wrecked runs
VARIANTS = [('q, min', False, 0.0), ('q, 10%', False, 0.1), ('q lambda, min', True, 0.0)]


def spectra(seed=20261109):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sets = []
    for n, count in [(1000, 512)] + [(n, 128) for n in (100, 200, 500, 1000, 2000)]:
        s = generate_linsolve(num_batches=1, batch_size=count, dim=n, dtype=torch.float64).reshape(-1, n)
        f = torch.exp((torch.rand(s.shape[0], 1, generator=gen, dtype=torch.float64) * 2 - 1) * torch.log(torch.tensor(1.75, dtype=torch.float64)))
        sets.append(s / (s[:, :1] * f))
    return sets


def ranges(model, sets):
    """max_t R_t per spectrum, per variant, and the per-step maximum over spectra."""
    per = {v[0]: [] for v in VARIANTS}
    steps = {v[0]: None for v in VARIANTS}
    for lam in sets:
        mask = torch.ones_like(lam)
        with torch.no_grad():
            _, coeffs, _ = model(lam, coeff_only=True)
            _, _, states = run_exact(lam, coeffs, mask)
        for name, times_lam, q in VARIANTS:
            st = [s * lam for s in states] if times_lam else states
            R = state_ranges(st, mask, q)
            per[name].append(R.max(dim=1).values)
            m = R.max(dim=0).values
            steps[name] = m if steps[name] is None else torch.maximum(steps[name], m)
    return {k: torch.cat(v) for k, v in per.items()}, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(JS, '2026-11-09', 'step2_range_margin.md'))
    a = ap.parse_args()
    sets = spectra()
    models = {}
    for d in DIRS:
        for name, (m, tr) in M.load_models([os.path.join(JS, d)]).items():
            if tr == 'quadratic' and m.state_norm == 'exact':
                models[name.replace('_plateau_model', '').replace('quadratic_e1300_', '')] = m.double()
    lines = ['# Step 2: the margin of tau on the step 1 models (range_margin.py)', '',
             '%d models; %d spectra (512 at dimension 1000, 128 at each training size). Per model: the largest R_t over '
             'steps and spectra, and the 99.9th percentile over spectra of max_t R_t.' % (len(models), sum(len(s) for s in sets)), '']
    head = '| model | ' + ' | '.join('%s: max, 99.9%%' % v[0] for v in VARIANTS) + ' |'
    lines += [head, '|---|' + '---|' * len(VARIANTS)]
    healthy = {v[0]: [] for v in VARIANTS}
    step_max = {v[0]: None for v in VARIANTS}
    for name, m in models.items():
        per, steps = ranges(m, sets)
        cells = []
        for v in VARIANTS:
            x = per[v[0]]
            cells.append('%.1f, %.1f' % (x.max().item(), torch.quantile(x, 0.999).item()))
            if not any(u in name for u in UNHEALTHY):
                healthy[v[0]].append(x.max().item())
                step_max[v[0]] = steps[v[0]] if step_max[v[0]] is None else torch.maximum(step_max[v[0]], steps[v[0]])
        lines.append('| %s%s | %s |' % (name, ' (not healthy)' if any(u in name for u in UNHEALTHY) else '', ' | '.join(cells)))
    lines += ['', '## Over the %d healthy models' % len(healthy[VARIANTS[0][0]]), '',
              '| variant | largest R_t over all | its median over models | largest R_t per step (steps 1 to 10) |', '|---|---|---|---|']
    for v in VARIANTS:
        h = torch.tensor(healthy[v[0]])
        lines.append('| %s | %.1f | %.1f | %s |' % (v[0], h.max().item(), h.median().item(), ', '.join('%.1f' % s for s in step_max[v[0]].tolist())))
    lines.append('')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
