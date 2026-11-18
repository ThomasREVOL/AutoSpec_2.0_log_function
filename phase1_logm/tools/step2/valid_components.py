#!/usr/bin/env python
"""Head's addendum to the stage 3 brief (sessions/tasks/2026-11-17_stage3.md, "Addendum after S_table", point 2):
can a pool drawn from the training mix see what S_table lost on the realistic test families? S_table (trained) against
its start (the table at 64 knots), per kappa band, on the two components of WK's mix, drawn fresh (training-side
spectra, never the test families):
  - generator: 1280 spectra of generate_linsolve, dimension 1000 (torch seed 4242), as the trainer's test halves;
  - realistic shapes: 1280 spectra of generate_realistic_matched (the mix's realistic generator, kappa matched to the
    generator at dimension 1000; Generator seed 4343), as the stage 3 trainer's validation pool.
Exact scaling (lambda_max 0.5), float32 recurrence; ratios are medians of per-spectrum error ratios. Also the chosen
table against the start (the one-family start's own cost) for reference.

    python phase1_logm/tools/step2/valid_components.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_eval as FE  # noqa: E402
import coeff_table as T  # noqa: E402
import coeff_table_eval as CTE  # noqa: E402
import netarm_eval as NA  # noqa: E402
from build_logm_spread_init import build  # noqa: E402
from model.logm_planb import load_knots  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.realistic_spectra_matched import generate_realistic_matched  # noqa: E402

F64, F32 = torch.float64, torch.float32
BANDS = [(0, 1e2, 'below 1e2'), (1e2, 1e3, '1e2 to 1e3'), (1e3, 1e4, '1e3 to 1e4'), (1e4, 1e5, '1e4 to 1e5'), (1e5, 1e9, 'above 1e5')]


def main():
    torch.manual_seed(4242)
    gen = generate_linsolve(num_batches=1, batch_size=1280, dim=1000, dtype=F64)[0].double()
    real = generate_realistic_matched(1, 1280, 1000, torch.Generator().manual_seed(4343), device='cpu', dtype=F64)[0].double()
    knots, rec = load_knots()
    start, _, _ = build(rec['family'], knots=knots)
    models = {'start': (NA.E.Called(start.to(device=FE.device, dtype=F32).eval(), 'interval'), F32)}
    for seed in (8000, 8100):
        m, _, _ = NA.model_from_log(NA.J('2026-11-17', 's2n_S_table'), 'step2n_S_table_seed_%d' % seed, 'lbfgs')
        models['S_table s%d' % seed] = (m, F32)
    out = {}
    for part, x in (('generator', gen), ('realistic shapes', real)):
        lam = x / (2 * x[:, :1])
        kappa = (lam[:, 0] / lam[:, -1]).numpy()
        le = {'table': CTE.log_e(T.Table()(torch.tensor(kappa)), lam, F32).numpy()}
        for k, m in models.items():
            C = torch.cat([FE.coeffs(m, c) for c in lam.split(640)])
            le[k] = CTE.log_e(C, lam, F32).numpy()
        out[part] = {}
        print('%s (%d spectra, kappa %.3g to %.3g): median per-spectrum error ratio, per band (spectra)' % (
            part, len(kappa), kappa.min(), kappa.max()))
        for name, num, den in (('S_table s8000 / start', 'S_table s8000', 'start'), ('S_table s8100 / start', 'S_table s8100', 'start'),
                               ('start / chosen table', 'start', 'table')):
            r = np.exp(0.5 * (le[num] - le[den]))
            row = {b: (float(np.median(r[(kappa >= lo) & (kappa < hi)])) if ((kappa >= lo) & (kappa < hi)).any() else None)
                   for lo, hi, b in BANDS}
            row['all'] = float(np.median(r))
            out[part][name] = row
            print('  %-24s %s | all %.2f' % (name, ', '.join('%s %s' % (b, '%.2f' % v if v else '-') for b, v in row.items() if b != 'all'), row['all']))
        print('  spectra per band: %s' % ', '.join('%d' % ((kappa >= lo) & (kappa < hi)).sum() for lo, hi, _ in BANDS))
    json.dump(out, open(os.path.join(T.OUT, 'valid_components.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
