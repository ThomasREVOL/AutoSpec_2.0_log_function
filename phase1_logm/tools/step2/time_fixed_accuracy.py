#!/usr/bin/env python
"""Wall time with the accuracy as the target (Oleg, meeting of 10 November; task sessions/tasks/2026-11-10_fixed_accuracy.md,
part 2; results in phase1_logm/results/step2_fixed_accuracy.md).

The same matrices and protocol as time_logm.py (median of --repeats runs after a warm-up, methods in turn within each run;
3 runs for a method whose single run exceeds 20 s). For each n, the target is the learned model's own relative error on
that matrix, e_L = ||L - logm(A)||_F / ||logm(A)||_F; ISS-NS runs at the smallest budget of part A's configurations (i)
that reaches e_L on the matrix (found at the eigenvalues in float64, then checked on the dense matrix). Where the learned
model does not reach 1e-3, ISS-NS is also timed at the smallest budget reaching 1e-3, and the learned model's cell for
that target is "not reached". eigh and logm reach every target (logm is the reference). Chebyshev of log on the exact
interval (the network's information: the true extremes) runs at the smallest product count reaching the target at the
eigenvalues, evaluated by Paterson-Stockmeyer in the Chebyshev basis (cheb_ps.py); its coefficients (FFT), their
decomposition and the evaluation are all inside the timing.

    python phase1_logm/tools/step2/time_fixed_accuracy.py [--sizes 500 1000 2000 4000] [--repeats 7] [--out MD]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from time_recurrence import cpu_name  # noqa: E402
import kappa_bands as KB  # noqa: E402
import iss_ns as ISS  # noqa: E402
import time_logm as TL  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import cheb_ps as CPS  # noqa: E402

GPU = TL.GPU
F64 = torch.float64


def iss_budget_for(lam_s, logn, cfg_i, target):
    """Smallest budget whose configuration reaches the target at the eigenvalues (float64); None if none up to 160."""
    for b in sorted(cfg_i):
        seq, m = cfg_i[b]
        X = ISS.iss_eig(lam_s[None], seq, m, F64).cpu()
        if ((X - torch.log(lam_s[None])) ** 2).sum().sqrt().item() / logn <= target:
            return b
    return None


def cheb_products_for(lam_s, logn, target):
    """Smallest product count p (every integer) at which Chebyshev of degree plan(p) on the exact interval reaches the
    target at the eigenvalues (float64)."""
    for p in range(2, FA.CHEB_MAX_P + 1):
        c = lam_s[None].to(KB.device)
        lo, hi = c[:, -1:], c[:, :1]
        X = FA.clenshaw(c, lo, hi, FA.cheb_coeffs(lo, hi, FA.deg_max(p)))
        if ((X - torch.log(c)) ** 2).sum().sqrt().item() / logn <= target:
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--model', default='q 8200')
    ap.add_argument('--sizes', type=int, nargs='+', default=[500, 1000, 2000, 4000])
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--iss_configs', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_time_fixed_accuracy.md'))
    ap.add_argument('--devices', default='cpu,gpu', help='cpu, gpu or both (a rerun of one device)')
    a = ap.parse_args()
    use_cpu, use_gpu = 'cpu' in a.devices, ('gpu' in a.devices) and GPU is not None
    models = KB.load_models(a.models)
    model, mdt = models[a.model]
    on = {'cpu': TL.copy.deepcopy(model).cpu(), 'cuda': model}
    cfg_i = torch.load(a.iss_configs)['cfg_i']
    gen = torch.Generator().manual_seed(11)                     # as time_logm.py, so the matrices are the same
    lines = ['# Step 2: wall time to reach a given accuracy', '',
             'Tool: `phase1_logm/tools/step2/time_fixed_accuracy.py`, %s. Machine: %s; GPU: %s. Median of %d runs after a '
             'warm-up, methods in turn (3 runs above 20 s). Learned model %s. Matrices as `time_logm.py` (kappa 1e3 to 1e4; '
             'n = 4000: kappa 1.9e5). Target: the learned model\'s own error on the matrix, and 1e-3 where it does not reach '
             'it.' % (time.strftime('%Y-%m-%d %H:%M'), cpu_name(), torch.cuda.get_device_name(0) if GPU else 'none',
                      a.repeats, a.model), '',
             '| n | kappa | target (relative error) | device, dtype | method | products | time | relative error vs logm |',
             '|---|---|---|---|---|---|---|---|']
    notes = []
    for n in a.sizes:
        lam = TL.spectrum(n)
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=F64))
        A64 = (Q * lam) @ Q.T
        A64 = (A64 + A64.T) / 2
        scale = KB.scale_factor(lam[:1].unsqueeze(0), 0.5, torch.Generator().manual_seed(12345)).item()
        x10 = torch.cat([lam[:5], lam[-5:]]).unsqueeze(0) / scale
        lam_s = lam / scale
        logn = torch.log(lam).norm().item()
        L_ref = np.real(scipy.linalg.logm(A64.numpy()))
        nref = np.linalg.norm(L_ref)
        kappa = (lam[0] / lam[-1]).item()

        def rel(L):
            L = L.detach().cpu().double().numpy() if torch.is_tensor(L) else np.asarray(L, dtype=np.float64)
            return np.linalg.norm(np.real(L) - L_ref) / nref

        e_L = rel(TL.learned(on['cpu'], mdt, A64, x10, scale))
        targets = [('learned model\'s error, %.1e' % e_L, e_L)]
        if e_L > 1e-3:
            targets.append(('1e-3 (learned: not reached)', 1e-3))
        for tname, t in targets:
            b = iss_budget_for(lam_s, logn, cfg_i, t)
            cfg = cfg_i[b] if b is not None else None
            pc = cheb_products_for(lam_s, logn, t)
            notes.append('n = %d, target %s: ISS-NS budget %s (%s products); Chebyshev on the exact interval would need %s products.'
                         % (n, tname, b, ISS.cost(*cfg) if cfg else 'not reached', pc if pc is not None else '> %d' % FA.CHEB_MAX_P))
            cases = []
            for dev, dt, dname in (([(torch.device('cpu'), F64, 'CPU, float64')] if use_cpu else []) +
                                   ([(GPU, torch.float32, 'GPU, float32')] if use_gpu else [])):
                Ad = A64.to(device=dev, dtype=dt)
                if t == e_L:
                    cases.append((dname, 'learned', '10', (lambda Ad=Ad, mm=on[dev.type]: TL.learned(mm, mdt, Ad, x10, scale)), dev))
                if cfg is not None:
                    cases.append((dname, 'ISS-NS', str(ISS.cost(*cfg)), (lambda Ad=Ad, cfg=cfg: TL.iss(Ad, cfg, scale)), dev))
                if pc is not None:                   # coefficients (FFT), decomposition and evaluation all timed
                    cases.append((dname, 'Chebyshev, true extremes (PS)', str(pc),
                                  (lambda Ad=Ad, pc=pc: CPS.log_cheb_matrix(Ad, lam[-1].item(), lam[0].item(), pc)), dev))
                if t != e_L:                         # eigh and logm reach every target: timed once, with the first
                    continue
                if dev.type == 'cuda':
                    cases.append((dname, 'eigh (torch)', '-', (lambda Ad=Ad: TL.eigh_torch(Ad)), dev))
                else:
                    cases.append((dname, 'eigh (numpy)', '-', (lambda: TL.eigh_numpy(A64.numpy())), None))
                    cases.append((dname, 'logm (scipy, reference)', '-', (lambda: scipy.linalg.logm(A64.numpy())), None))
            errs = [rel(c[3]()) for c in cases]
            times, reps = TL.timed([c[3] for c in cases], a.repeats, [c[4] for c in cases]) if cases else ([], [])
            for c, tm, r, e in zip(cases, times, reps, errs):
                row = '| %d | %.2g | %s | %s | %s | %s | %s | %.1e |' % (n, kappa, tname, c[0], c[1], c[2],
                                                                     TL.fmt_t(tm) + ('' if r == a.repeats else ' (%d runs)' % r), e)
                lines.append(row)
                print(row, flush=True)
            if t != e_L:
                for dname in ((['CPU, float64'] if use_cpu else []) + (['GPU, float32'] if use_gpu else [])):
                    lines.append('| %d | %.2g | %s | %s | learned | 10 | not reached | %.1e |' % (n, kappa, tname, dname, e_L))
        if GPU:
            torch.cuda.empty_cache()
    lines += [''] + notes
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(notes))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
