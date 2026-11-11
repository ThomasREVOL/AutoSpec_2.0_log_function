#!/usr/bin/env python
"""Wall time of step 2's learned recurrence against logm, the eigendecomposition route and ISS-NS (head's task B,
10 November), each with its accuracy: cost at a given accuracy (logm is the error reference, not a competitor; decision 5).

From phase1_logm/tools/inference/time_recurrence.py (same protocol: the median of --repeats runs after one warm-up, the
methods in turn within each repeat). A = Q diag(lambda) Q^T, n x n, with lambda a spectrum from generate_linsolve
(condition_number.draw) with kappa between 1e3 and 1e4 (the bulk of the test sets; at sizes where none of 64 draws is in
that band, the one nearest 3e3), Q random orthogonal, built in float64.

Methods, on CPU (torch / numpy / scipy) and on the GPU (torch) where they apply, in float64 and float32:
  - learned: A / (2 est), the network's forward (input: the true 5 largest and 5 smallest eigenvalues of the scaled A,
    computed once outside the timing, as the probe's estimates would be; Q22), apply_quadratic_dense (exact,
    return_scale; 10 products), then X exp(l1) + log(2 est) I. est is simulated (lambda_max u, decision 3); a randomized
    norm estimate, a few matrix-vector products, is not timed;
  - logm: scipy.linalg.logm, CPU, float64 (also the accuracy reference, computed once);
  - eigh: eigendecomposition, then Q diag(log lambda) Q^T (numpy on CPU; torch.linalg.eigh on the GPU);
  - ISS-NS: configuration (i) at --iss_budget products (iss_ns.py's selection), A / (2 est) then log(2 est) I added.
Accuracy: ||L - logm(A)||_F / ||logm(A)||_F. A method whose single run takes more than 20 s is repeated 3 times instead
of --repeats (noted in the table).
Caveat (10 November): a GPU case timed right after scipy's logm runs 4 to 13 times slower (MKL threads spinning, or the
GPU clocking down while logm runs alone). Here logm is followed by CPU cases, so the GPU rows are not affected; keep it
that way, or time the GPU cases as their own group (time_fixed_accuracy.py --devices gpu, real_matrices.py).

    python phase1_logm/tools/step2/time_logm.py [--sizes 500 1000 2000 4000] [--repeats 7] [--iss_budget B] [--out MD]
"""
import argparse
import copy
import math
import os
import statistics
import sys
import time

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
from condition_number import draw  # noqa: E402
from time_recurrence import cpu_name  # noqa: E402
import kappa_bands as KB  # noqa: E402
import iss_ns as ISS  # noqa: E402

GPU = torch.device('cuda') if torch.cuda.is_available() else None


def spectrum(n, seed=20261130):
    lam = draw(seed, 64, n)
    kappa = lam[:, 0] / lam[:, -1]
    inside = torch.nonzero((kappa >= 1e3) & (kappa < 1e4))
    # the first in the band; otherwise (large n, whose kappa is larger) the one nearest 3e3 in log
    i = int(inside[0]) if inside.numel() else int(torch.argmin((torch.log10(kappa) - math.log10(3e3)).abs()))
    return lam[i]


def sync(dev):
    if dev is not None and dev.type == 'cuda':
        torch.cuda.synchronize()


def learned(model, mdt, A, x10, scale):
    """log A from the dense matrix: the network's coefficients from x10 (the scaled spectrum's extremes), then the
    recurrence on A / scale."""
    with torch.no_grad():
        _, coeffs, _ = model(x10.to(device=A.device, dtype=mdt), coeff_only=True)
        X, l1, _ = apply_quadratic_dense(A / scale, [c[0].to(A.dtype) for c in coeffs], state_norm='exact', return_scale=True)
        eye = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
        return X * torch.exp(l1) + math.log(scale) * eye


def iss(A, cfg, scale):
    seq, m = cfg
    eye = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    with torch.no_grad():
        return ISS.iss_apply(A / scale, seq, m, lambda x, y: x @ y, eye) + math.log(scale) * eye


def eigh_torch(A):
    w, V = torch.linalg.eigh(A)
    return (V * torch.log(w)) @ V.T


def eigh_numpy(A):
    w, V = np.linalg.eigh(A)
    return (V * np.log(w)) @ V.T


def timed(fns, repeats, dev_of):
    """Median time of each function, the functions in turn within each repeat, after one warm-up each. A function
    whose warm-up takes more than 20 s gets 3 repeats."""
    warm = []
    for fn, dev in zip(fns, dev_of):
        t = time.perf_counter()
        fn()
        sync(dev)
        warm.append(time.perf_counter() - t)
    reps = [3 if w > 20 else repeats for w in warm]
    times = [[] for _ in fns]
    for r in range(max(reps)):
        for k, (fn, dev) in enumerate(zip(fns, dev_of)):
            if r >= reps[k]:
                continue
            t = time.perf_counter()
            fn()
            sync(dev)
            times[k].append(time.perf_counter() - t)
    return [statistics.median(ts) for ts in times], reps


def fmt_t(x):
    return ('%.3g s' % x) if x >= 1e-1 else ('%.3g ms' % (1e3 * x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'))
    ap.add_argument('--model', default='q 8200')
    ap.add_argument('--sizes', type=int, nargs='+', default=[500, 1000, 2000, 4000])
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--iss_budget', type=int, default=None)
    ap.add_argument('--iss_configs', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_timing.md'))
    a = ap.parse_args()
    models = KB.load_models(a.models)
    model, mdt = models[a.model]
    on = {'cpu': copy.deepcopy(model).cpu(), 'cuda': model}           # one copy per device, so the forward stays local
    cfg = None
    if a.iss_budget is not None:
        cfg = torch.load(a.iss_configs)['cfg_i'][a.iss_budget]
    gen = torch.Generator().manual_seed(11)
    machine = '%s, %d torch threads, torch %s; GPU: %s' % (cpu_name(), torch.get_num_threads(), torch.__version__,
                                                          torch.cuda.get_device_name(0) if GPU else 'none')
    lines = ['# Step 2: wall time against logm', '',
             'Tool: `phase1_logm/tools/step2/time_logm.py`, %s. Machine: %s. Median of %d runs after one warm-up, the '
             'methods in turn within each run (3 runs for a method whose single run exceeds 20 s). Learned model: %s. '
             'Spectra with kappa from 1e3 to 1e4. Relative error: ||L - logm(A)||_F / ||logm(A)||_F, logm in float64.'
             % (time.strftime('%Y-%m-%d %H:%M'), machine, a.repeats, a.model), '']
    if cfg is not None:
        lines.append('ISS-NS: configuration (i) at %d products: roots %s, %d series terms (%d products).'
                     % (a.iss_budget, ', '.join(map(str, cfg[0])) or '(none)', cfg[1], ISS.cost(*cfg)))
        lines.append('')
    lines += ['| n | kappa | method | device | precision | time | runs | relative error |', '|---|---|---|---|---|---|---|---|']
    for n in a.sizes:
        lam = spectrum(n)
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        A64 = (Q * lam) @ Q.T
        A64 = (A64 + A64.T) / 2
        scale = KB.scale_factor(lam[:1].unsqueeze(0), 0.5, torch.Generator().manual_seed(12345)).item()
        x10 = torch.cat([lam[:5], lam[-5:]]).unsqueeze(0) / scale
        t0 = time.perf_counter()
        L_ref = np.real(scipy.linalg.logm(A64.numpy()))
        print('n = %d: logm reference %.1f s' % (n, time.perf_counter() - t0), flush=True)
        nref = np.linalg.norm(L_ref)
        A64np = A64.numpy()
        cases = []                       # (method, device, precision, fn, device for sync)
        cases.append(('logm (scipy)', 'CPU', 'float64', lambda: scipy.linalg.logm(A64np), None))
        for dt, dname in ((torch.float64, 'float64'), (torch.float32, 'float32')):
            Anp = A64np.astype(np.float64 if dt == torch.float64 else np.float32)
            cases.append(('eigh (numpy)', 'CPU', dname, (lambda Anp=Anp: eigh_numpy(Anp)), None))
            for dev in ([torch.device('cpu')] + ([GPU] if GPU else [])):
                Ad = A64.to(device=dev, dtype=dt)
                dn = 'GPU' if dev.type == 'cuda' else 'CPU'
                if dev.type == 'cuda':
                    cases.append(('eigh (torch)', dn, dname, (lambda Ad=Ad: eigh_torch(Ad)), dev))
                cases.append(('learned (10 products)', dn, dname, (lambda Ad=Ad, mm=on[dev.type]: learned(mm, mdt, Ad, x10, scale)), dev))
                if cfg is not None:
                    cases.append(('ISS-NS (%d products)' % ISS.cost(*cfg), dn, dname, (lambda Ad=Ad: iss(Ad, cfg, scale)), dev))
        errs = []
        for c in cases:
            L = c[3]()
            L = L.detach().cpu().double().numpy() if torch.is_tensor(L) else np.asarray(L, dtype=np.float64)
            errs.append(np.linalg.norm(np.real(L) - L_ref) / nref)
        times, reps = timed([c[3] for c in cases], a.repeats, [c[4] for c in cases])
        kappa = (lam[0] / lam[-1]).item()
        for c, t, r, e in zip(cases, times, reps, errs):
            row = '| %d | %.2g | %s | %s | %s | %s | %d | %.1e |' % (n, kappa, c[0], c[1], c[2], fmt_t(t), r, e)
            lines.append(row)
            print(row, flush=True)
        if GPU:
            torch.cuda.empty_cache()
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
