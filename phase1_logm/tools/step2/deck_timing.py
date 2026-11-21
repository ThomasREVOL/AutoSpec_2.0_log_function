#!/usr/bin/env python
"""Tuesday deck, test 1 (item 10): wall time and accuracy of log A by our 10-product recurrence (selector table, table,
WK: the same recurrence, only the coefficients differ), Chebyshev-PS at 10 products, ISS at 10 products, the
eigendecomposition (torch eigh: GPU float32, CPU float64) and scipy logm (CPU).

Input: A = Q diag(lambda) Q^T with one realistic spectrum (realistic_spectrum, Generator seed 7, kappa = 1e3, lambda_max 1)
and a random orthogonal Q (torch seed 11), built in float64 for n = 256 to 8192; batches of 1, 16, 64 at n <= 1024 (the
same spectrum, different Q, so one coefficient set serves the batch). Every method gets the true lambda_min and
lambda_max (both ours and Chebyshev-PS need them; their estimation is not timed). Error: relative Frobenius error of
log A against Q diag(log lambda) Q^T, on the first matrix of the batch.

Stages:
  --prepare  (local: needs job_summary's table files) writes phase1_logm/plan_b/deck_timing_coeffs.json: the spectrum
             seed and kappa, and the coefficients of SEL-G, the table and WK (seed 8000; WK's coefficients for the
             exactly scaled spectrum) for that spectrum.
  (default)  times everything from that file and writes job_summary/2026-11-24/timing_<device>.csv and .md.
Median of 7 runs after one warm-up (time_logm.timed); a case that runs out of memory is reported and skipped.

    python phase1_logm/tools/step2/deck_timing.py --prepare
    python phase1_logm/tools/step2/deck_timing.py [--max_n 8192] [--tag 3090]
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import time_logm as TL  # noqa: E402
import cheb_ps as CP  # noqa: E402
import iss_ns as ISS  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
from model.logm_model import exact_step, rescale_blocks, unpack  # noqa: E402
from utils.realistic_spectra import realistic_spectrum  # noqa: E402
from utils.realistic_spectra_matched import set_kappa  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COEFFS = os.path.join(ROOT, 'phase1_logm', 'plan_b', 'deck_timing_coeffs.json')
OUT = os.path.join(ROOT, 'job_summary', '2026-11-24')
KAPPA, SEED_SPEC, SEED_Q = 1e3, 7, 11
SIZES = [256, 512, 1024, 2048, 4096, 8192]
BATCHES = [1, 16, 64]
F64 = torch.float64


def spectrum(n):
    base = realistic_spectrum(n, torch.Generator().manual_seed(SEED_SPEC)).double()
    return set_kappa(base, KAPPA).double()                 # descending, lambda_max 1


def prepare():
    import realistic_table as RT
    import ft_eval as FE
    out = {'kappa': KAPPA, 'seed_spectrum': SEED_SPEC, 'seed_Q': SEED_Q, 'coeffs': {}}
    for n in SIZES:                                       # the spectrum depends on n: coefficients per n
        lam = (spectrum(n) * 0.5)[None]
        ms = RT.models()
        sel = ms['SEL-G'] if 'SEL-G' in ms else ms['SEL-T']
        wk = [m for _, (m, dt, _, s) in FE.E.load([os.path.join(ROOT, 'job_summary', '2026-11-12', 's2k_WK')], seeds=[8000]).items()][0]
        out['coeffs'][str(n)] = {name: torch.stack(m(lam.to(FE.device, dt_), coeff_only=True)[1], 1)[0].double().cpu().tolist()
                                 for name, m, dt_ in (('selector table', sel.to(FE.device), F64), ('table', ms['TAB'].to(FE.device), F64),
                                                      ('WK', wk, torch.float32))}
    json.dump(out, open(COEFFS, 'w'))
    print('wrote', COEFFS)


def ours(A, C, dtype):
    """The recurrence on a batch (B, n, n) at lambda_max 0.5, exact state; returns log A (B, n, n)."""
    B, n = A.shape[0], A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=dtype)
    As = (A / 2).to(dtype)
    tiny = torch.finfo(dtype).tiny
    zero = torch.zeros((B, 1, 1), device=A.device, dtype=dtype)
    q, logs = (As, eye.expand(B, n, n), eye.expand(B, n, n)), (zero,) * 3

    def mul(L, R):
        Q = L @ R
        return (Q + Q.transpose(-1, -2)) / 2

    for c in C:
        k = {name: v.reshape(()) for name, v in unpack(c.reshape(1, -1)).items()}
        q, logs = exact_step(As, q, logs, k, eye, mul)
        # block norms summed in float32: in float16 the sum of n^2 squares overflows from n = 512 (3090 run, 20 November)
        q, logs = rescale_blocks(q, logs, lambda X: torch.sqrt(((X.float() ** 2).sum((-1, -2), keepdim=True) / n).clamp_min(tiny)).to(dtype))
    # the last multiplication by exp(l1) in float32: in float16 exp(l1) itself overflows (the recurrence runs in dtype)
    return q[0].float() * torch.exp(logs[0].float()) + math.log(2.0) * eye.float()


def cheb(A, a, lo, hi, dtype):
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=dtype)
    Xm = (2 * A.to(dtype) - (lo + hi) * eye) / (hi - lo)
    return CP.evaluate(Xm, a, lambda x, y: x @ y, eye)


def iss(A, cfg, dtype):
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=dtype)
    return ISS.iss_apply(A.to(dtype) / 2, *cfg, lambda x, y: x @ y, eye) + math.log(2.0) * eye


def eigh_log(A):
    w, V = torch.linalg.eigh(A)
    return (V * torch.log(w.clamp_min(torch.finfo(w.dtype).tiny)).unsqueeze(-2)) @ V.transpose(-1, -2)


def run(max_n, tag):
    info = json.load(open(COEFFS))
    cfg10 = torch.load(os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt'))['cfg_i'][10] if os.path.exists(
        os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt')) else ((3,), 9)
    gpu = TL.GPU
    rows = []
    low = [torch.float16, torch.bfloat16]
    for n in [x for x in SIZES if x <= max_n]:
        lam = spectrum(n)
        g = torch.Generator().manual_seed(SEED_Q)
        for B in [b for b in BATCHES if n <= 1024 or b == 1]:
            Q = torch.linalg.qr(torch.randn((B, n, n), generator=g, dtype=F64))[0]
            A64 = (Q * lam) @ Q.transpose(-1, -2)
            Lref = ((Q[0] * torch.log(lam)) @ Q[0].T).numpy()
            nref = np.linalg.norm(Lref)
            err = lambda X: float(np.linalg.norm(X[0].double().cpu().numpy() - Lref) / nref) if torch.isfinite(X[0]).all() else float('inf')  # noqa: E731
            lo, hi = float(lam[-1]), float(lam[0])
            a = CP.decompose(FA.cheb_coeffs(torch.tensor([[lo]], dtype=F64), torch.tensor([[hi]], dtype=F64), CP.plan(10)[0])[0], CP.plan(10)[1])
            cases = []
            if gpu is not None:
                for dt in [torch.float32] + low:
                    try:
                        Ag = A64.to(gpu, dt)
                    except RuntimeError as e:
                        print('n %d batch %d %s: no memory (%s)' % (n, B, dt, e)); continue
                    for name, C in info['coeffs'][str(n)].items():
                        if name != 'selector table' and dt != torch.float32:
                            continue
                        Ct = torch.tensor(C, device=gpu, dtype=dt)
                        cases.append(('GPU', str(dt).split('.')[-1], '%s (10 products)' % name, lambda Ag=Ag, Ct=Ct, dt=dt: ours(Ag, Ct, dt), gpu))
                    ag = [x.to(gpu, dt) if torch.is_tensor(x) else x for x in a] if isinstance(a, list) else a
                    cases.append(('GPU', str(dt).split('.')[-1], 'Chebyshev-PS (10 products)', lambda Ag=Ag, dt=dt, ag=ag: cheb(Ag, ag, lo, hi, dt), gpu))
                    if dt == torch.float32:
                        cases.append(('GPU', 'float32', 'ISS (10 products)', lambda Ag=Ag: iss(Ag, cfg10, torch.float32), gpu))
                        cases.append(('GPU', 'float32', 'eigh (torch)', lambda Ag=Ag: eigh_log(Ag), gpu))
            if B == 1 and n <= 4096:
                Ac = A64.clone()
                cases.append(('CPU', 'float64', 'eigh (torch)', lambda Ac=Ac: eigh_log(Ac), torch.device('cpu')))
                if n <= 2048:
                    An = A64[0].numpy()
                    cases.append(('CPU', 'float64', 'logm (scipy)', lambda An=An: torch.tensor(np.real(scipy.linalg.logm(An)))[None], torch.device('cpu')))
            for dev_name, dt_name, method, fn, dev in cases:
                try:
                    (t,), (r,) = TL.timed([fn], 7, [dev])
                    e = err(fn())
                except RuntimeError as ex:
                    print('n %d batch %d %s %s %s: failed (%s)' % (n, B, dev_name, dt_name, method, str(ex)[:80])); torch.cuda.empty_cache(); continue
                rows.append(dict(device=dev_name, dtype=dt_name, method=method, n=n, batch=B, time_s=t, per_matrix_s=t / B, runs=r, error=e))
                print('%s %-8s %-38s n %5d batch %2d: %.4g s (%.4g s per matrix), error %.2e' % (dev_name, dt_name, method, n, B, t, t / B, e), flush=True)
            del cases
            if gpu is not None:
                torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'timing_%s.csv' % tag), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('GPU:', torch.cuda.get_device_name(0) if gpu is not None else 'none')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--max_n', type=int, default=8192)
    ap.add_argument('--tag', default='local')
    a = ap.parse_args()
    prepare() if a.prepare else run(a.max_n, a.tag)


if __name__ == '__main__':
    main()
