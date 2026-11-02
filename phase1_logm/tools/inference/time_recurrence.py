#!/usr/bin/env python
"""Inference cost of the recurrence on a dense matrix (T71, Part A): time on this machine.

A is a dense symmetric n x n matrix, A = Q diag(lambda) Q^T with lambda uniform in [1e-3, 1] and Q a
random orthogonal matrix, built in float64 and cast to the precision measured. The coefficients are
random, of a plausible size: the time does not depend on their values, and the state is normalised
after each step (rms, as the trained models), so nothing overflows. Ten steps, as in step 1.

  1. quadratic: the quadratic recurrence, apply_quadratic_dense (src/utils/logm_utils.py)
  2. linear: a minimal linear step, p1 <- (gamma p3 + eta p2 + alpha p1 + beta A p1) / |c4|,
     p2 <- p1, p3 <- p3 + rho p1, then the rms normalisation: what a dedicated linear implementation
     would cost (today the linear arm runs through the quadratic step with its seven new
     coefficients at zero, so it costs what (1) costs)
  3. products: 10 bare matrix products, X <- A X, the floor
  4. vector: the linear recurrence applied to one vector b, 10 matrix-vector products, P(A) b. Each
     step divides the state by the vectors' own rms, which changes only P's overall scale, since
     the linear recurrence is linear in its state. The quadratic recurrence has no such shortcut:
     its product L R needs both factors as matrices.

Each time is the median of --repeats runs after one warm-up; the four run in turn within each repeat,
so that a drift in the machine's speed falls on all four alike. Before timing, two checks in float64
at the smallest size: (2) equals (1) with the seven new coefficients at zero, and (4) has the
direction of (2) applied to b.

    python phase1_logm/tools/inference/time_recurrence.py [--sizes 256 512 1024 2048 4096] [--repeats 7]
                                                          [--threads N] [--out MD]

The table is printed and written to --out (default phase1_logm/results/inference_time.md).
"""
import argparse
import os
import platform
import statistics
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model.logm_model import COEFF_NAMES, NUM_LINEAR  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402

STEPS = 10


def spd_matrix(n, gen):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    lam = 1e-3 + (1 - 1e-3) * torch.rand(n, generator=gen, dtype=torch.float64)
    return (q * lam) @ q.T


def random_coeffs(gen, linear=False):
    """STEPS tensors of 13 coefficients; c4 kept away from 0, as a trained model's is."""
    out = []
    for _ in range(STEPS):
        c = 0.5 * torch.randn(len(COEFF_NAMES), generator=gen, dtype=torch.float64)
        c[COEFF_NAMES.index('c4')] = 1 + c[COEFF_NAMES.index('c4')].abs()
        if linear:
            c[NUM_LINEAR:] = 0
        out.append(c)
    return out


def rms(p1, p2, p3, n):
    return torch.sqrt(((p1 ** 2).sum() + (p2 ** 2).sum() + (p3 ** 2).sum()) / (3 * n)).clamp_min(1e-30)


def linear_recurrence(A, coeffs_list, eye, b=None):
    """The minimal linear step from the state (A, I, I) for P(A), or (A b, b, b) for P(A) b. One
    product by A per step."""
    n = A.shape[0]
    p1, p2, p3 = (A, eye, eye) if b is None else (A @ b, b, b)
    for c in coeffs_list:
        gamma, eta, alpha, beta, c4, rho = c[:NUM_LINEAR]
        p1, p2, p3 = (gamma * p3 + eta * p2 + alpha * p1 + beta * (A @ p1)) / (c4.abs() + 1e-8), p1, p3 + rho * p1
        s = rms(p1, p2, p3, n)
        p1, p2, p3 = p1 / s, p2 / s, p3 / s
    return p1


def bare_products(A):
    X = A
    for _ in range(STEPS):
        X = A @ X
    return X


def timed(fns, repeats):
    """The median time of each function. They run in turn within each repeat, so that a drift in the
    machine's speed (as it heats up) falls on all of them alike."""
    for fn in fns:
        fn()
    times = [[] for _ in fns]
    for _ in range(repeats):
        for fn, ts in zip(fns, times):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
    return [statistics.median(ts) for ts in times]


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    except Exception:
        pass
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def checks(gen):
    """The two checks of the docstring, in float64 at n = 256: relative differences."""
    A = spd_matrix(256, gen)
    lin = random_coeffs(gen, linear=True)
    eye = torch.eye(256, dtype=torch.float64)
    P_quad, products = apply_quadratic_dense(A, lin)
    P_lin = linear_recurrence(A, lin, eye)
    b = torch.randn(256, generator=gen, dtype=torch.float64)
    v, Pb = linear_recurrence(A, lin, eye, b), P_lin @ b
    return (products, (torch.linalg.norm(P_lin - P_quad) / torch.linalg.norm(P_quad)).item(),
            (torch.linalg.norm(v / v.norm() - Pb / Pb.norm())).item())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sizes', type=int, nargs='+', default=[256, 512, 1024, 2048, 4096])
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--threads', type=int, help='torch threads (default: torch\'s own choice)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'inference_time.md'))
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    gen = torch.Generator().manual_seed(a.seed)

    machine = '%s, %d torch threads (%d logical cores), torch %s, MKL %s, %s' % (
        cpu_name(), torch.get_num_threads(), os.cpu_count(), torch.__version__, torch.backends.mkl.is_available(),
        platform.platform())
    products, d_lin, d_vec = checks(gen)
    lines = ['# Inference time of the recurrence, %d steps (T71, Part A)' % STEPS, '',
             'Machine: %s. Median of %d runs after one warm-up, the four methods in turn within each run; written by '
             '`phase1_logm/tools/inference/time_recurrence.py` on %s.' % (machine, a.repeats, time.strftime('%Y-%m-%d %H:%M')), '',
             'Checks (float64, n = 256): the quadratic applier counts %d matrix products; the minimal linear step '
             'differs from it with the new coefficients at zero by %.1e (relative, Frobenius); the vector version\'s '
             'direction differs from P(A) b by %.1e.' % (products, d_lin, d_vec), '',
             '| n | precision | (1) quadratic | (2) linear | (3) 10 products | (4) vector | (1)/(3) | (2)/(3) | (1)/(2) | (2)/(4) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    print('\n'.join(lines), flush=True)
    for n in a.sizes:
        A64 = spd_matrix(n, gen)
        quad64, lin64, b64 = random_coeffs(gen), random_coeffs(gen, linear=True), torch.randn(n, generator=gen, dtype=torch.float64)
        for dtype, name in ((torch.float64, 'float64'), (torch.float32, 'float32')):
            A, b = A64.to(dtype), b64.to(dtype)
            quad, lin = [c.to(dtype) for c in quad64], [c.to(dtype) for c in lin64]
            eye = torch.eye(n, dtype=dtype)
            t = timed([lambda: apply_quadratic_dense(A, quad), lambda: linear_recurrence(A, lin, eye),
                       lambda: bare_products(A), lambda: linear_recurrence(A, lin, eye, b)], a.repeats)
            row = '| %d | %s | %s | %.2f | %.2f | %.2f | %.0f |' % (
                n, name, ' | '.join(('%.3g s' % x) if x >= 1e-3 else ('%.3g ms' % (1e3 * x)) for x in t),
                t[0] / t[2], t[1] / t[2], t[0] / t[1], t[1] / t[3])
            lines.append(row)
            print(row, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('written', a.out)


if __name__ == '__main__':
    main()
