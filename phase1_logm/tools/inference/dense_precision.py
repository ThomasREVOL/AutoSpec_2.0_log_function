#!/usr/bin/env python
"""Precision of the recurrence on dense matrices (T71, Part B): float64 and float32 against the
eigenvalue result.

Training evaluates the polynomial eigenvalue by eigenvalue, so it never sees the rounding of the
matrix products. Here each model is applied to dense matrices A = Q diag(lambda) Q^T, Q a random
orthogonal matrix, built in float64:
  - the coefficients: the model's for lambda, computed in float64 (the float32 runs use the same
    coefficients cast to float32, so that only the recurrence's rounding is measured);
  - P_eig = Q diag(p(lambda)) Q^T, p from the eigenvalue forward (run_recurrence) in float64;
  - P from apply_quadratic_dense (src/utils/logm_utils.py) on A, in float64 and in float32.
Reported per model and precision, the median and worst over the matrices of
  - ||P - P_eig||_F / ||P_eig||_F;
  - |r_dense - r_eig|: r is the step 1 residual max |1 - mu / max |mu||, with mu the eigenvalues of A P
    (computed in float64 from the dense P) for r_dense, and mu = lambda p(lambda) for r_eig.

Test spectra: the trainer's generator (generate_linsolve), --per-size spectra at each training size
(100, 200, 500, 1000, 2000), each divided by the sketched norm estimate aq_norm with the trainer's
sketch sizes (10 and 40), as its held-out evaluation does. Every model sees the same matrices.

Models: the .pth files in --models, named like quadratic_e400_seed_8000_plateau_model.pth. T,
input_dim and the coefficient block are read from the weights; the state norm from the cluster path
in index.txt beside them ('rms' if absent).

    python phase1_logm/tools/inference/dense_precision.py [--models DIR] [--per-size 4] [--out MD]

The tables are printed and written to --out (default phase1_logm/results/inference_precision.md),
every matrix's numbers to the same name with .csv.
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model.logm_model import QuadraticBackbone  # noqa: E402
from model.model import aq_norm  # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve  # noqa: E402
from utils.logm_utils import apply_quadratic_dense  # noqa: E402

SIZES = [100, 200, 500, 1000, 2000]   # the trainer's training sizes (train_data_type mixed)
SKETCH_DIM = 10                        # the launcher's --sketch_dim


def test_matrices(per_size, gen):
    """(size, normalised spectrum, Q) for per_size spectra at each training size, in float64."""
    out = []
    for d in SIZES:
        spectra = generate_linsolve(num_batches=1, batch_size=per_size, dim=d, dtype=torch.float64).reshape(-1, d)
        proj = (torch.randn(d, SKETCH_DIM, generator=gen, dtype=torch.float64) / np.sqrt(SKETCH_DIM)).expand(per_size, -1, -1)
        theta = (torch.randn(d, 4 * SKETCH_DIM, generator=gen, dtype=torch.float64) / np.sqrt(4 * SKETCH_DIM)).expand(per_size, -1, -1)
        spectra = spectra / aq_norm(spectra, proj, theta).unsqueeze(1)
        for lam in spectra:
            q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
            out.append((d, lam, q))
    return out


def load_model(path, state_norm):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    T = len({k.split('.')[1] for k in sd if k.startswith('iterative_mlps.')})
    first = sd['iterative_mlps.0.mlp.0.weight']                  # (hidden width, state_dim), or the output layer
    input_dim = (first.shape[1] - 1) // 2
    # relu_mlp_norm's hidden layer is state_dim wide whatever hid_dim; relu_mlp_norm_hid's is hid_dim wide
    if 'iterative_mlps.0.mlp.2.weight' not in sd:
        mlp_block, hid_dim = 'linear_norm', None
    elif first.shape[0] == first.shape[1]:
        mlp_block, hid_dim = 'relu_mlp_norm', None
    else:
        mlp_block, hid_dim = 'relu_mlp_norm_hid', first.shape[0]
    transition = 'linear' if os.path.basename(path).startswith('linear') else 'quadratic'
    # the composition start and the log input are buffers named <option>_<value>, absent from older checkpoints
    option = lambda name: next((k[len(name) + 1:] for k in sd if k.startswith(name + '_')), 'none')  # noqa: E731
    model = QuadraticBackbone(T=T, hid_dim=hid_dim, input_dim=input_dim, mlp_block=mlp_block, transition=transition, state_norm=state_norm,
                              coeff_base=option('coeff_base'), input_transform=option('input_transform'))
    model.load_state_dict(sd)
    return model.double().eval(), transition


def residual(mu):
    return (1 - mu / mu.abs().max()).abs().max().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', default=os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts'))
    ap.add_argument('--per-size', type=int, default=4, help='spectra per training size (5 sizes)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'inference_precision.md'))
    a = ap.parse_args()

    norms = {}
    index = os.path.join(a.models, 'index.txt')
    if os.path.exists(index):
        with open(index) as f:
            for line in f:
                name, path = line.split(maxsplit=1)
                m = re.search(r'iter_\d+_(?:quadratic|linear)_([a-z0-9]+)_norm_', path)
                norms[name] = m.group(1) if m else 'rms'
    paths = sorted(glob.glob(os.path.join(a.models, '*.pth')))
    if not paths:
        raise SystemExit('no .pth files in %s' % a.models)

    gen = torch.Generator().manual_seed(a.seed)
    matrices = test_matrices(a.per_size, gen)
    rows = []
    for path in paths:
        name = os.path.basename(path)[:-4]
        model, transition = load_model(path, norms.get(name + '.pth', 'rms'))
        t0 = time.perf_counter()
        for i, (d, lam, q) in enumerate(matrices):
            with torch.no_grad():
                p, coeffs, _ = model(lam.unsqueeze(0), model_input=None, normalize=True)
            p = p[0]
            P_eig = (q * p) @ q.T
            A = (q * lam) @ q.T
            A = (A + A.T) / 2
            r_eig = residual(lam * p)
            for dtype, prec in ((torch.float64, 'float64'), (torch.float32, 'float32')):
                P, products = apply_quadratic_dense(A.to(dtype), [c[0].to(dtype) for c in coeffs], model.state_norm)
                P = P.double()
                AP = A @ P
                rows.append(dict(model=name, transition=transition, size=d, matrix=i, precision=prec, products=products,
                                 rel_error=(torch.linalg.norm(P - P_eig) / torch.linalg.norm(P_eig)).item(),
                                 r_eig=r_eig, r_dense=residual(torch.linalg.eigvalsh((AP + AP.T) / 2))))
        print('%s: %d matrices in %.0f s' % (name, len(matrices), time.perf_counter() - t0), flush=True)

    lines = ['# Precision of the recurrence on dense matrices (T71, Part B)', '',
             'Written by `phase1_logm/tools/inference/dense_precision.py` on %s: %d matrices per model (%d at each of '
             'the sizes %s), the same for every model. Relative error: ||P - P_eig||_F / ||P_eig||_F. Residual: the '
             'step 1 residual max |1 - mu / max |mu||, from the dense P (r_dense) and from the eigenvalues (r_eig).'
             % (time.strftime('%Y-%m-%d %H:%M'), len(matrices), a.per_size, ', '.join(map(str, SIZES))), '',
             '| model | precision | relative error, median | worst (size) | \\|r_dense - r_eig\\|, median | worst | r_eig, median |',
             '|---|---|---|---|---|---|---|']
    for path in paths:
        name = os.path.basename(path)[:-4]
        for prec in ('float64', 'float32'):
            rs = [r for r in rows if r['model'] == name and r['precision'] == prec]
            worst = max(rs, key=lambda r: r['rel_error'])
            dr = [abs(r['r_dense'] - r['r_eig']) for r in rs]
            lines.append('| %s | %s | %.1e | %.1e (%d) | %.1e | %.1e | %.3f |' % (
                name, prec, statistics.median(r['rel_error'] for r in rs), worst['rel_error'], worst['size'],
                statistics.median(dr), max(dr), statistics.median(r['r_eig'] for r in rs)))
    print('\n'.join(lines))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.splitext(a.out)[0] + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('written', a.out)


if __name__ == '__main__':
    main()
