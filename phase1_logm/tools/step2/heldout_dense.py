#!/usr/bin/env python
"""Fresh held-out families for WK (phase1_logm/results/step2_heldout_wk.md; head's request, 13 November).

Stages (--stage):
  build  the base matrices, saved as .npy in --work (default job_summary/2026-11-13/heldout_dense):
         cifar_rbf (RBF kernel on 2,000 CIFAR-10 images, sigma the median pairwise distance, seed 1), cnn_shampoo_L and
         cnn_shampoo_R (Shampoo factors sum G G^T, 1000 x 1000, and sum G^T G, 512 x 512, of the fully connected layer
         512 -> 1000 of a CNN on MNIST: conv 5x5 to 16, max-pool 2, conv 5x5 to 32, max-pool 2, 512 -> 1000 -> 10;
         300 Adam steps of batch 128, seed 0). Data: data/datasets (MNIST, CIFAR-10), loaded by realistic_dense.py.
  eval   T94's construction on these bases (ridge to kappa 1e2 ... 1e6, divided by lambda_max, u seeded by the name;
         realistic_dense.py), evaluated by step2r_eval.realistic with step2k_eval's arm names (s2, s2int, B, K, W, WK):
         per matrix and model the relative error of log A by the dense recurrence, divergences, and per arm the median
         over seeds with the products Chebyshev (true extremes, Paterson-Stockmeyer) and ISS-NS need to reach it.
         Then a summary per kappa, on these families and on T94's (from job_summary/2026-11-12/step2k_eval.json): the
         median error of s2int and WK and the median products each classical method needs for them.

    python phase1_logm/tools/step2/heldout_dense.py --stage build
    python phase1_logm/tools/step2/heldout_dense.py --stage eval
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step2k_eval as KE  # noqa: E402  (extends step2r_eval's arm names: B, K, W, WK)
import step2r_eval as E  # noqa: E402
import realistic_dense as RD  # noqa: E402

F64 = torch.float64
WORK = os.path.join(E.ROOT, 'job_summary', '2026-11-13', 'heldout_dense')
BASES = ['cifar_rbf', 'cnn_shampoo_L', 'cnn_shampoo_R']
T94_JSON = os.path.join(E.ROOT, 'job_summary', '2026-11-12', 'step2k_eval.json')
KAPPAS = [1e2, 1e3, 1e4, 1e5, 1e6]


def cnn_shampoo(X, y, steps=300, bs=128, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 5), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(16, 32, 5), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Flatten(),
        torch.nn.Linear(512, 1000), torch.nn.ReLU(), torch.nn.Linear(1000, 10))
    fc = net[7]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28), torch.tensor(y)
    L = torch.zeros(1000, 1000, dtype=F64)
    R = torch.zeros(512, 512, dtype=F64)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        G = fc.weight.grad.double()                                         # (1000, 512)
        L += G @ G.T
        R += G.T @ G
        opt.step()
        losses.append(loss.item())
    return L.numpy(), R.numpy(), (losses[0], float(np.mean(losses[-20:])))


def build(work):
    os.makedirs(work, exist_ok=True)
    info = {}
    Xc = RD.cifar()
    if Xc is None:
        raise SystemExit('CIFAR-10 archive missing: data/datasets/cifar10/cifar-10-python.tar.gz')
    K, sigma = RD.rbf_kernel(Xc, n=2000, seed=1)
    np.save(os.path.join(work, 'cifar_rbf.npy'), K)
    info['cifar_rbf'] = 'RBF kernel on 2,000 CIFAR-10 images (seed 1), sigma = median pairwise distance (%.2f), n = 2000' % sigma
    X, y = RD.mnist()
    L, R, (l0, l1) = cnn_shampoo(X, y)
    np.save(os.path.join(work, 'cnn_shampoo_L.npy'), L)
    np.save(os.path.join(work, 'cnn_shampoo_R.npy'), R)
    info['cnn_shampoo_L'] = ('Shampoo left factor sum G G^T of the layer 512-1000 of a CNN on MNIST, 300 Adam steps of batch '
                             '128 (loss %.2f to %.2f), n = 1000' % (l0, l1))
    info['cnn_shampoo_R'] = 'Shampoo right factor sum G^T G, same layer and steps, n = 512'
    with open(os.path.join(work, 'bases.json'), 'w') as f:
        json.dump(info, f, indent=1)
    with open(os.path.join(work, 'eval.json'), 'w') as f:            # step2r_eval.realistic reads T94's file; none here
        json.dump({'results': []}, f)
    print(json.dumps(info, indent=1))


def matrices(work):
    """As realistic_dense.matrices, on BASES."""
    out = []
    for base in BASES:
        mu = np.clip(np.linalg.eigvalsh(np.load(os.path.join(work, base + '.npy'))), 0, None)
        for k in KAPPAS:
            lam_r = (mu.max() - k * mu.min()) / (k - 1)
            if lam_r > 0:
                out.append(('%s_k%.0e' % (base, k), base, float(lam_r)))
    return out


def summary(R, title):
    """Per kappa: the median over matrices of s2int's and WK's errors and of the products for them."""
    L = ['', '### ' + title, '',
         '| kappa | matrices | s2int error | Chebyshev / ISS-NS for s2int | WK error | Chebyshev / ISS-NS for WK | WK / s2int (median per matrix) | WK below s2int |',
         '|---|---|---|---|---|---|---|---|']
    med = lambda v: float(np.median(v)) if v else float('nan')  # noqa: E731
    for k in KAPPAS:
        s = [r for r in R if abs(r['kappa'] / k - 1) < 0.5]
        if not s:
            continue
        p = lambda arm, i: med([r['products'][arm][i] for r in s if r['products'][arm][i] is not None])  # noqa: E731
        q = [r['median']['WK'] / r['median']['s2int'] for r in s]
        L.append('| %.0e | %d | %.1e | %.0f / %.0f | %.1e | %.0f / %.0f | %.2f | %d of %d |' % (
            k, len(s), med([r['median']['s2int'] for r in s]), p('s2int', 0), p('s2int', 1),
            med([r['median']['WK'] for r in s]), p('WK', 0), p('WK', 1), med(q), sum(v < 1 for v in q), len(q)))
    return L


def evaluate(work, out_md):
    RD.matrices = matrices
    models = E.load([os.path.join(E.ROOT, 'job_summary', '2026-11-10', 's2_first')], seeds=[8000, 8100], baseline=True)
    d = os.path.join(E.ROOT, 'job_summary', '2026-11-12')
    models.update(E.load([os.path.join(d, x) for x in ('s2r_B', 's2k_K', 's2k_W', 's2k_WK')], seeds=[8000, 8100]))
    models = dict(sorted(models.items(), key=lambda kv: (E.ARMS.index(kv[1][2]), kv[1][3])))
    print('models:', ', '.join(models), flush=True)
    R = E.realistic(models, work)
    with open(out_md[:-3] + '.json', 'w') as f:
        json.dump(dict(realistic=R), f, indent=1)
    E.report(models, {'bands': {}, 'per_model': {}}, R, out_md)
    L = ['', '## Summary for the slides: products to match the learned error (10 products)']
    L += summary(R, 'Held-out families (cifar_rbf, cnn_shampoo_L, cnn_shampoo_R)')
    if os.path.exists(T94_JSON):
        L += summary(json.load(open(T94_JSON))['realistic'], "T94's 25 matrices (step2k_eval.json)")
    with open(out_md, 'a', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['build', 'eval'])
    ap.add_argument('--work', default=WORK)
    ap.add_argument('--out', default=os.path.join(E.ROOT, 'job_summary', '2026-11-13', 'heldout_dense.md'))
    a = ap.parse_args()
    if a.stage == 'build':
        build(a.work)
    else:
        evaluate(a.work, a.out)


if __name__ == '__main__':
    main()
