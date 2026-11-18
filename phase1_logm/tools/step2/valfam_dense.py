#!/usr/bin/env python
"""Plan B stage 3: a validation family of realistic dense SPD matrices, neither T94 (realistic_dense.py) nor the held-out
family (heldout_dense.py), to choose the distance weight mu on (head's decision, 17 November, after a pool drawn from the
training mix proved unable to: phase1_logm/results/step2_plan_b.md, "Validation by component").

Bases, from the local MNIST and CIFAR-10 files only (no download), each a kind the test families do not contain:
  cifar_lap     Laplacian kernel exp(-|x - y| / sigma) on 2,000 CIFAR-10 images (numpy seed 1), sigma the median pairwise
                distance; n = 2000. The test families have RBF kernels only (MNIST in T94, CIFAR-10 held-out); the
                Laplacian kernel's spectrum decays more slowly (a different shape).
  cmlp_shampoo_L, cmlp_shampoo_R   Shampoo factors sum G G^T and G^T G of the first layer of a 3072-512-10 MLP trained
                on CIFAR-10 (300 Adam steps of batch 128, lr 1e-3, torch seed 1); n = 512 and 3072. The test families'
                Shampoo factors come from models trained on MNIST (an MLP in T94, a CNN held-out).
The kappa grid is T94's: A = C + lambda I with lambda = (mu_max - kappa mu_min) / (kappa - 1), kappa = 1e2 ... 1e6,
divided by its largest eigenvalue (realistic_dense.matrices).

Stages:
  build   the bases, saved in job_summary/2026-11-17/valfam_dense/ with bases.json (descriptions and SHA-256 of each .npy):
          the family is frozen there, before any stage 3 result.
  check   S_table (trained) against its start (the table at 64 knots), per kappa (head's step 3): the per-matrix error
          ratio and the medians per kappa; float32 dense recurrence, A rescaled with its true lambda_max.

    python phase1_logm/tools/step2/valfam_dense.py --stage build
    python phase1_logm/tools/step2/valfam_dense.py --stage check
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realistic_dense as RD  # noqa: E402

F64 = torch.float64
WORK = os.path.join(RD.ROOT, 'job_summary', '2026-11-17', 'valfam_dense')
BASES = ['cifar_lap', 'cmlp_shampoo_L', 'cmlp_shampoo_R']


def laplace_kernel(X, n=2000, seed=1):
    g = np.random.default_rng(seed)
    P = torch.tensor(X[g.choice(len(X), n, replace=False)], dtype=F64)
    D = ((P ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None, :] - 2 * P @ P.T).clamp_min(0).sqrt()
    sigma = torch.median(D[~torch.eye(n, dtype=torch.bool)]).item()
    return torch.exp(-D / sigma).numpy(), sigma


def cifar_labels():
    import pickle
    import tarfile
    ys = []
    with tarfile.open(os.path.join(RD.DATA, 'cifar10', 'cifar-10-python.tar.gz')) as t:
        for i in range(1, 6):
            ys.append(pickle.load(t.extractfile('cifar-10-batches-py/data_batch_%d' % i), encoding='bytes')[b'labels'])
    return np.concatenate(ys).astype(np.int64)


def shampoo_mlp(X, y, hidden=512, steps=300, bs=128, seed=1):
    torch.manual_seed(seed)
    d = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 10))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    L, R = torch.zeros(hidden, hidden, dtype=F64), torch.zeros(d, d, dtype=F64)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        G = net[0].weight.grad.double()
        L += G @ G.T
        R += G.T @ G
        opt.step()
        losses.append(loss.item())
    return L.numpy(), R.numpy(), (losses[0], float(np.mean(losses[-20:])))


def build():
    os.makedirs(WORK, exist_ok=True)
    X = RD.cifar()
    if X is None:
        raise SystemExit('CIFAR-10 archive missing')
    info = {}
    K, sigma = laplace_kernel(X)
    np.save(os.path.join(WORK, 'cifar_lap.npy'), K)
    info['cifar_lap'] = 'Laplacian kernel exp(-|x - y| / sigma) on 2,000 CIFAR-10 images (numpy seed 1), sigma = median pairwise distance (%.2f), n = 2000' % sigma
    L, R, (l0, l1) = shampoo_mlp(X, cifar_labels())
    np.save(os.path.join(WORK, 'cmlp_shampoo_L.npy'), L)
    np.save(os.path.join(WORK, 'cmlp_shampoo_R.npy'), R)
    info['cmlp_shampoo_L'] = ('Shampoo left factor sum G G^T, layer 3072-512 of a 3072-512-10 MLP, 300 Adam steps of batch 128 on '
                              'CIFAR-10 (loss %.2f to %.2f), n = 512' % (l0, l1))
    info['cmlp_shampoo_R'] = 'Shampoo right factor sum G^T G, same layer and steps, n = 3072'
    for b in BASES:
        info[b + ' sha256'] = hashlib.sha256(open(os.path.join(WORK, b + '.npy'), 'rb').read()).hexdigest()
        mu = np.clip(np.linalg.eigvalsh(np.load(os.path.join(WORK, b + '.npy'))), 0, None)
        info[b + ' spectrum'] = 'mu_max %.3g, mu_min %.3g, 5th largest / largest %.3f' % (mu.max(), mu.min(), np.sort(mu)[-5] / mu.max())
    info['kappa grid'] = RD.KAPPAS
    info['frozen'] = 'built 17 November, before any stage 3 result'
    json.dump(info, open(os.path.join(WORK, 'bases.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


def matrices(work=WORK):
    """[(name, base, lambda_ridge)], as realistic_dense.matrices, for this family's bases."""
    out = []
    for base in BASES:
        mu = np.clip(np.linalg.eigvalsh(np.load(os.path.join(work, base + '.npy'))), 0, None)
        for k in RD.KAPPAS:
            lam_r = (mu.max() - k * mu.min()) / (k - 1)
            if lam_r > 0:
                out.append(('%s_k%.0e' % (base, k), base, float(lam_r)))
    return out


def errors(called_models, work=WORK):
    """{matrix name: (kappa, {model: relative Frobenius error of log A})}: float32 dense recurrence, A rescaled with its
    true lambda_max to lambda_max 0.5 (every model here reads the exact scale), plus the chosen table's error."""
    import oracle_coeffs as O
    import coeff_table as T
    out, cache = {}, {}
    tab = T.Table()
    for name, base, lam_r in matrices(work):
        if base not in cache:
            Cm = np.load(os.path.join(work, base + '.npy'))
            Cm = (Cm + Cm.T) / 2
            w, V = np.linalg.eigh(Cm)
            cache = {base: (Cm, np.clip(w, 0, None), V)}
        Cm, w, V = cache[base]
        n = Cm.shape[0]
        top = w.max() + lam_r
        lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
        kappa = (lam_n[0] / lam_n[-1]).item()
        L_ref = (V * np.log((w + lam_r) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        A_s = torch.tensor((Cm + lam_r * np.eye(n)) / top / 2.0, device=O.device, dtype=torch.float32)
        e = {'table': O.dense_error(A_s, tab(torch.tensor([kappa])), 2.0, L_ref, nref)}
        for k, m in called_models.items():
            with torch.no_grad():
                C = torch.stack(m((lam_n / 2.0)[None].to(device=O.device, dtype=torch.float32), coeff_only=True)[1], 1).double().cpu()
            e[k] = O.dense_error(A_s, C, 2.0, L_ref, nref)
        out[name] = (kappa, e)
        print('%-24s kappa %.1e | %s' % (name, kappa, ' '.join('%s %.2e' % kv for kv in e.items())), flush=True)
    return out


def check():
    import netarm_eval as NA
    from build_logm_spread_init import build as build_start
    from model.logm_planb import load_knots
    knots, rec = load_knots()
    start, _, _ = build_start(rec['family'], knots=knots)
    models = {'start': NA.E.Called(start.to(device=NA.FE.device, dtype=torch.float32).eval(), 'interval')}
    for seed in (8000, 8100):
        models['S_table s%d' % seed], _, _ = NA.model_from_log(NA.J('2026-11-17', 's2n_S_table'), 'step2n_S_table_seed_%d' % seed, 'lbfgs')
    res = errors(models)
    print('\nS_table / its start, per matrix and median per kappa (start / table in brackets):')
    rows = {}
    for name, (kappa, e) in res.items():
        rows[name] = dict(kappa=kappa, **{k: v for k, v in e.items()})
        print('  %-24s %s | start / table %.2f' % (name, ', '.join('%s %.2f' % (s, e['S_table %s' % s] / e['start']) for s in ('s8000', 's8100')),
                                                   e['start'] / e['table']))
    for k in RD.KAPPAS:
        g = [v for v in res.values() if abs(v[0] / k - 1) < 0.5]
        print('  kappa %.0e (%d): S_table s8000 / start %.2f, s8100 %.2f' % (k, len(g), np.median([e['S_table s8000'] / e['start'] for _, e in g]),
                                                                          np.median([e['S_table s8100'] / e['start'] for _, e in g])))
    json.dump(rows, open(os.path.join(WORK, 'check_S_table.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['build', 'check'])
    a = ap.parse_args()
    build() if a.stage == 'build' else check()


if __name__ == '__main__':
    main()
