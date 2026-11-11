#!/usr/bin/env python
"""Step 2 on realistic dense SPD matrices (Oleg, 11 November; task sessions/tasks/2026-11-11_realistic_dense.md; results and
hypotheses in phase1_logm/results/step2_realistic_dense.md).

Stages (--stage):
  build  the base matrices C from real data (data/datasets/, raw MNIST and CIFAR-10 files), saved as .npy in --work:
         mnist_cov (784, MNIST pixel covariance over 60,000 images), cifar_cov (3072, CIFAR-10 pixel covariance over
         50,000 images; skipped if the archive is missing), mnist_rbf (2000, RBF kernel on 2,000 MNIST images, sigma the
         median pairwise distance), shampoo_L and shampoo_R (1000 and 784, sum over 300 Adam steps of G G^T and G^T G for
         the first layer of a 784-1000-10 MLP trained on MNIST, batch 128).
  eval   for each base and each target kappa in 1e2 ... 1e6: A = C + lambda I with lambda = (mu_max - kappa mu_min) /
         (kappa - 1) (mu: C's eigenvalues, clipped at 0), divided by its largest eigenvalue. One eigh per base (A shares
         C's eigenvectors). Per matrix: the spectral shape; the learned models' relative Frobenius error of log A against
         scipy logm (dense route, float32, true extremes as input; u seeded by the matrix's name); the products Chebyshev
         (exact interval, Paterson-Stockmeyer) and ISS-NS need to reach the learned errors (median of the T = 10 seeds,
         median of the T = 20 seeds) and 1e-2.
  time   one subprocess per matrix (stage time_one): a 2-second GPU warm-up, then the GPU group (float32), then the CPU
         group (float64) with logm last, so neither logm nor a cold GPU precedes a GPU case.
  report the results table (markdown) from the eval and time outputs.
  all    build (if missing), eval, time, report.

    python phase1_logm/tools/step2/realistic_dense.py --stage all
"""
import argparse
import gzip
import json
import math
import os
import pickle
import subprocess
import sys
import tarfile
import time
import zlib

import numpy as np
import scipy.linalg
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for d in ('src', 'phase1_logm/tools/step1', 'phase1_logm/tools/step2', 'phase1_logm/tools/inference'):
    sys.path.insert(0, os.path.join(ROOT, d))
from utils.logm_utils import apply_quadratic_dense  # noqa: E402
from utils.logm_loss import scale_factor  # noqa: E402
import kappa_bands as KB  # noqa: E402
import fixed_accuracy as FA  # noqa: E402
import iss_ns as ISS  # noqa: E402
import cheb_ps as CPS  # noqa: E402
import time_logm as TL  # noqa: E402
import t_curve as TC  # noqa: E402

F64 = torch.float64
device = KB.device
DATA = os.path.join(ROOT, 'data', 'datasets')
WORK = os.path.join(ROOT, 'job_summary', '2026-11-11', 'realistic_dense')
KAPPAS = [1e2, 1e3, 1e4, 1e5, 1e6]
MODEL_DIRS = [os.path.join(ROOT, 'job_summary', '2026-11-10', 's2_first'), os.path.join(ROOT, 'job_summary', '2026-11-11', 's2_T20_w0.3')]
ISS_CONFIGS = os.path.join(ROOT, 'job_summary', '2026-11-10', 'step2_iss_ns_configs.pt')
TIMED_MODELS = ['q T10 w0.3 s8200', 'q T20 w0.3 s8000']
# the learned models' median error on built matrices of each kappa band (dimension 1000): T = 10 from
# step2_fixed_accuracy.md part 1 (above 1e5: the training-sizes set), T = 20 from step2_depth_and_penalty.md
BUILT = {'T10': [2.4e-4, 3.3e-4, 7.6e-4, 5.4e-3, 1.8e-2, 3.2e-2, 5.9e-2],
         'T20': [1.8e-4, 1.9e-4, 2.2e-4, 5.8e-4, 3.7e-3, 8.7e-3, 1.5e-2]}


# ----------------------------------------------------------------------------------------------- build

def mnist():
    with gzip.open(os.path.join(DATA, 'mnist', 'train-images-idx3-ubyte.gz')) as f:
        X = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(os.path.join(DATA, 'mnist', 'train-labels-idx1-ubyte.gz')) as f:
        y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return X.astype(np.float64) / 255.0, y.astype(np.int64)


def cifar():
    path = os.path.join(DATA, 'cifar10', 'cifar-10-python.tar.gz')
    if not os.path.exists(path) or os.path.getsize(path) < 1e8:
        return None
    xs = []
    with tarfile.open(path) as t:
        for i in range(1, 6):
            d = pickle.load(t.extractfile('cifar-10-batches-py/data_batch_%d' % i), encoding='bytes')
            xs.append(d[b'data'])
    return np.concatenate(xs).astype(np.float64) / 255.0


def covariance(X):
    Xt = torch.tensor(X, dtype=F64)
    Xt = Xt - Xt.mean(0)
    return (Xt.T @ Xt / (Xt.shape[0] - 1)).numpy()


def rbf_kernel(X, n=2000, seed=0):
    g = np.random.default_rng(seed)
    P = torch.tensor(X[g.choice(len(X), n, replace=False)], dtype=F64)
    D2 = (P ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None, :] - 2 * P @ P.T
    D2 = D2.clamp_min(0)
    sigma2 = torch.median(D2[~torch.eye(n, dtype=torch.bool)]).item()      # median pairwise squared distance
    return torch.exp(-D2 / (2 * sigma2)).numpy(), math.sqrt(sigma2)


def shampoo(X, y, steps=300, bs=128, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(784, 1000), torch.nn.ReLU(), torch.nn.Linear(1000, 10))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    L = torch.zeros(1000, 1000, dtype=F64)
    R = torch.zeros(784, 784, dtype=F64)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        G = net[0].weight.grad.double()                                     # (1000, 784)
        L += G @ G.T
        R += G.T @ G
        opt.step()
        losses.append(loss.item())
    return L.numpy(), R.numpy(), (losses[0], float(np.mean(losses[-20:])))


def build(work):
    os.makedirs(work, exist_ok=True)
    info = {}
    X, y = mnist()
    np.save(os.path.join(work, 'mnist_cov.npy'), covariance(X))
    info['mnist_cov'] = 'MNIST pixel covariance, 60,000 images, n = 784'
    K, sigma = rbf_kernel(X)
    np.save(os.path.join(work, 'mnist_rbf.npy'), K)
    info['mnist_rbf'] = 'RBF kernel on 2,000 MNIST images, sigma = median pairwise distance (%.2f), n = 2000' % sigma
    L, R, (l0, l1) = shampoo(X, y)
    np.save(os.path.join(work, 'shampoo_L.npy'), L)
    np.save(os.path.join(work, 'shampoo_R.npy'), R)
    info['shampoo_L'] = ('Shampoo left factor sum G G^T, layer 784-1000 of an MLP, 300 Adam steps of batch 128 on MNIST '
                         '(loss %.2f to %.2f), n = 1000' % (l0, l1))
    info['shampoo_R'] = 'Shampoo right factor sum G^T G, same layer and steps, n = 784'
    Xc = cifar()
    if Xc is not None:
        np.save(os.path.join(work, 'cifar_cov.npy'), covariance(Xc))
        info['cifar_cov'] = 'CIFAR-10 pixel covariance, 50,000 images, n = 3072'
    else:
        info['cifar_cov'] = 'NOT BUILT: data/datasets/cifar10/cifar-10-python.tar.gz missing or incomplete'
    with open(os.path.join(work, 'bases.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


# ----------------------------------------------------------------------------------------------- eval

def u_scale(name, lam_max):
    """2 est with est = lam_max u, u uniform in [0.5, 1.5] from a generator seeded by the matrix's name."""
    return scale_factor(torch.tensor([[lam_max]], dtype=F64), 0.5, torch.Generator().manual_seed(zlib.crc32(name.encode()))).item()


def shape(lam):
    lo, hi = lam.min(), lam.max()
    return dict(at_ridge=float((lam <= 2 * lo).mean()), below_mid=float((lam <= math.sqrt(lo * hi)).mean()),
                top_decade=float((lam >= hi / 10).mean()))


def matrices(work):
    """[(name, base, lambda_ridge)] for every base present and every reachable target kappa."""
    out = []
    for base in ['mnist_cov', 'cifar_cov', 'mnist_rbf', 'shampoo_L', 'shampoo_R']:
        path = os.path.join(work, base + '.npy')
        if not os.path.exists(path):
            continue
        mu = np.clip(np.linalg.eigvalsh(np.load(path)), 0, None)
        for k in KAPPAS:
            lam_r = (mu.max() - k * mu.min()) / (k - 1)
            if lam_r > 0:
                out.append(('%s_k%.0e' % (base, k), base, float(lam_r)))
    return out


def products(lam_s, lam_n, logn, cfg_i, targets):
    """Products Chebyshev (every count up to CHEB_MAX_P) and ISS-NS need for each target, at the eigenvalues (float64)."""
    errs, costs = [], []
    c = lam_n[None].to(device)
    for p in range(2, FA.CHEB_MAX_P + 1):
        X = FA.clenshaw(c, c[:, -1:], c[:, :1], FA.cheb_coeffs(c[:, -1:], c[:, :1], FA.deg_max(p)))
        errs.append(((X - torch.log(c)) ** 2).sum().sqrt().item() / logn)
        costs.append(p)
        if errs[-1] <= min(targets) / 2:
            break
    iss_e = []
    for b in sorted(cfg_i):
        X = ISS.iss_eig(lam_s[None], *cfg_i[b], F64).cpu()[0]
        iss_e.append(((X - torch.log(lam_s)) ** 2).sum().sqrt().item() / logn)
    iss_c = [ISS.cost(*cfg_i[b]) for b in sorted(cfg_i)]
    first = lambda es, cs, t: next((c_ for e, c_ in zip(es, cs) if e <= t), None)  # noqa: E731
    return [(first(errs, costs, t), first(iss_e, iss_c, t), next((b for b, e in zip(sorted(cfg_i), iss_e) if e <= t), None)) for t in targets]


def evaluate(work):
    models = {k: v for k, v in TC.load_tagged(MODEL_DIRS).items() if k.startswith('q')}
    cfg_i = torch.load(ISS_CONFIGS)['cfg_i']
    bases = {}
    results = []
    for name, base, lam_r in matrices(work):
        t0 = time.time()
        if base not in bases:
            C = np.load(os.path.join(work, base + '.npy'))
            C = (C + C.T) / 2
            w, V = np.linalg.eigh(C)
            bases = {base: (C, np.clip(w, 0, None), V)}
        C, w, V = bases[base]
        n = C.shape[0]
        top = w.max() + lam_r
        A = (C + lam_r * np.eye(n)) / top
        lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)              # descending, max 1
        kappa = (lam_n[0] / lam_n[-1]).item()
        L_ref = np.real(scipy.linalg.logm(A))
        L_eig = (V * np.log((w + lam_r) / top)) @ V.T
        ref_check = float(np.linalg.norm(L_ref - L_eig) / np.linalg.norm(L_eig))
        nref = np.linalg.norm(L_ref)
        logn = torch.log(lam_n).norm().item()
        scale = u_scale(name, 1.0)
        lam_s = lam_n / scale
        x10 = torch.cat([lam_s[:5], lam_s[-5:]]).unsqueeze(0)
        x10_int = torch.cat([lam_s[:1].repeat(5), lam_s[-1:].repeat(5)]).unsqueeze(0)   # interval input: lmax x5, lmin x5
        errs, errs_int = {}, {}
        Ad32 = torch.tensor(A / scale, device=device, dtype=torch.float32)
        for tag, (m, mdt, _) in models.items():
            for x_in, store in ((x10, errs), (x10_int, errs_int)):
                with torch.no_grad():
                    _, coeffs, _ = m(x_in.to(device=device, dtype=mdt), coeff_only=True)
                    X, l1, _ = apply_quadratic_dense(Ad32, [c_[0] for c_ in coeffs], state_norm='exact', return_scale=True)
                    L = (X.double() * torch.exp(l1.double())).cpu().numpy() + math.log(scale) * np.eye(n)
                store[tag] = float(np.linalg.norm(L - L_ref) / nref) if np.isfinite(L).all() else float('inf')
        med10 = float(np.median([e for t, e in errs.items() if ' T10 ' in t]))
        med20 = float(np.median([e for t, e in errs.items() if ' T20 ' in t]))
        med10_int = float(np.median([e for t, e in errs_int.items() if ' T10 ' in t]))
        med20_int = float(np.median([e for t, e in errs_int.items() if ' T20 ' in t]))
        prods = products(lam_s, lam_n, logn, cfg_i, [med10, med20, 1e-2, med10_int, med20_int])
        band = next(i for i, (lo, hi) in enumerate(KB.BANDS) if lo <= kappa < hi)
        r = dict(name=name, base=base, n=n, kappa=kappa, ridge=lam_r, top=float(top), ridge_rel=lam_r / (w.sum() / n), shape=shape(lam_n.numpy()),
                 errors=errs, med10=med10, med20=med20, errors_int=errs_int, med10_int=med10_int, med20_int=med20_int,
                 built10=BUILT['T10'][band], built20=BUILT['T20'][band],
                 band=KB.band_name(*KB.BANDS[band]), products=prods, ref_check=ref_check, lo=lam_n[-1].item(), scale=scale,
                 x10=x10[0].tolist(), x10_int=x10_int[0].tolist(), top5=(lam_n[:5] / lam_n[0]).tolist(), seconds=time.time() - t0)
        results.append(r)
        print('%-22s n %4d kappa %.2g at-ridge %.2f l5/lmax %.2f | T10 %s | T20 %s | interval input: T10 %s | T20 %s | %.0f s' % (
            name, n, kappa, r['shape']['at_ridge'], r['top5'][4], ' '.join('%.1e' % e for t, e in errs.items() if ' T10 ' in t),
            ' '.join('%.1e' % e for t, e in errs.items() if ' T20 ' in t), ' '.join('%.1e' % e for t, e in errs_int.items() if ' T10 ' in t),
            ' '.join('%.1e' % e for t, e in errs_int.items() if ' T20 ' in t), r['seconds']), flush=True)
    # the generator's spectral shape, for comparison (dimension 1000, by band)
    lam = KB.scaled(FA.draw(KB.SEED, 2048, 1000))
    lam = lam / lam[:, :1]
    kap = lam[:, 0] / lam[:, -1]
    gen = {}
    for lo, hi in KB.BANDS:
        s = (kap >= lo) & (kap < hi)
        if int(s.sum()):
            shp = [shape(row.numpy()) for row in lam[s]]
            gen[KB.band_name(lo, hi)] = {k: float(np.median([d[k] for d in shp])) for k in shp[0]}
    with open(os.path.join(work, 'eval.json'), 'w') as f:
        json.dump(dict(results=results, generator_shape=gen), f, indent=1)


def builtcheck(work, num=2048):
    """The interval input on built matrices (the generator, dimension 1000, seed KB.SEED): per band, the median over seeds
    of the band-median relative error, with the input as trained and with the interval input."""
    from model.logm_model import run_exact
    from utils.logm_loss import log_rec_error
    models = {k: v for k, v in TC.load_tagged(MODEL_DIRS).items() if k.startswith('q')}
    lam_raw = FA.draw(KB.SEED, num, 1000)
    lam = KB.scaled(lam_raw)
    logn = torch.log(lam_raw).norm(dim=1)
    kappa = lam[:, 0] / lam[:, -1]
    err = {}
    for tag, (m, mdt, _) in models.items():
        for variant in ('trained', 'interval'):
            out = []
            with torch.no_grad():
                for c in lam.split(256):
                    c = c.to(device=device, dtype=mdt)
                    x = c.clone()
                    if variant == 'interval':
                        x[:, :5] = c[:, :1]
                        x[:, -5:] = c[:, -1:]
                    _, cf, _ = m(x, coeff_only=True)
                    q1, l1, _ = run_exact(c, cf, torch.ones_like(c))
                    out.append(torch.exp(0.5 * log_rec_error(q1, l1, c, torch.ones_like(c)).double()).cpu())
            err[(tag, variant)] = torch.cat(out) / logn
    rows = {}
    for lo, hi in KB.BANDS:
        s = (kappa >= lo) & (kappa < hi)
        if int(s.sum()) == 0:
            continue
        row = {'n': int(s.sum())}
        for T in ('T10', 'T20'):
            for variant in ('trained', 'interval'):
                row['%s %s' % (T, variant)] = float(np.median([err[(t, variant)][s].median().item() for t in models if ' %s ' % T in t]))
            row['%s worst seed ratio' % T] = float(max(err[(t, 'interval')][s].median().item() / err[(t, 'trained')][s].median().item()
                                                      for t in models if ' %s ' % T in t))
        rows[KB.band_name(lo, hi)] = row
    with open(os.path.join(work, 'builtcheck.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    print(json.dumps(rows, indent=1))


# ----------------------------------------------------------------------------------------------- time

def time_one(work, name, repeats):
    ev = {r['name']: r for r in json.load(open(os.path.join(work, 'eval.json')))['results']}[name]
    C = np.load(os.path.join(work, ev['base'] + '.npy'))
    C = (C + C.T) / 2
    A = (C + ev['ridge'] * np.eye(C.shape[0])) / ev['top']                # lambda_max = 1, as in eval
    n, scale, lo = A.shape[0], ev['scale'], ev['lo']
    x10 = torch.tensor([ev['x10']], dtype=F64)
    x10_int = torch.tensor([ev['x10_int']], dtype=F64)
    models = {k: v for k, v in TC.load_tagged(MODEL_DIRS).items() if k in TIMED_MODELS}
    cfg_i = torch.load(ISS_CONFIGS)['cfg_i']
    p_c, _, b_i = ev['products'][3]                                       # to reach the T = 10 median error, interval input
    rows = []
    for dname, dev, dt in ([('GPU, float32', TL.GPU, torch.float32)] if TL.GPU else []) + [('CPU, float64', torch.device('cpu'), F64)]:
        Ad = torch.tensor(A, device=dev, dtype=dt)
        cases = []
        for tag in TIMED_MODELS:
            m, mdt, cfg = models[tag]
            md = m if dev.type == 'cuda' else TL.copy.deepcopy(m).cpu()
            cases.append(('learned %s' % tag[2:5].strip(), str(cfg[1]), lambda Ad=Ad, md=md, mdt=mdt: TL.learned(md, mdt, Ad, x10, scale)))
            cases.append(('learned %s, interval input' % tag[2:5].strip(), str(cfg[1]),
                          lambda Ad=Ad, md=md, mdt=mdt: TL.learned(md, mdt, Ad, x10_int, scale)))
        if p_c is not None:
            cases.append(('Chebyshev, true extremes', str(p_c), lambda Ad=Ad: CPS.log_cheb_matrix(Ad, lo, 1.0, p_c)))
        if b_i is not None:
            cases.append(('ISS-NS', str(ISS.cost(*cfg_i[b_i])), lambda Ad=Ad: TL.iss(Ad, cfg_i[b_i], scale)))
        if dev.type == 'cuda':
            cases.append(('eigh (torch)', '-', lambda Ad=Ad: TL.eigh_torch(Ad)))
            t_end = time.time() + 2.0                                     # GPU warm-up: clocks up, CPU threads settle
            W = torch.randn(2048, 2048, device=dev)
            while time.time() < t_end:
                W = (W @ W) / 2048.0
            torch.cuda.synchronize()
        else:
            cases.append(('eigh (numpy)', '-', lambda: TL.eigh_numpy(A)))
            cases.append(('logm (scipy, reference)', '-', lambda: scipy.linalg.logm(A)))
        outs = [c[2]() for c in cases]
        times, reps = TL.timed([c[2] for c in cases], repeats, [dev if dev.type == 'cuda' else None] * len(cases))
        rows.append((dname, cases, outs, times, reps))
    L_ref = np.real(scipy.linalg.logm(A))
    nref = np.linalg.norm(L_ref)
    out = []
    for dname, cases, outs, times, reps in rows:
        for c, o, t, r in zip(cases, outs, times, reps):
            o = o.detach().cpu().double().numpy() if torch.is_tensor(o) else np.real(np.asarray(o, dtype=np.complex128))
            e = float(np.linalg.norm(o - L_ref) / nref) if np.isfinite(o).all() else float('inf')
            out.append(dict(device=dname, method=c[0], products=c[1], time=t, runs=r, error=e))
    with open(os.path.join(work, 'time_%s.json' % name), 'w') as f:
        json.dump(out, f, indent=1)


def time_all(work, repeats, skip_large):
    for r in json.load(open(os.path.join(work, 'eval.json')))['results']:
        if skip_large and r['n'] > 2000 and '%.0e' % r['kappa'] not in ('1e+03', '1e+05'):
            continue
        t0 = time.time()
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--stage', 'time_one', '--name', r['name'],
                        '--work', work, '--repeats', str(repeats)], check=True)
        print('timed %s in %.0f s' % (r['name'], time.time() - t0), flush=True)


# ----------------------------------------------------------------------------------------------- report

def report(work, out_md):
    ev = json.load(open(os.path.join(work, 'eval.json')))
    info = json.load(open(os.path.join(work, 'bases.json')))
    fmt = lambda c: '-' if c is None else str(c)  # noqa: E731
    L = ['# Step 2 on realistic dense SPD matrices', '', 'Tool: `phase1_logm/tools/step2/realistic_dense.py`.', '', '## Bases', '']
    L += ['- `%s`: %s' % (k, v) for k, v in info.items()]
    L += ['', '## Spectral shape (eigenvalues of A / lambda_max): share within 2 lambda_min | share below sqrt(lambda_min) | '
          'share above 0.1 | the 5th largest eigenvalue over lambda_max (the network\'s input)', '',
          '| matrix | n | kappa | ridge / (trace/n) | at the ridge | below the middle | top decade | lambda_5 / lambda_max |',
          '|---|---|---|---|---|---|---|---|']
    for r in ev['results']:
        s = r['shape']
        L.append('| %s | %d | %.2g | %.2g | %.2f | %.2f | %.2f | %.3f |' % (r['name'], r['n'], r['kappa'], r['ridge_rel'], s['at_ridge'],
                                                                          s['below_mid'], s['top_decade'], r['top5'][4]))
    L += ['', 'Generator (dimension 1000), medians by band:', '', '| band | at the ridge | below the middle | top decade |', '|---|---|---|---|']
    for b, s in ev['generator_shape'].items():
        L.append('| %s | %.2f | %.2f | %.2f |' % (b, s['at_ridge'], s['below_mid'], s['top_decade']))
    tags = list(ev['results'][0]['errors'])
    L += ['', '## The learned models: relative Frobenius error of log A (dense, float32), against built matrices of the same band', '',
          '| matrix | kappa | ' + ' | '.join(tags) + ' | median T10 / built T10 | median T20 / built T20 |', '|---|---|' + '---|' * (len(tags) + 2)]
    for r in ev['results']:
        L.append('| %s | %.2g | %s | %.1e / %.1e | %.1e / %.1e |' % (r['name'], r['kappa'], ' | '.join(
            ('**%.1e**' if e > 1 else '%.1e') % e for e in r['errors'].values()), r['med10'], r['built10'], r['med20'], r['built20']))
    L += ['', '## The learned models with the interval input (lambda_max x5, lambda_min x5)', '',
          '| matrix | kappa | ' + ' | '.join(tags) + ' | median T10 / built T10 | median T20 / built T20 |', '|---|---|' + '---|' * (len(tags) + 2)]
    for r in ev['results']:
        L.append('| %s | %.2g | %s | %.1e / %.1e | %.1e / %.1e |' % (r['name'], r['kappa'], ' | '.join(
            ('**%.1e**' if e > 1 else '%.1e') % e for e in r['errors_int'].values()), r['med10_int'], r['built10'], r['med20_int'], r['built20']))
    L += ['', '## Products to reach a target: Chebyshev (true extremes, PS) / ISS-NS', '',
          '| matrix | kappa | T10 median, input as trained | T20 median, as trained | T10 median, interval input | T20 median, interval input | 1e-2 |',
          '|---|---|---|---|---|---|---|']
    for r in ev['results']:
        p = r['products']
        cell = lambda e, q: '%.1e: %s / %s' % (e, fmt(q[0]), fmt(q[1]))  # noqa: E731
        L.append('| %s | %.2g | %s | %s | %s | %s | %s / %s |' % (r['name'], r['kappa'], cell(r['med10'], p[0]), cell(r['med20'], p[1]),
                                                               cell(r['med10_int'], p[3]), cell(r['med20_int'], p[4]), fmt(p[2][0]), fmt(p[2][1])))
    bc_path = os.path.join(work, 'builtcheck.json')
    if os.path.exists(bc_path):
        bc = json.load(open(bc_path))
        L += ['', '## The interval input on built matrices (generator, dimension 1000, 2,048 spectra): median error by band', '',
              '| band | matrices | T10 as trained | T10 interval | T10 worst seed, interval / trained | T20 as trained | T20 interval | '
              'T20 worst seed ratio |', '|---|---|---|---|---|---|---|---|']
        for b, row in bc.items():
            L.append('| %s | %d | %.1e | %.1e | %.2f | %.1e | %.1e | %.2f |' % (b, row['n'], row['T10 trained'], row['T10 interval'],
                                                                             row['T10 worst seed ratio'], row['T20 trained'],
                                                                             row['T20 interval'], row['T20 worst seed ratio']))
    rows = []
    for r in ev['results']:
        path = os.path.join(work, 'time_%s.json' % r['name'])
        if os.path.exists(path):
            for t in json.load(open(path)):
                rows.append('| %s | %d | %.2g | %s | %s | %s | %s | %.1e |' % (r['name'], r['n'], r['kappa'], t['device'], t['method'],
                                                                         t['products'], TL.fmt_t(t['time']) + ('' if t['runs'] >= 5 else ' (%d runs)' % t['runs']), t['error']))
    if rows:
        L += ['', '## Wall time (one matrix per process; GPU group first, after a warm-up; logm last). Chebyshev and ISS-NS at the '
              'T = 10 median error', '', '| matrix | n | kappa | device | method | products | time | relative error vs logm |',
              '|---|---|---|---|---|---|---|---|'] + rows
    L += ['', 'scipy logm against Q diag(log lambda) Q^T: %.0e to %.0e.' % (min(r['ref_check'] for r in ev['results']),
                                                                           max(r['ref_check'] for r in ev['results']))]
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('wrote', out_md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['build', 'eval', 'builtcheck', 'time', 'time_one', 'report', 'all'])
    ap.add_argument('--work', default=WORK)
    ap.add_argument('--name')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--skip_large', action='store_true', help='time n > 2000 only at kappa 1e3 and 1e5')
    ap.add_argument('--out', default=os.path.join(ROOT, 'job_summary', '2026-11-11', 'step2_realistic_dense.md'))
    a = ap.parse_args()
    if a.stage == 'time_one':
        return time_one(a.work, a.name, a.repeats)
    if a.stage in ('build',) or (a.stage == 'all' and not os.path.exists(os.path.join(a.work, 'bases.json'))):
        build(a.work)
    if a.stage in ('eval', 'all'):
        evaluate(a.work)
    if a.stage in ('builtcheck', 'all'):
        builtcheck(a.work)
    if a.stage in ('time', 'all'):
        time_all(a.work, a.repeats, a.skip_large)
    if a.stage in ('report', 'all', 'eval', 'time', 'builtcheck'):
        report(a.work, a.out)


if __name__ == '__main__':
    main()
