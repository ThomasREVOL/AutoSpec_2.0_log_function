#!/usr/bin/env python
"""Step 4 of phase1_logm/results/step2_estimated.md: end-to-end timing of the learned selector on estimated inputs,
same protocol as deck_timing_real.py (24 November): the 50 real test matrices at their native sizes, normalized to
lambda_max = 1, float32 on the GPU, median of 7 runs after a warm-up (time_logm.timed, synchronized).

Learned selectors (from estimated_inputs.py; bundled with --bundle):
  E30  arm E (log κ, φ1, φ2 from the Ritz values), 30 Lanczos steps, input scaled by θ1 + β_k      (the 1.2 rule's pick)
  L30  arm L (the raw probe), 30 steps, θ1 + β_k                                                   (the other arm, same k)
  E50  arm E, 50 steps, θ1 + β_k |u_k1| (residual bound)                                           (the probe-budget trade-off)
Inside the timer: Lanczos (k steps, float32, full reorthogonalization, fixed start vector, the k × k eigendecomposition
on the GPU), trace and squared Frobenius norm, inputs, network, argmax and coefficient lookup on the GPU (no transfer to
the CPU), the recurrence. Parts timed separately as well: Lanczos, inputs + network + lookup, recurrence.
References with the same Lanczos and scaling: the selector table (nearest rows; chosen on the CPU as on 24 November),
Chebyshev-PS at 10 products. float32 eigh on the GPU. CPU baselines: 24 November's (timing_real_3090.csv).
Also: one synthetic dense matrix at n = 4096 and 8192; batches of 16 and 64 at n = 512 and 1024 (batched Lanczos);
optional, reported apart: the Lanczos loop captured in a CUDA graph.

    python phase1_logm/tools/step2/timing_estimated.py --bundle job_summary/2026-11-25/estimated/timing_bundle   (local)
    python phase1_logm/tools/step2/timing_estimated.py --run ~/autospec_project/timing_bundle ~/autospec_project/timing_bundle_est --tag 3090
    python phase1_logm/tools/step2/timing_estimated.py --report --tag 3090                                      (local)
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model.logm_model import unpack, exact_step, rescale_blocks  # noqa: E402

F32, F64 = torch.float32, torch.float64
OUT = os.path.join(ROOT, 'job_summary', '2026-11-25', 'estimated')
SEED_V0, REPEATS = 777, 7


# ---------------------------------------------------------------- the pipeline (GPU, no transfer to the CPU)

def lanczos_res(matvec, V0, k):
    """As estimated_inputs.lanczos_res: Ritz values (B, k) descending, weights, top residual β_k |u_k1|, β_k."""
    B, n = V0.shape
    Q = torch.zeros(B, k, n, device=V0.device, dtype=F32)
    q = V0 / V0.norm(dim=1, keepdim=True)
    al, be = [], []
    for j in range(k):
        Q[:, j] = q
        w = matvec(q)
        al.append((q * w).sum(1))
        for _ in range(2):
            w = w - torch.einsum('bk,bkn->bn', torch.einsum('bkn,bn->bk', Q[:, :j + 1], w), Q[:, :j + 1])
        b = w.norm(dim=1).clamp_min(1e-30)
        if j < k - 1:
            be.append(b)
            q = w / b[:, None]
    return tridiag_eig(torch.stack(al, 1), torch.stack(be, 1), b)


def tridiag_eig(al, be, b):
    a, bb = al.double(), be.double()
    Tm = torch.diag_embed(a) + torch.diag_embed(bb, 1) + torch.diag_embed(bb, -1)
    th, U = torch.linalg.eigh(Tm)
    return th.flip(1).clamp_min(1e-30), (U[:, 0, :] ** 2).flip(1), b.double() * U[:, -1, -1].abs(), b.double()


def upper(P, scaling):
    return P[0][:, 0] + (P[2] if scaling == 'residual' else P[3])


def inputs(arm, P, tr, fro2, n):
    th, wt = P[0], P[1]
    lk = torch.log((th[:, 0] / th[:, -1]).clamp_min(1.2))
    phi1 = -torch.log(tr / (n * th[:, 0])) / lk
    phi2 = -torch.log(fro2 / (n * th[:, 0] ** 2)) / (2 * lk)
    if arm == 'E':
        return torch.stack([lk / math.log(10), phi1, phi2], 1).float()
    return torch.cat([torch.log(th[:, 1:] / th[:, :1]), wt, phi1[:, None], phi2[:, None]], 1).float()


class Learned:
    def __init__(self, m, pool, dev):
        self.arm, self.k, self.scaling = m['arm'], m['k'], m['scaling']
        d_in, nc = m['d_in'], len(m['cols'])
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, nc))
        self.net.load_state_dict({k.replace('f.', ''): v for k, v in m['state'].items()})
        self.net = self.net.to(dev).eval()
        self.mu, self.sd = m['mu'].to(dev).float(), m['sd'].to(dev).float()
        self.cols = m['cols'].to(dev)
        self.pool = torch.cat([pool, torch.zeros_like(pool[:1])]).to(dev, F32)     # last row: Chebyshev-PS (flagged, never used here)
        self.n_pool = pool.shape[0]

    def probe(self, A, V0):
        return lanczos_res(lambda q: torch.bmm(A, q[:, :, None])[:, :, 0], V0, self.k)

    def pick(self, A, P):
        n = A.shape[-1]
        tr = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1).double()
        fro2 = (A * A).sum((-1, -2)).double()
        x = inputs(self.arm, P, tr, fro2, n)
        j = self.cols[self.net((x - self.mu) / self.sd).argmax(1)]
        return self.pool[j], 2 * upper(P, self.scaling), j                          # (B, T, 13), scale (B,), indices

    def __call__(self, A, V0):
        C, s, _ = self.pick(A, self.probe(A, V0))
        return recurrence(A, C, s)


def recurrence(A, C, scale):
    """log A for a batch (B, n, n), per-matrix coefficients C (B, T, 13) and scales (B,): the recurrence on A / (scale / 2)
    at λmax 0.5, float32, exact state (as deck_timing.ours, which takes one coefficient set for the batch)."""
    B, n = A.shape[0], A.shape[-1]
    s = (scale / 2).float()[:, None, None]
    As = A / s / 2
    eye = torch.eye(n, device=A.device, dtype=F32)
    zero = torch.zeros((B, 1, 1), device=A.device, dtype=F32)
    q, logs = (As, eye.expand(B, n, n), eye.expand(B, n, n)), (zero,) * 3

    def mul(L, R):
        Q = L @ R
        return (Q + Q.transpose(-1, -2)) / 2

    tiny = torch.finfo(F32).tiny
    for t in range(C.shape[1]):
        k = {name: v.reshape(B, 1, 1) for name, v in unpack(C[:, t]).items()}
        q, logs = exact_step(As, q, logs, k, eye, mul)
        q, logs = rescale_blocks(q, logs, lambda X: torch.sqrt(((X ** 2).sum((-1, -2), keepdim=True) / n).clamp_min(tiny)))
    return q[0] * torch.exp(logs[0]) + (math.log(2.0) + torch.log(s)) * eye


def graph_lanczos(A, V0, k):
    """The k-step Lanczos loop captured in a CUDA graph (the eigendecomposition stays outside). Returns a replay
    function giving the Ritz quantities, or None if capture fails."""
    try:
        sA, sV = A.clone(), V0.clone()
        out = {}

        def body():
            B, n = sV.shape
            Q = torch.zeros(B, k, n, device=sV.device, dtype=F32)
            q = sV / sV.norm(dim=1, keepdim=True)
            al, be = [], []
            for j in range(k):
                Q[:, j] = q
                w = torch.bmm(sA, q[:, :, None])[:, :, 0]
                al.append((q * w).sum(1))
                for _ in range(2):
                    w = w - torch.einsum('bk,bkn->bn', torch.einsum('bkn,bn->bk', Q[:, :j + 1], w), Q[:, :j + 1])
                b = w.norm(dim=1).clamp_min(1e-30)
                if j < k - 1:
                    be.append(b)
                    q = w / b[:, None]
            out.update(al=torch.stack(al, 1), be=torch.stack(be, 1), b=b)

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        return lambda: (g.replay(), tridiag_eig(out['al'], out['be'], out['b']))[1]
    except Exception as ex:                                                          # noqa: BLE001
        print('CUDA graph capture failed:', repr(ex)[:200], flush=True)
        return None


# ---------------------------------------------------------------- stages

def bundle(d):
    """Final models (after the W reruns where they exist) and the pool's coefficients, for the cluster."""
    os.makedirs(d, exist_ok=True)
    data = torch.load(os.path.join(ROOT, 'job_summary', '2026-11-25', 'rmt_pool', 'data.pt'), weights_only=False)
    step2 = torch.load(os.path.join(OUT, 'step2_models.pt'), weights_only=False)
    models = {}
    for name, how in (('E30', 'beta'), ('L30', 'beta'), ('E50', 'residual')):
        p = os.path.join(OUT, 'window_models_%s_%s.pt' % (name, how))
        if os.path.exists(p):
            m, src = torch.load(p, weights_only=False)['chosen'], 'safe pool with the window rerun'
        else:
            m, src = step2[name], 'safe pool W = 0.5 (step 2)'
        m = dict(state=m['state'], mu=m['mu'], sd=m['sd'], cols=m['cols'], d_in=m['d_in'], arm=name[0], k=int(name[1:]), scaling=how, source=src)
        models[name] = m
        print(name, how, src, 'inputs %d, candidates %d' % (m['d_in'], len(m['cols'])))
    torch.save(dict(models=models, pool=data['pool'].double(), labels=data['labels']), os.path.join(d, 'selectors.pt'))
    print('bundle in', d)


def synthetic(n, kappa, seed, dev):
    """A dense matrix with isolated tops and a polynomially decaying bulk (λmax 1, κ given), and its reference log."""
    i = torch.arange(n, dtype=F64)
    lam = torch.empty(n, dtype=F64)
    lam[:5] = torch.tensor([1.0, 0.5, 0.3, 0.2, 0.1])
    p = math.log(0.05 * kappa) / math.log(n / 5)
    lam[5:] = 0.05 * ((i[5:] + 1) / 5) ** (-p)
    g = torch.Generator(device='cpu').manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=F32).to(dev))
    Q = Q.double()
    lam = lam.to(dev)
    A = (Q * lam) @ Q.T
    L = (Q * torch.log(lam)) @ Q.T
    return ((A + A.T) / 2).float(), L, float(L.norm())


def run(base_dir, sel_dir, tag, limit=0, small=False):
    import deck_timing as DT
    import deck_timing_real as DTR
    import cheb_ps as CP
    import time_logm as TL
    dev = TL.GPU
    S = torch.load(os.path.join(sel_dir, 'selectors.pt'), weights_only=False)
    sels = {name: Learned(m, S['pool'], dev) for name, m in S['models'].items()}
    labels, n_pool = S['labels'], S['pool'].shape[0]
    import offgrid_check as OG
    tab = DTR.Selector(base_dir)
    tab.R, tab.G = OG.Nearest(tab.R), OG.Nearest(tab.G)                      # the selector table with nearest rows
    mats = json.load(open(os.path.join(base_dir, 'matrices.json')))
    mats = mats[:limit] if limit else mats
    big, batches = ((1024,), ((256, 4),)) if small else ((4096, 8192), ((512, 16), (512, 64), (1024, 16), (1024, 64)))
    rows = []

    def time_of(f):
        with torch.no_grad():
            (t,), _ = TL.timed([f], REPEATS, [dev])
        return t

    def record(**kw):
        rows.append(kw)
        print(' '.join('%s=%s' % (k, ('%.4g' % v) if isinstance(v, float) else v) for k, v in kw.items()), flush=True)

    def time_matrix(A1, err, info):
        """A1 (n, n) float32 on the GPU, λmax 1. Every method's parts and total, and the error of the total's output."""
        n = A1.shape[0]
        A = A1[None]
        V0 = torch.randn((1, n), generator=torch.Generator(device='cpu').manual_seed(SEED_V0), dtype=F32).to(dev)
        for name, sel in sels.items():
            with torch.no_grad():
                P = sel.probe(A, V0)
                C, s, j = sel.pick(A, P)
                L = recurrence(A, C, s)[0]
            jj = int(j[0])
            base = dict(info, method='learned ' + name, k=sel.k, scaling=sel.scaling, pick=labels[jj] if jj < n_pool else 'Chebyshev-PS (flag)')
            record(**base, part='lanczos', time_s=time_of(lambda: sel.probe(A, V0)), error=float('nan'))
            record(**base, part='inputs, network, lookup', time_s=time_of(lambda: sel.pick(A, P)), error=float('nan'))
            record(**base, part='recurrence', time_s=time_of(lambda: recurrence(A, C, s)), error=float('nan'))
            record(**base, part='total', time_s=time_of(lambda: sel(A, V0)), error=err(L))
            gl = graph_lanczos(A, V0, sel.k)
            try:                                                             # optional: kept only if every replay matches eager mode
                t = time_of(gl)
                ok = all(torch.allclose(gl()[0], P[0], rtol=1e-4) for _ in range(3))
            except Exception as ex:                                          # noqa: BLE001
                print('CUDA graph replay failed:', repr(ex)[:200], flush=True)
                t, ok = float('nan'), False
            record(**base, part='lanczos, CUDA graph' if ok else 'lanczos, CUDA graph (failed or mismatched)', time_s=t if ok else float('nan'), error=float('nan'))
        for k, scaling in ((30, 'beta'), (50, 'residual')):
            def bounds(k=k, scaling=scaling):
                P = lanczos_res(lambda q: torch.bmm(A, q[:, :, None])[:, :, 0], V0, k)
                return float(P[0][0, -1]), float(upper(P, scaling)[0])

            def f_tab():
                lmin, ub = bounds()
                C = tab.coeffs((torch.trace(A1) / n).item(), ub, ub / lmin)
                return recurrence(A, C.to(dev, F32)[None], torch.tensor([2 * ub], device=dev, dtype=F64))[0]

            def f_cheb():
                lmin, ub = bounds()
                return CP.log_cheb_matrix(A1, lmin, ub, 10)
            for name, f in (('selector table, nearest rows', f_tab), ('Chebyshev-PS (10)', f_cheb)):
                with torch.no_grad():
                    e = err(f())
                record(**info, method=name, k=k, scaling=scaling, pick='', part='total', time_s=time_of(f), error=e)
        with torch.no_grad():
            e = err(DT.eigh_log(A)[0])
        record(**info, method='eigh GPU float32', k=0, scaling='', pick='', part='total', time_s=time_of(lambda: DT.eigh_log(A)[0]), error=e)

    cache = {}
    for mrec in mats:
        if mrec['base'] not in cache:
            Cm = np.load(os.path.join(base_dir, 'bases', mrec['base']))
            Cm = (Cm + Cm.T) / 2
            w, V = np.linalg.eigh(Cm)
            cache = {mrec['base']: (Cm, np.clip(w, 0, None), V)}
        Cm, w, V = cache[mrec['base']]
        n = Cm.shape[0]
        top = w.max() + mrec['lam_r']
        lmin_t = float((w.min() + mrec['lam_r']) / top)
        L_ref = (V * np.log((w + mrec['lam_r']) / top)) @ V.T
        nref = np.linalg.norm(L_ref)
        A1 = torch.tensor((Cm + mrec['lam_r'] * np.eye(n)) / top, device=dev, dtype=F32)
        err = lambda L: float(np.linalg.norm(L.double().cpu().numpy() - L_ref) / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
        time_matrix(A1, err, dict(set=mrec['set'], matrix=mrec['name'], n=n, kappa=1 / lmin_t, batch=1))
        del A1
        torch.cuda.empty_cache()
    for n in big:
        A1, L_ref, nref = synthetic(n, 1e4, 20261125 + n, dev)
        err = lambda L: float((L.double() - L_ref).norm() / nref) if torch.isfinite(L).all() else float('inf')  # noqa: E731
        time_matrix(A1, err, dict(set='synthetic', matrix='isolated tops, polynomial bulk', n=n, kappa=1e4, batch=1))
        del A1, L_ref
        torch.cuda.empty_cache()
    for n, B in batches:                                                     # batches: per-matrix coefficients, batched Lanczos
        if True:
            mats_b = [synthetic(n, 10 ** (2 + 3 * (b + 0.5) / B), 20261200 + 100 * n + b, dev) for b in range(B)]
            A = torch.stack([m[0] for m in mats_b])
            V0 = torch.randn((B, n), generator=torch.Generator(device='cpu').manual_seed(SEED_V0), dtype=F32).to(dev)
            for name, sel in sels.items():
                with torch.no_grad():
                    L = sel(A, V0)
                errs = [float((L[b].double() - mats_b[b][1]).norm() / mats_b[b][2]) for b in range(B)]
                P = sel.probe(A, V0)
                C, s, _ = sel.pick(A, P)
                info = dict(set='synthetic batch', matrix='κ 1e2 to 1e5', n=n, kappa=float('nan'), batch=B, method='learned ' + name, k=sel.k, scaling=sel.scaling, pick='')
                record(**info, part='lanczos', time_s=time_of(lambda: sel.probe(A, V0)), error=float('nan'))
                record(**info, part='inputs, network, lookup', time_s=time_of(lambda: sel.pick(A, P)), error=float('nan'))
                record(**info, part='recurrence', time_s=time_of(lambda: recurrence(A, C, s)), error=float('nan'))
                record(**info, part='total', time_s=time_of(lambda: sel(A, V0)), error=float(np.median(errs)))
            with torch.no_grad():
                e = float(np.median([float((DT.eigh_log(A[b:b + 1])[0].double() - mats_b[b][1]).norm() / mats_b[b][2]) for b in range(B)]))
            record(set='synthetic batch', matrix='κ 1e2 to 1e5', n=n, kappa=float('nan'), batch=B, method='eigh GPU float32 (batched)', k=0, scaling='',
                   pick='', part='total', time_s=time_of(lambda: DT.eigh_log(A)), error=e)
            del A, mats_b
            torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'timing_est_%s.csv' % tag), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print('GPU:', torch.cuda.get_device_name(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle')
    ap.add_argument('--run', nargs=2, metavar=('BASE_BUNDLE', 'SELECTOR_BUNDLE'))
    ap.add_argument('--tag', default='3090')
    ap.add_argument('--limit', type=int, default=0, help='first N real matrices only (smoke test)')
    ap.add_argument('--small', action='store_true', help='small synthetic sizes and batches (smoke test)')
    a = ap.parse_args()
    if a.bundle:
        bundle(a.bundle)
    if a.run:
        run(os.path.expanduser(a.run[0]), os.path.expanduser(a.run[1]), a.tag, a.limit, a.small)


if __name__ == '__main__':
    main()
