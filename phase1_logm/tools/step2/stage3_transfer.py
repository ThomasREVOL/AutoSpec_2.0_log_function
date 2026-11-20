#!/usr/bin/env python
"""Plan B stage 3, the head's transfer diagnostic (17 November, late night; phase1_logm/results/step2_plan_b.md, "Head's
decisions after the first runs", 3): do the per-spectrum corrections that the oracle wants on the training mix carry
over to realistic matrices outside it? Decides whether option (c) (fit the correction on oracle corrections) is built,
and bears on run (b) (the same correction trained end to end).

  - Oracle on the validation family's 12 matrices (valfam_dense.py; evaluation only, nothing is trained on them): on
    each matrix's eigenvalues at lambda_max 0.5, from the chosen table's coefficients at its kappa, Adam (500 steps, lr
    1e-3) then per-matrix L-BFGS (500 iterations) in float64: the settings of the 384-spectrum pool (stage3_scales.py).
    D = (oracle - table) / sigma (phase1_logm/plan_b/stage3_scales.json); the one dead sigma entry is left out.
  - (i) The validation family's D against the pool's (job_summary/2026-11-16/plan_b/stage3_oracle_pool.pt): cosine with
    each of the 5 nearest-kappa pool spectra (median, max), and with the pool's mean D over its 10 nearest-kappa spectra.
  - (ii) Regressors fitted on the pool only, from M's features (x0 = (log10 kappa - 3.15) / 3.05 and the moments phi_1
    .. phi_4, as logm_stage3.TableCorrection reads them) to D: ridge on degree-2 polynomial features of the 5 (ridge-M)
    and k nearest neighbours in standardized features (knn-M, k = 10); the kappa-only controls ridge-K (degree 3 in x0)
    and knn-K (the mean correction of the 10 nearest-kappa pool spectra). Ridge's penalty is chosen by 5-fold
    cross-validated squared error on the pool. In distribution: 5-fold cross-validation on the pool. Out of it: fitted
    on the whole pool, applied to the validation family.
    Per spectrum: le = log e^2 of the float32 recurrence at the eigenvalues; the share of the oracle's gain realized,
    (le_table - le_pred) / (le_table - le_oracle) (median, and the pooled share sum gain_pred / sum gain_oracle); the
    error ratio pred / table (median, share worse). On the validation family also the dense float32 error (as
    valfam_dense.errors) for the table, the oracle and each regressor.

Hypotheses (Code, before running): (i) cosine with the pool's mean D at that kappa 0.0 to 0.4, with single nearest-kappa
spectra median 0.0 to 0.4; (ii) in distribution ridge-M realizes 20 to 50% of the oracle's gain (knn-M less), the kappa-
only controls under 15%; on the validation family every regressor realizes under 20%, and loses on some matrices.

    python phase1_logm/tools/step2/stage3_transfer.py
Writes job_summary/2026-11-17/stage3_transfer.json and stage3_transfer.md.

Part "loss" (added after the first part, 17 November late night): the first part's regressors fit D by squared distance,
and they lose even in distribution, because each oracle sits in its own basin (the error along the straight line from the
table to a spectrum's own oracle rises 8 times at the midpoint, median): corrections cannot be averaged in coefficient
space. So (ii) is redone with the regressors fitted on the loss itself: the same linear-in-features maps (ridge-M's
degree-2 basis of M's 5 features; ridge-K's cubic in x0), weights from zero (the table), Adam on the mean float32 log e^2
of the pool's spectra (--steps, --lr, cosine to lr / 100, the best training value kept; a spectrum whose recurrence
overflows is left out of that step's mean). 5-fold cross-validation on the pool, then fitted on the whole pool and
applied to the validation family (eigenvalues and dense float32). Hypotheses (Code, before running): in distribution M
error / table 0.85 to 0.97 (stage 3's 0.92 to 0.97 at lr 1e-5) and K 0.95 to 1.0; on the validation family 0.95 to
1.15 for both; the share of the oracle's gain realized under 15% everywhere.

    python phase1_logm/tools/step2/stage3_transfer.py --part loss [--steps 1500] [--lr 1e-3]
Writes job_summary/2026-11-17/stage3_transfer_loss.json and stage3_transfer_loss.md (needs stage3_transfer.json).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coeff_table as T  # noqa: E402
import oracle_coeffs as O  # noqa: E402
import valfam_dense as VF  # noqa: E402
from model.logm_stage3 import SCALES_PATH, moment_features  # noqa: E402

F64, F32 = torch.float64, torch.float32
dev = O.device
OUT = os.path.join(O.E.ROOT, 'job_summary', '2026-11-17')
POOL = os.path.join(T.OUT, 'stage3_oracle_pool.pt')
LOW = 3e4


def features(lam, kappa):
    """(B, 5) float64: x0 and phi_1..phi_4, as TableCorrection (features M)."""
    x0 = ((torch.log10(kappa.double()) - 3.15) / 3.05)[:, None]
    return torch.cat([x0, moment_features(lam.double().cpu(), None)], 1).numpy()


def le32(C, lam):
    """log e^2 of the float32 recurrence at the eigenvalues, (B,)."""
    with torch.no_grad():
        return O.objective(C.to(device=dev, dtype=F32), lam.to(device=dev, dtype=F32)).double().cpu()


def poly2(X):
    n, d = X.shape
    cols = [np.ones(n)] + [X[:, i] for i in range(d)] + [X[:, i] * X[:, j] for i in range(d) for j in range(i, d)]
    return np.stack(cols, 1)


def poly_k(X):
    x = X[:, 0]
    return np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)


class Ridge:
    def __init__(self, basis, alpha):
        self.basis, self.alpha = basis, alpha

    def fit(self, X, Y):
        P = self.basis(X)
        self.mu, self.sd = P[:, 1:].mean(0), P[:, 1:].std(0) + 1e-12
        Z = np.concatenate([P[:, :1], (P[:, 1:] - self.mu) / self.sd], 1)
        R = self.alpha * np.eye(Z.shape[1])
        R[0, 0] = 0.0
        self.W = np.linalg.solve(Z.T @ Z + R, Z.T @ Y)
        return self

    def predict(self, X):
        P = self.basis(X)
        return np.concatenate([P[:, :1], (P[:, 1:] - self.mu) / self.sd], 1) @ self.W


class KNN:
    def __init__(self, cols, k=10):
        self.cols, self.k = cols, k

    def fit(self, X, Y):
        Xc = X[:, self.cols]
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-12
        self.X, self.Y = (Xc - self.mu) / self.sd, Y
        return self

    def predict(self, X):
        Z = (X[:, self.cols] - self.mu) / self.sd
        d = ((Z[:, None, :] - self.X[None]) ** 2).sum(-1)
        idx = np.argsort(d, 1)[:, :self.k]
        return self.Y[idx].mean(1)


def folds(n, k=5, seed=7):
    p = np.random.default_rng(seed).permutation(n)
    return [p[i::k] for i in range(k)]


def choose_alpha(basis, X, Y):
    best = None
    for alpha in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        mse = np.mean([((Ridge(basis, alpha).fit(X[np.setdiff1d(np.arange(len(X)), f)], Y[np.setdiff1d(np.arange(len(X)), f)])
                         .predict(X[f]) - Y[f]) ** 2).mean() for f in folds(len(X))])
        if best is None or mse < best[0]:
            best = (mse, alpha)
    return best[1]


def summary(le_t, le_o, le_p, kappa):
    g_o, g_p = (le_t - le_o).numpy(), (le_t - le_p).numpy()
    share = g_p / np.where(np.abs(g_o) > 1e-12, g_o, np.nan)
    ratio = np.exp(0.5 * (le_p - le_t).numpy())
    k = kappa.numpy()
    out = {}
    for name, s in (('all', np.ones_like(k, bool)), ('kappa <= 1e4', k < LOW), ('kappa > 1e4', k >= LOW)):
        if s.sum():
            out[name] = dict(n=int(s.sum()), share_median=float(np.nanmedian(share[s])), share_pooled=float(g_p[s].sum() / g_o[s].sum()),
                             ratio_median=float(np.median(ratio[s])), worse=float((ratio[s] > 1).mean()),
                             oracle_ratio_median=float(np.median(np.exp(-0.5 * g_o[s]))))
    return out


def main():
    t0 = time.time()
    sig = torch.tensor(json.load(open(SCALES_PATH))['sigma'], dtype=F64)
    live = (sig > 1e-7)
    lv = live.flatten().numpy()
    pool = torch.load(POOL)
    kp, lamp = pool['kappa'].double(), pool['lam'].double()
    Ctp, Cop = pool['table'].double(), pool['oracle'].double()
    Dp = ((Cop - Ctp) / sig).flatten(1).numpy()[:, lv]
    Xp = features(lamp, kp)
    print('pool: %d spectra, %d live entries; %.0f s' % (len(kp), lv.sum(), time.time() - t0), flush=True)
    le_tp, le_op = le32(Ctp, lamp), le32(Cop, lamp)

    def to_C(Dhat, Ct):
        full = np.zeros((Dhat.shape[0], lv.size))
        full[:, lv] = Dhat
        return Ct + torch.tensor(full).view_as(Ct) * sig

    alpha_M, alpha_K = choose_alpha(poly2, Xp, Dp), choose_alpha(poly_k, Xp, Dp)
    makers = {'ridge-M': lambda: Ridge(poly2, alpha_M), 'knn-M': lambda: KNN([0, 1, 2, 3, 4]),
              'ridge-K': lambda: Ridge(poly_k, alpha_K), 'knn-K': lambda: KNN([0])}
    print('ridge penalty: M %g, K %g' % (alpha_M, alpha_K), flush=True)

    # (ii) in distribution: 5-fold cross-validation on the pool
    cv = {}
    for name, mk in makers.items():
        pred = np.zeros_like(Dp)
        for f in folds(len(Xp)):
            tr = np.setdiff1d(np.arange(len(Xp)), f)
            pred[f] = mk().fit(Xp[tr], Dp[tr]).predict(Xp[f])
        cv[name] = summary(le_tp, le_op, le32(to_C(pred, Ctp), lamp), kp)
        print('pool CV %-8s %s' % (name, json.dumps(cv[name])), flush=True)

    # the validation family: oracle per matrix, then (i) and (ii)
    fitted = {name: mk().fit(Xp, Dp) for name, mk in makers.items()}
    tab = T.Table()
    rows, by_base = [], {}
    for name, base, lam_r in VF.matrices():
        by_base.setdefault(base, []).append((name, lam_r))
    for base, items in by_base.items():
        Cm = np.load(os.path.join(VF.WORK, base + '.npy'))
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        lams, dense = [], []
        for name, lam_r in items:
            top = w.max() + lam_r
            lam_n = torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64)
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            lams.append(lam_n / 2.0)
            dense.append((name, lam_r, top, L_ref, np.linalg.norm(L_ref)))
        lam = torch.stack(lams)
        kappa = lam[:, 0] / lam[:, -1]
        Ct = tab(kappa).double()
        lam_d = lam.to(dev)
        Ca, va = O.adam(Ct.to(dev), lam_d, 500, 1e-3)
        Co, _ = T.lbfgs_batched(Ca, va, lam_d, torch.ones(len(items), device=dev, dtype=F64), 500)
        Co = Co.double().cpu()
        Dv = ((Co - Ct) / sig).flatten(1).numpy()[:, lv]
        Xv = features(lam, kappa)
        preds = {name: f.predict(Xv) for name, f in fitted.items()}
        le_t, le_o = le32(Ct, lam), le32(Co, lam)
        le_p = {name: le32(to_C(p, Ct), lam) for name, p in preds.items()}
        for i, (name, lam_r, top, L_ref, nref) in enumerate(dense):
            # (i) cosine with the pool at matching kappa
            dk = np.abs(np.log10(kp.numpy()) - math.log10(kappa[i].item()))
            near5, near10 = np.argsort(dk)[:5], np.argsort(dk)[:10]
            cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))  # noqa: E731
            c5 = [cos(Dv[i], Dp[j]) for j in near5]
            A_s = torch.tensor((Cm + lam_r * np.eye(Cm.shape[0])) / top / 2.0, device=dev, dtype=F32)
            de = {'table': O.dense_error(A_s, Ct[i:i + 1], 2.0, L_ref, nref), 'oracle': O.dense_error(A_s, Co[i:i + 1], 2.0, L_ref, nref)}
            for pn, p in preds.items():
                de[pn] = O.dense_error(A_s, to_C(p[i:i + 1], Ct[i:i + 1]), 2.0, L_ref, nref)
            del A_s
            rows.append(dict(name=name, kappa=kappa[i].item(), norm_D=float(np.linalg.norm(Dv[i])),
                             norm_pool_near10=float(np.median([np.linalg.norm(Dp[j]) for j in near10])),
                             cos_near5_median=float(np.median(c5)), cos_near5_max=float(max(c5)),
                             cos_pool_mean=cos(Dv[i], Dp[near10].mean(0)),
                             le_table=le_t[i].item(), le_oracle=le_o[i].item(), le_pred={pn: v[i].item() for pn, v in le_p.items()},
                             cos_pred={pn: cos(Dv[i], p[i]) for pn, p in preds.items()}, dense=de))
            r = rows[-1]
            print('%-22s kappa %.1e | |D| %.1f (pool %.1f) | cos near5 %.2f (max %.2f), pool mean %.2f | oracle / table %.2f | %s | dense: %s' % (
                name, r['kappa'], r['norm_D'], r['norm_pool_near10'], r['cos_near5_median'], r['cos_near5_max'], r['cos_pool_mean'],
                math.exp(0.5 * (r['le_oracle'] - r['le_table'])),
                ' '.join('%s %.2f' % (pn, math.exp(0.5 * (v - r['le_table']))) for pn, v in r['le_pred'].items()),
                ' '.join('%s %.2e' % kv for kv in de.items())), flush=True)
        del Cm, V
    kv = torch.tensor([r['kappa'] for r in rows])
    lt, lo = torch.tensor([r['le_table'] for r in rows]), torch.tensor([r['le_oracle'] for r in rows])
    val = {pn: summary(lt, lo, torch.tensor([r['le_pred'][pn] for r in rows]), kv) for pn in makers}
    dense_ratio = {pn: dict(all=float(np.median([r['dense'][pn] / r['dense']['table'] for r in rows])),
                            low=float(np.median([r['dense'][pn] / r['dense']['table'] for r in rows if r['kappa'] < LOW])))
                   for pn in list(makers) + ['oracle']}
    res = dict(alpha=dict(M=alpha_M, K=alpha_K), pool_cv=cv, valfam=val, valfam_dense_ratio=dense_ratio, rows=rows)
    json.dump(res, open(os.path.join(OUT, 'stage3_transfer.json'), 'w'), indent=1)

    L = ['# Plan B stage 3: transfer diagnostic', '', 'Tool `phase1_logm/tools/step2/stage3_transfer.py`. Oracle per matrix from '
         'the table (float64 fit at the eigenvalues); errors from the float32 recurrence at the eigenvalues unless "dense". '
         'D in σ units, the dead entry left out. Ridge penalty (5-fold CV on the pool): M %g, K %g. %.0f s.' % (alpha_M, alpha_K, time.time() - t0), '',
         '## (i) The validation family\'s corrections against the pool\'s at matching κ', '',
         '| matrix | κ | ‖D‖ (pool, 10 nearest κ) | cos, 5 nearest κ: median (max) | cos with the pool\'s mean D | oracle / table |',
         '|---|---|---|---|---|---|']
    for r in rows:
        L.append('| %s | %.0e | %.1f (%.1f) | %.2f (%.2f) | %.2f | %.2f |' % (r['name'], r['kappa'], r['norm_D'], r['norm_pool_near10'],
                                                                         r['cos_near5_median'], r['cos_near5_max'], r['cos_pool_mean'],
                                                                         math.exp(0.5 * (r['le_oracle'] - r['le_table']))))
    L += ['', '## (ii) Share of the oracle\'s gain realized (median; pooled), error / table (median; share worse)', '',
          '| regressor | pool CV, all | pool CV, κ ≤ 1e4 | validation family, all | validation family, κ ≤ 1e4 | dense, κ ≤ 1e4 |',
          '|---|---|---|---|---|---|']
    fmt = lambda s: '%.2f; %.2f | %.2f; %.0f%%' % (s['share_median'], s['share_pooled'], s['ratio_median'], 100 * s['worse'])  # noqa: E731
    for pn in makers:
        L.append('| %s | %s | %s | %s | %s | %.2f |' % (pn, fmt(cv[pn]['all']), fmt(cv[pn]['kappa <= 1e4']), fmt(val[pn]['all']),
                                                     fmt(val[pn]['kappa <= 1e4']), dense_ratio[pn]['low']))
    L.append('| oracle | 1 | 1 | 1 | 1 | %.2f |' % dense_ratio['oracle']['low'])
    L += ['', 'Oracle / table (median): pool %.2f (κ ≤ 1e4 %.2f); validation family %.2f (κ ≤ 1e4 %.2f).' % (
        cv['ridge-M']['all']['oracle_ratio_median'], cv['ridge-M']['kappa <= 1e4']['oracle_ratio_median'],
        val['ridge-M']['all']['oracle_ratio_median'], val['ridge-M']['kappa <= 1e4']['oracle_ratio_median']), '',
          '## Per matrix: error / table (eigenvalues, float32); cosine of the predicted D with the oracle\'s', '',
          '| matrix | ' + ' | '.join(makers) + ' |', '|---|' + '---|' * len(makers)]
    for r in rows:
        L.append('| %s | %s |' % (r['name'], ' | '.join('%.2f (cos %.2f)' % (math.exp(0.5 * (r['le_pred'][pn] - r['le_table'])), r['cos_pred'][pn])
                                                    for pn in makers)))
    open(os.path.join(OUT, 'stage3_transfer.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def basis_z(basis, X, stats=None):
    P = basis(X)
    mu, sd = stats if stats is not None else (P[:, 1:].mean(0), P[:, 1:].std(0) + 1e-12)
    return np.concatenate([P[:, :1], (P[:, 1:] - mu) / sd], 1), (mu, sd)


def fit_loss(Z, Ct, lam, sig, lv, steps, lr):
    """W (n_basis, n_live) from zero, Adam on the mean float32 log e^2 of table + sigma * (Z W) over the spectra."""
    Zt = torch.tensor(Z, device=dev, dtype=F32)
    E = torch.zeros(int(lv.sum()), lv.size, device=dev, dtype=F32)
    E[torch.arange(int(lv.sum())), torch.tensor(np.flatnonzero(lv))] = 1.0
    base, s32, l32 = Ct.to(device=dev, dtype=F32), sig.to(device=dev, dtype=F32), lam.to(device=dev, dtype=F32)
    W = torch.zeros(Z.shape[1], int(lv.sum()), device=dev, dtype=F32, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    best = (float('inf'), W.detach().clone(), 0)
    for i in range(steps):
        C = base + ((Zt @ W) @ E).view_as(base) * s32
        obj = O.objective(C, l32)
        ok = torch.isfinite(obj)
        loss = obj[ok].mean() + 50.0 * (~ok).float().mean()
        if loss.item() < best[0]:
            best = (loss.item(), W.detach().clone(), i)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return best[1].double().cpu().numpy(), best[0], best[2]


def main_loss(steps, lr):
    t0 = time.time()
    first = json.load(open(os.path.join(OUT, 'stage3_transfer.json')))
    sig = torch.tensor(json.load(open(SCALES_PATH))['sigma'], dtype=F64)
    lv = (sig > 1e-7).flatten().numpy()
    pool = torch.load(POOL)
    kp, lamp, Ctp, Cop = pool['kappa'].double(), pool['lam'].double(), pool['table'].double(), pool['oracle'].double()
    Xp = features(lamp, kp)
    le_tp, le_op = le32(Ctp, lamp), le32(Cop, lamp)

    def apply(W, Z, Ct):
        full = np.zeros((Z.shape[0], lv.size))
        full[:, lv] = Z @ W
        return Ct + torch.tensor(full).view_as(Ct) * sig

    bases = {'loss-M': poly2, 'loss-K': poly_k}
    cv, fits = {}, {}
    for name, basis in bases.items():
        le_p = torch.zeros(len(kp), dtype=F64)
        for f in folds(len(Xp)):
            tr = np.setdiff1d(np.arange(len(Xp)), f)
            Ztr, st = basis_z(basis, Xp[tr])
            W, v, it = fit_loss(Ztr, Ctp[tr], lamp[tr], sig, lv, steps, lr)
            Zte, _ = basis_z(basis, Xp[f], st)
            le_p[f] = le32(apply(W, Zte, Ctp[f]), lamp[f])
            print('%s fold: training mean log e^2 %.4f (table %.4f), best step %d' % (name, v, le_tp[tr].mean().item(), it), flush=True)
        cv[name] = summary(le_tp, le_op, le_p, kp)
        Z, st = basis_z(basis, Xp)
        W, v, it = fit_loss(Z, Ctp, lamp, sig, lv, steps, lr)
        fits[name] = (W, st, basis)
        print('pool CV %s %s | full fit: training %.4f (table %.4f), best step %d; %.0f s' % (
            name, json.dumps(cv[name]), v, le_tp.mean().item(), it, time.time() - t0), flush=True)

    tab = T.Table()
    rows, by_base = {r['name']: r for r in first['rows']}, {}
    for name, base, lam_r in VF.matrices():
        by_base.setdefault(base, []).append((name, lam_r))
    out = []
    for base, items in by_base.items():
        Cm = np.load(os.path.join(VF.WORK, base + '.npy'))
        Cm = (Cm + Cm.T) / 2
        w, V = np.linalg.eigh(Cm)
        w = np.clip(w, 0, None)
        for name, lam_r in items:
            top = w.max() + lam_r
            lam = (torch.tensor(np.sort((w + lam_r) / top)[::-1].copy(), dtype=F64) / 2.0)[None]
            kappa = lam[:, 0] / lam[:, -1]
            Ct = tab(kappa).double()
            Xv = features(lam, kappa)
            L_ref = (V * np.log((w + lam_r) / top)) @ V.T
            A_s = torch.tensor((Cm + lam_r * np.eye(Cm.shape[0])) / top / 2.0, device=dev, dtype=F32)
            r = dict(name=name, kappa=kappa.item(), le_table=rows[name]['le_table'], le_oracle=rows[name]['le_oracle'], le_pred={},
                     dense=dict(table=rows[name]['dense']['table'], oracle=rows[name]['dense']['oracle']))
            for pn, (W, st, basis) in fits.items():
                C = apply(W, basis_z(basis, Xv, st)[0], Ct)
                r['le_pred'][pn] = le32(C, lam).item()
                r['dense'][pn] = O.dense_error(A_s, C, 2.0, L_ref, np.linalg.norm(L_ref))
            del A_s
            out.append(r)
            print('%-22s kappa %.0e | %s | dense %s' % (name, r['kappa'], ' '.join('%s %.2f' % (pn, math.exp(0.5 * (v - r['le_table'])))
                                                                                    for pn, v in r['le_pred'].items()),
                                                         ' '.join('%s %.2e' % kv for kv in r['dense'].items())), flush=True)
        del Cm, V
    kv = torch.tensor([r['kappa'] for r in out])
    lt, lo = torch.tensor([r['le_table'] for r in out]), torch.tensor([r['le_oracle'] for r in out])
    val = {pn: summary(lt, lo, torch.tensor([r['le_pred'][pn] for r in out]), kv) for pn in fits}
    dense = {pn: float(np.median([r['dense'][pn] / r['dense']['table'] for r in out if r['kappa'] < LOW])) for pn in list(fits) + ['oracle']}
    json.dump(dict(steps=steps, lr=lr, pool_cv=cv, valfam=val, valfam_dense_low=dense, rows=out),
              open(os.path.join(OUT, 'stage3_transfer_loss.json'), 'w'), indent=1)
    fmt = lambda s: '%.2f; %.2f | %.2f; %.0f%%' % (s['share_median'], s['share_pooled'], s['ratio_median'], 100 * s['worse'])  # noqa: E731
    L = ['# Plan B stage 3: transfer diagnostic, regressors fitted on the loss', '',
         'Tool `phase1_logm/tools/step2/stage3_transfer.py --part loss` (Adam, %d steps, lr %g). Share of the oracle\'s gain '
         'realized (median; pooled) | error / table (median; share worse); float32 recurrence at the eigenvalues; last column '
         'dense float32, median / table at κ ≤ 1e4. %.0f s.' % (steps, lr, time.time() - t0), '',
         '| regressor | pool CV, all | pool CV, κ ≤ 1e4 | validation family, all | validation family, κ ≤ 1e4 | dense, κ ≤ 1e4 |',
         '|---|---|---|---|---|---|']
    for pn in fits:
        L.append('| %s | %s | %s | %s | %s | %.2f |' % (pn, fmt(cv[pn]['all']), fmt(cv[pn]['kappa <= 1e4']), fmt(val[pn]['all']),
                                                     fmt(val[pn]['kappa <= 1e4']), dense[pn]))
    L.append('| oracle | | | | | %.2f |' % dense['oracle'])
    L += ['', '| matrix | ' + ' | '.join('%s / table' % pn for pn in fits) + ' | oracle / table |', '|---|' + '---|' * (len(fits) + 1)]
    for r in out:
        L.append('| %s | %s | %.2f |' % (r['name'], ' | '.join('%.2f' % math.exp(0.5 * (r['le_pred'][pn] - r['le_table'])) for pn in fits),
                                         math.exp(0.5 * (r['le_oracle'] - r['le_table']))))
    open(os.path.join(OUT, 'stage3_transfer_loss.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='first', choices=['first', 'loss'])
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    if a.part == 'loss':
        main_loss(a.steps, a.lr)
    else:
        main()
