"""The step 2 objective: X approximates log(A) (phase1_logm/DESIGN_STEP2_draft_2026-11-06.md, sections 2 to 5).

On a spectrum lambda (the eigenvalues of the scaled A, real ones marked by the mask m):
    e_rec = sum_i m_i (X(lambda_i) - log lambda_i)^2               the recurrence's squared error
    e_ser = max( sum_i m_i (s_1024(lambda_i) - log lambda_i)^2,  sum_i m_i delta_f^2 )
    r     = e_rec / e_ser                                          below 1: better than the reference
    loss  = mean over matrices of [ log r + w max(0, log r)^2 ],   log r clamped below at log 1e-12
with s_m(lambda) = -(b + b^2/2 + ... + b^m/m), b = 1 - lambda, the series truncated at m terms. s_1024 is the reference
of the loss (Oleg, 2^N terms for N = 10 steps); s_11 is the cost-matched series (decision 4's m = N + 1), used for the
take-off and collapse lines. Both errors are floored at delta_f per eigenvalue, the float32 limit (DELTA_F, measured in
phase1_logm/results/step2_floor_and_spread.md). Logarithms are natural, except the reported "digits" (log10).

X = q1 exp(l1) under state_norm='exact' (src/model/logm_model.py, run_exact): the true scale. e_rec is computed from q1
and l1 without forming exp(l1), so a large l1 early in training gives a large loss, not an overflow.

The scaling (section 2): A is divided by twice a simulated norm estimate, est = lambda_max * u, u uniform in
[1 - eps, 1 + eps], eps = 0.5, so the largest eigenvalue lands in [1/3, 1]. At inference est comes from a randomized
norm estimate of A, and log A = X + log(2 est) I.
"""
import math

import torch

# the float32 floor per eigenvalue (phase1_logm/results/step2_floor_and_spread.md, 9 November)
DELTA_F = 2.0 ** -20
LOG_R_MIN = math.log(1e-12)          # log r is clamped below here: that far below the reference is success
REFERENCE_TERMS = 1024               # s_1024, the loss's reference
MATCHED_TERMS = 11                   # s_11, the cost-matched series


def series_log(lam, m):
    """s_m(lambda) = -(b + b^2/2 + ... + b^m/m), b = 1 - lambda, by Horner's rule in lam's dtype."""
    b = 1 - lam
    h = torch.full_like(lam, 1.0 / m)
    for k in range(m - 1, 0, -1):
        h = 1.0 / k + b * h
    return -b * h


class SeriesError:
    """(s_m(lambda) - log lambda)^2 as a function of lambda alone, tabulated once in float64 on a grid of log lambda
    and interpolated linearly in log of the error: the 1024 terms are not recomputed for every eigenvalue. Accurate to
    a relative 1e-6 or so on [1e-14, 1] (tested); errors below 1e-300 read as 1e-300, far below any floor."""

    def __init__(self, m, lo=1e-14, points=40001):
        self.m = m
        self.x0, self.x1 = math.log(lo), 0.0
        x = torch.linspace(self.x0, self.x1, points, dtype=torch.float64)
        lam = torch.exp(x)
        err = (series_log(lam, m) - x) ** 2
        self.table = torch.log(err.clamp_min(1e-300))
        self.h = (self.x1 - self.x0) / (points - 1)

    def __call__(self, lam):
        x = torch.log(lam.double().clamp(math.exp(self.x0), 1.0))
        t = ((x - self.x0) / self.h).clamp(0, len(self.table) - 1 - 1e-9)
        i = t.floor().long()
        frac = t - i
        table = self.table.to(lam.device)
        y = table[i] * (1 - frac) + table[(i + 1).clamp(max=len(self.table) - 1)] * frac
        return torch.exp(y)


_TABLES = {}


def series_sq_error(lam, m):
    """(s_m(lambda) - log lambda)^2 per eigenvalue, in float64 (cached table)."""
    if m not in _TABLES:
        _TABLES[m] = SeriesError(m)
    return _TABLES[m](lam)


def log_reference_error(lam, mask, m, delta_f=DELTA_F):
    """log e_ser for the series s_m, floored at sum_i m_i delta_f^2: shape (batch,), float64."""
    e = (series_sq_error(lam, m) * mask.double()).sum(dim=1)
    floor = mask.double().sum(dim=1) * delta_f ** 2
    return torch.log(torch.maximum(e, floor))


def scale_factor(lam_max, eps=0.5, generator=None):
    """2 * est, est = lambda_max * u, u uniform in [1 - eps, 1 + eps]: the number a spectrum is divided by. With a
    generator (the test set: seed 12345) the draw is fixed."""
    u = 1 + eps * (2 * torch.rand(lam_max.shape, generator=generator, device=lam_max.device, dtype=lam_max.dtype) - 1)
    return 2 * lam_max * u


def log_rec_error(q1, l1, lam, mask):
    """log e_rec, e_rec = sum_i m_i (q1_i exp(l1) - log lambda_i)^2, computed on the scale exp(s), s = max(l1, 0), so
    that exp(l1) is never formed: shape (batch,)."""
    s = l1.clamp_min(0)
    y = torch.log(lam.clamp_min(torch.finfo(lam.dtype).tiny))
    diff = q1 * torch.exp(l1 - s) - y * torch.exp(-s)
    e = (diff ** 2 * mask).sum(dim=1)
    return torch.log(e.clamp_min(torch.finfo(e.dtype).tiny)) + 2 * s.squeeze(1)


def compute_logm_loss(q1, l1, lam, mask, log_e_ser, w=0.3):
    """The step 2 loss. q1, l1: run_exact's output (batch, n) and (batch, 1); lam: the scaled eigenvalues; mask: 1 on
    the real ones; log_e_ser: (batch,) the floored reference error, log_reference_error(lam, mask, 1024), precomputed
    per spectrum. Returns the loss and log r per matrix (natural log, before the clamp)."""
    log_r = log_rec_error(q1, l1, lam, mask) - log_e_ser.to(q1.dtype)
    clamped = log_r.clamp_min(LOG_R_MIN)
    per_matrix = clamped + w * torch.relu(clamped) ** 2
    return {'loss': per_matrix.mean(), 'log_r': log_r, 'penalty': (w * torch.relu(clamped) ** 2).mean()}


# ------------------------------------------------------------------ the range of the states (degeneration, section 5)

def state_ranges(states, mask, quantile=0.0):
    """R_t = log10( max_i |q_t(lambda_i)| / low_i |q_t(lambda_i)| ) over the real eigenvalues, per matrix and step:
    shape (batch, T). low is the minimum (quantile 0) or a low quantile of |q_t| (robust to a root of the polynomial
    landing on one eigenvalue). |q| is floored at the dtype's smallest normal number, so an underflowed state gives the
    dtype's full range (about 38 decades in float32), not infinity."""
    out = []
    for q in states:
        a = q.abs().clamp_min(torch.finfo(q.dtype).tiny)
        top = (a * mask).max(dim=1).values
        if quantile == 0.0:
            low = torch.where(mask > 0, a, torch.full_like(a, float('inf'))).min(dim=1).values
        else:
            srt = torch.where(mask > 0, a, torch.full_like(a, float('inf'))).sort(dim=1).values
            k = (quantile * (mask.sum(dim=1) - 1)).long().clamp_min(0)
            low = srt.gather(1, k.unsqueeze(1)).squeeze(1)
        out.append(torch.log10(top) - torch.log10(low))
    return torch.stack(out, dim=1)


def range_hinge(states, mask, tau=12.0, quantile=0.0):
    """sum_t max(0, R_t - tau)^2, averaged over matrices: the option against a degenerating recurrence (off by default
    in the trainer, weight w_R = 0)."""
    return (torch.relu(state_ranges(states, mask, quantile) - tau) ** 2).sum(dim=1).mean()


# ------------------------------------------------------------------ references printed once (section 5)

def chebyshev_log(lam, lo, hi, deg):
    """The Chebyshev interpolant of log on [lo, hi] of degree deg, evaluated at lam (Clenshaw), in lam's dtype.
    lo, hi: (batch, 1), the exact extremes the network also sees."""
    j = torch.arange(deg + 1, dtype=lam.dtype, device=lam.device)
    nodes = torch.cos(math.pi * (j + 0.5) / (deg + 1))                              # (deg+1,)
    t = lo + (hi - lo) * (nodes + 1) / 2                                            # (batch, deg+1)
    f = torch.log(t)
    k = j.unsqueeze(1)                                                              # (deg+1, 1)
    basis = torch.cos(k * math.pi * (j + 0.5) / (deg + 1))                          # (k, node)
    c = 2.0 / (deg + 1) * f @ basis.T                                               # (batch, deg+1)
    c[:, 0] = c[:, 0] / 2
    x = (2 * lam - lo - hi) / (hi - lo)
    b1 = torch.zeros_like(lam)
    b2 = torch.zeros_like(lam)
    for kk in range(deg, 0, -1):
        b1, b2 = 2 * x * b1 - b2 + c[:, kk:kk + 1], b1
    return x * b1 - b2 + c[:, :1]
