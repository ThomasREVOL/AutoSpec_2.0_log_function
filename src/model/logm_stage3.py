"""Plan B stage 3 (task sessions/tasks/2026-11-17_stage3.md; results phase1_logm/results/step2_plan_b.md, "Stage 3"): the
table plus a correction read from the spectrum's shape,

    coefficients(A) = table(kappa) + s * sigma (.) correction(features of A),

for A rescaled with its true lambda_max to lambda_max = 0.5 (exact scaling; log(cA) = log A + (log c) I).
  - table: stage 1's chosen table (model/logm_planb.CoeffTable, phase1_logm/plan_b/table.json), frozen, float64. It is
    kept outside the state dict and outside .to(dtype), so it stays float64.
  - sigma (T x 13) and s: fixed, from phase1_logm/plan_b/stage3_scales.json (phase1_logm/tools/step2/stage3_scales.py:
    the robust spread of oracle - table over training spectra, and the 99th percentile of |oracle - table| / sigma).
    Buffers of the state dict, so a checkpoint carries them.
  - correction: one network per step, Linear, ReLU, Linear (one hidden layer, --hid units), 13 outputs; the last layer
    starts at zero, so the model starts exactly at the table.
The base and the correction are added in float64, then cast to the recurrence's dtype.

Inputs of the correction (every input is scale-free and of order 1):
  - always: x0 = (log10 kappa - 3.15) / 3.05 (the table's range 0.1 to 6.2 mapped to about -1 to 1); arm K (features='K',
    the control of the head's addendum) reads x0 alone, 10 products;
  - arm M (features='M'): phi_k = -(log(tr(A^k) / n) - k log lambda_max) / (k max(ln kappa, ln 1.2)), k = 1 to 4: where
    the spectrum's k-th moment sits between lambda_max (0) and lambda_min (1). From the eigenvalues here (with the
    padding mask); on a dense matrix tr(A), tr(A^2) = |A|_F^2, tr(A^3) = <A, A^2>, tr(A^4) = |A^2|_F^2 (A^2: one
    product, so arm M uses 11);
  - arm P (features='P'): at step t, also A's K Ritz values and the current main block's (q1 after step t - 1, divided
    by its rms; at step 0, A), from K Lanczos steps from one Gaussian vector (model/logm_perstep.lanczos_ritz, as arm
    P): A's as log(ritz / lambda_max) / ln kappa (in [-1, 0]), q1's as they are (order 1, either sign), and l1 / 10 (its
    log scale). In training a fresh vector per spectrum from the model's own generator; in eval mode a fixed one. The
    features are computed without gradient (as arm P).
"""
import json
import math
import os

import torch
import torch.nn as nn

from .logm_model import COEFF_NAMES, block_rms, exact_step, rescale_blocks, unpack
from .logm_perstep import lanczos_ritz
from .logm_planb import TABLE_PATH, CoeffTable

F64 = torch.float64
NC = len(COEFF_NAMES)
SCALES_PATH = os.path.join(os.path.dirname(TABLE_PATH), 'stage3_scales.json')
N_MOMENTS = 4


def kappa_of(lam):
    """lam (B, n) in decreasing order (pad_to keeps the extremes at the two ends): lambda_max / lambda_min."""
    return lam[:, 0].double() / lam[:, -1].double()


def moment_features(lam, mask, K=N_MOMENTS):
    """phi_k, k = 1..K, (B, K) float64; mask 1 on the real eigenvalues (None: all)."""
    x = lam.double() / lam[:, :1].double()
    m = torch.ones_like(x) if mask is None else mask.double()
    n = m.sum(1)
    lk = torch.log(kappa_of(lam)).clamp_min(math.log(1.2))
    return torch.stack([-torch.log(((x ** k) * m).sum(1) / n) / (k * lk) for k in range(1, K + 1)], 1)


class TableCorrection(nn.Module):
    TRAIN_SEED, EVAL_SEED = 20261117, 12345

    def __init__(self, T=10, features='M', hid=64, n_ritz=8, scales_path=SCALES_PATH, table_path=TABLE_PATH):
        super().__init__()
        assert features in ('M', 'P', 'K'), 'features: M (moments), P (per-step Ritz values) or K (log kappa only)'
        self.T, self.features, self.n_ritz = T, features, n_ritz
        sc = json.load(open(scales_path))
        self.register_buffer('sigma', torch.tensor(sc['sigma'], dtype=F64))         # (T, 13)
        self.register_buffer('s', torch.tensor(float(sc['s']), dtype=F64))
        assert self.sigma.shape == (T, NC), 'the scales are for T = %d' % self.sigma.shape[0]
        self.table = CoeffTable(table_path)                                         # frozen, float64, not a buffer
        self.n_in = 1 + (N_MOMENTS if features == 'M' else 0) + (2 * n_ritz + 1 if features == 'P' else 0)
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(self.n_in, hid), nn.ReLU(), nn.Linear(hid, NC)) for _ in range(T)])
        with torch.no_grad():
            for net in self.nets:
                net[-1].weight.zero_()
                net[-1].bias.zero_()
        self._train_gen = torch.Generator().manual_seed(self.TRAIN_SEED)

    def base(self, lam):
        """The table's coefficients, (B, T, 13) float64."""
        if self.table.lk.device != lam.device:
            self.table.to(lam.device)
        return self.table(kappa_of(lam))

    def static_input(self, lam, mask):
        x0 = ((torch.log10(kappa_of(lam)) - 3.15) / 3.05)[:, None]
        if self.features == 'M':
            return torch.cat([x0, moment_features(lam, mask)], 1)
        return x0

    def _probe(self, lam, mask):
        gen = self._train_gen if self.training else torch.Generator().manual_seed(self.EVAL_SEED)
        v = torch.randn(lam.shape, generator=gen, dtype=F64).to(lam.device)
        return v if mask is None else v * mask.double()

    def forward(self, lam, mask=None):
        """Returns (the list of T coefficient tensors (B, 13) in lam's dtype, the corrections s * out, (B, T, 13) float64:
        (c - c_table) / sigma, for the distance term)."""
        dt = next(self.parameters()).dtype
        base = self.base(lam)
        x = self.static_input(lam, mask)
        scale = (self.s * self.sigma).double()
        coeffs, corr = [], []
        if self.features != 'P':
            for t in range(self.T):
                out = self.nets[t](x.to(dt)).double()
                corr.append(self.s.double() * out)
                coeffs.append((base[:, t] + scale[t] * out).to(lam.dtype))
            return coeffs, torch.stack(corr, 1)
        # arm P: the recurrence is run alongside, without gradient, to read each step's state
        lk = torch.log(kappa_of(lam))[:, None].clamp_min(math.log(1.2))
        v0 = self._probe(lam, mask)
        with torch.no_grad():
            ritz_A = torch.log((lanczos_ritz(lam, v0, self.n_ritz) / lam[:, :1].double()).clamp_min(1e-300)) / lk
        A = lam.detach()
        q = (A, torch.ones_like(A), torch.ones_like(A))
        logs = (torch.zeros_like(A[:, :1]),) * 3
        for t in range(self.T):
            with torch.no_grad():
                feat = torch.cat([x, ritz_A, lanczos_ritz(q[0], v0, self.n_ritz), logs[0].double() / 10], 1)
            out = self.nets[t](feat.to(dt)).double()
            corr.append(self.s.double() * out)
            c = (base[:, t] + scale[t] * out).to(lam.dtype)
            coeffs.append(c)
            with torch.no_grad():
                q, logs = exact_step(A, q, logs, unpack(c.detach()), 1.0, torch.mul)
                q, logs = rescale_blocks(q, logs, lambda y: block_rms(y, mask))
        return coeffs, torch.stack(corr, 1)
