"""Spectra with realistic shapes, for step 2's training on realistic matrices (task sessions/tasks/2026-11-11_realistic_training.md).

T94 (phase1_logm/results/step2_realistic_dense.md) showed that covariance, kernel and Shampoo matrices have an isolated
top (the 5th largest eigenvalue 0.03 to 0.56 of lambda_max, against about 0.94 in the generator's spectra) and a bulk
bunched at a ridge (26 to 99% of eigenvalues within 2 lambda_min, against 2 to 7%). This module draws such spectra:
  1. a decay mu_i, i = 1..n, one of: a power law i^-alpha (alpha in [0.5, 3]); an exponential exp(-beta (i - 1) / n)
     (beta log-uniform in [1, 50]); a low rank, r = n * U[0.01, 0.3] eigenvalues with a power-law decay and the rest at
     a floor 1e-3 to 1e-1 of the r-th times a small jitter;
  2. with probability 1/2, the top k (k in 1..5) multiplied by a factor log-uniform in [2, 20]: isolated tops;
  3. normalised to mu_1 = 1, then a ridge r added so that kappa = (1 + r) / (mu_n + r) hits a target log-uniform in
     [1e1, 1e6] (r = 0 when the decay's own kappa is below the target);
  4. a small multiplicative jitter (exp of 0.05 N(0, 1)), then sorted descending and divided by the largest, as the
     generator's spectra (lambda_max = 1).
Deterministic given the torch.Generator. No matrix of T94 is used or reproduced.
"""
import math

import torch


def realistic_spectrum(n, gen, dtype=torch.float64):
    u = lambda: torch.rand(1, generator=gen).item()  # noqa: E731
    i = torch.arange(1, n + 1, dtype=torch.float64)
    family = int(3 * u())
    if family == 0:
        mu = i ** (-(0.5 + 2.5 * u()))
    elif family == 1:
        mu = torch.exp(-math.exp(math.log(1) + u() * math.log(50)) * (i - 1) / n)
    else:
        r = max(1, int(n * (0.01 + 0.29 * u())))
        mu = i ** (-(0.5 + 2.0 * u()))
        floor = mu[r - 1] * 10 ** (-1 - 2 * u())
        mu[r:] = floor * (1 + 0.1 * torch.rand(n - r, generator=gen, dtype=torch.float64))
    if u() < 0.5:
        k = 1 + int(5 * u())
        mu[:k] = mu[:k] * math.exp(math.log(2) + u() * math.log(10))
    mu = mu / mu.max()
    target = 10 ** (1 + 5 * u())
    mu_min = mu.min().item()
    ridge = max(0.0, (1 - target * mu_min) / (target - 1))
    lam = mu + ridge
    lam = lam * torch.exp(0.05 * torch.randn(n, generator=gen, dtype=torch.float64))
    lam, _ = torch.sort(lam, descending=True)
    return (lam / lam[0]).to(dtype)


def generate_realistic(num_batches, batch_size, dim, gen, device='cpu', dtype=torch.float32):
    """(num_batches, batch_size, dim) spectra, descending, lambda_max = 1."""
    out = torch.stack([realistic_spectrum(dim, gen) for _ in range(num_batches * batch_size)])
    return out.view(num_batches, batch_size, dim).to(device=device, dtype=dtype)
