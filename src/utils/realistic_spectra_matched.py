"""Realistic spectrum shapes with the generator's condition numbers (arms K and WK of
phase1_logm/results/step2_mix_and_width.md, 12 November).

realistic_spectra.py draws the target kappa log-uniform in [1e1, 1e6], and kappa ends at or below the target. So 26 to
34% of its spectra have kappa below 1e2, where no model beats s_1024; the generator has 0 to 12% there. This module keeps
the realistic shapes and gives them the generator's kappa distribution at the same size:
  1. a spectrum of realistic_spectra.realistic_spectrum (the same shapes, the same generator);
  2. a target kappa drawn from the generator's distribution at that size (generate_linsolve, measured once on 2,000
     spectra per size, stored below as 21 quantiles of log10 kappa, interpolated linearly), with the same generator;
  3. kappa set exactly to the target: a ridge, lambda -> (lambda + r) / (1 + r), when the spectrum's kappa is above it;
     a power, lambda -> lambda^p with p = log(target) / log(kappa), when it is below (the shape's decay is stretched).
generate_linsolve is not called here: it draws from its own module-level generator, so calling it would change the
training spectra of the run and break its pairing with arm B.
"""
import math

import torch

from .realistic_spectra import realistic_spectrum

# log10 kappa of generate_linsolve's spectra at quantiles 0, 0.05, ..., 1 (2,000 spectra per size, 12 November)
GENERATOR_LOG10_KAPPA = {
    100: [0.311, 1.729, 1.95, 2.128, 2.264, 2.364, 2.441, 2.535, 2.612, 2.701, 2.771, 2.86, 2.946, 3.051, 3.131, 3.223,
          3.325, 3.42, 3.531, 3.677, 4.014],
    200: [0.213, 1.785, 2.089, 2.267, 2.409, 2.502, 2.584, 2.669, 2.763, 2.83, 2.928, 3.009, 3.095, 3.183, 3.261, 3.347,
          3.432, 3.541, 3.658, 3.786, 4.289],
    500: [0.295, 2.142, 2.444, 2.607, 2.749, 2.844, 2.924, 3.002, 3.081, 3.154, 3.231, 3.312, 3.394, 3.489, 3.595, 3.676,
          3.777, 3.862, 3.973, 4.1, 4.5],
    1000: [0.557, 2.719, 2.965, 3.136, 3.284, 3.381, 3.475, 3.564, 3.642, 3.727, 3.813, 3.901, 3.975, 4.05, 4.125, 4.218,
           4.325, 4.415, 4.527, 4.659, 5.045],
    2000: [1.156, 3.693, 4.014, 4.183, 4.314, 4.413, 4.499, 4.586, 4.661, 4.749, 4.843, 4.917, 4.994, 5.09, 5.17, 5.264,
           5.356, 5.455, 5.558, 5.69, 6.151],
}
MIN_LOG10_KAPPA = 0.3       # kappa at least 2: the power step needs kappa > 1


def generator_kappa(n, gen):
    """A kappa drawn from the generator's distribution at size n (the nearest stored size)."""
    q = GENERATOR_LOG10_KAPPA[min(GENERATOR_LOG10_KAPPA, key=lambda d: abs(d - n))]
    u = torch.rand(1, generator=gen).item() * (len(q) - 1)
    i = min(int(u), len(q) - 2)
    return 10 ** max(MIN_LOG10_KAPPA, q[i] + (u - i) * (q[i + 1] - q[i]))


def set_kappa(lam, target):
    """lam descending with lam[0] = 1, returned with kappa = target exactly (same order, maximum 1)."""
    kappa = (lam[0] / lam[-1]).item()
    if kappa > target:
        r = (1 - target * lam[-1].item()) / (target - 1)
        lam = (lam + r) / (1 + r)
    elif kappa < target:
        lam = lam ** (math.log(target) / math.log(kappa))
    return lam / lam[0]


def realistic_spectrum_matched(n, gen, dtype=torch.float64):
    lam = realistic_spectrum(n, gen, dtype=torch.float64)
    return set_kappa(lam, generator_kappa(n, gen)).to(dtype)


def generate_realistic_matched(num_batches, batch_size, dim, gen, device='cpu', dtype=torch.float32):
    """As realistic_spectra.generate_realistic, with the generator's kappa distribution."""
    out = torch.stack([realistic_spectrum_matched(dim, gen) for _ in range(num_batches * batch_size)])
    return out.view(num_batches, batch_size, dim).to(device=device, dtype=dtype)
