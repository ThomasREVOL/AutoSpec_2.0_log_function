# Step 1's Chebyshev reference with Paterson-Stockmeyer

Written by `phase1_logm/tools/step1/chebyshev_ps.py` on 2026-11-02 14:23, seed 0.

## Matrix products per degree (Paterson-Stockmeyer)

| Degree | Matrix products | Block size s | Error against the direct sum |
|---|---|---|---|
| 4 | 2 | 2 | 1.1e-16 |
| 9 | 4 | 3 | 4.4e-16 |
| 16 | 6 | 4 | 4.4e-16 |
| 25 | 8 | 5 | 4.4e-16 |
| 36 | 10 | 6 | 3.3e-16 |
| 37 | 11 | 5 | 2.8e-16 |

Highest degree with 10 products: 36 (one degree per product: 10).

## Chebyshev on step 1's test spectra

1280 spectra of dimension 1000 from the trainer's generator, in float64 (a fresh draw: condition number median 5.79e+03); the first half is the trainer's selection half, the second the held-out half.

| Chebyshev degree | Built by | Matrix products | Objective (selection / held-out) | Mean residual (selection / held-out) |
|---|---|---|---|---|
| 10 | one degree per product (the trainer) | 10 | 12.0 / 12.0 | 0.942 / 0.948 |
| 25 | Paterson-Stockmeyer | 8 | 64.4 / 64.7 | 0.804 / 0.815 |
| 36 | Paterson-Stockmeyer | 10 | 126.3 / 127.1 | 0.703 / 0.715 |

The measures are at the eigenvalue level, as in the trainer. On a dense matrix in floating point, a degree-36 polynomial evaluated this way may lose accuracy: not checked here.
