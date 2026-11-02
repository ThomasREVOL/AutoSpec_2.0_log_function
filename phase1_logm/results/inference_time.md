# Inference time of the recurrence, 10 steps (T71, Part A)

Machine: 12th Gen Intel(R) Core(TM) i7-12700H, 14 torch threads (20 logical cores), torch 2.5.0+cu124, MKL True, Windows-10-10.0.26300-SP0. Median of 7 runs after one warm-up, the four methods in turn within each run; written by `phase1_logm/tools/inference/time_recurrence.py` on 2026-11-02 10:54.

Checks (float64, n = 256): the quadratic applier counts 10 matrix products; the minimal linear step differs from it with the new coefficients at zero by 2.2e-16 (relative, Frobenius); the vector version's direction differs from P(A) b by 5.0e-16.

| n | precision | (1) quadratic | (2) linear | (3) 10 products | (4) vector | (1)/(3) | (2)/(3) | (1)/(2) | (2)/(4) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | float64 | 0.0427 s | 0.0268 s | 0.00323 s | 0.00326 s | 13.25 | 8.30 | 1.60 | 8 |
| 256 | float32 | 0.0338 s | 0.0195 s | 0.00186 s | 0.00262 s | 18.16 | 10.48 | 1.73 | 7 |
| 512 | float64 | 0.063 s | 0.0396 s | 0.0125 s | 0.00289 s | 5.05 | 3.17 | 1.59 | 14 |
| 512 | float32 | 0.0407 s | 0.0254 s | 0.0064 s | 0.00234 s | 6.36 | 3.97 | 1.60 | 11 |
| 1024 | float64 | 0.212 s | 0.153 s | 0.0947 s | 0.00383 s | 2.24 | 1.62 | 1.38 | 40 |
| 1024 | float32 | 0.111 s | 0.0768 s | 0.0443 s | 0.0033 s | 2.50 | 1.73 | 1.45 | 23 |
| 2048 | float64 | 1.45 s | 1.1 s | 0.848 s | 0.00935 s | 1.71 | 1.30 | 1.32 | 118 |
| 2048 | float32 | 0.726 s | 0.542 s | 0.415 s | 0.00607 s | 1.75 | 1.31 | 1.34 | 89 |
| 4096 | float64 | 9.07 s | 7.69 s | 6.83 s | 0.0302 s | 1.33 | 1.12 | 1.18 | 254 |
| 4096 | float32 | 4.73 s | 3.87 s | 3.28 s | 0.0168 s | 1.44 | 1.18 | 1.22 | 230 |
