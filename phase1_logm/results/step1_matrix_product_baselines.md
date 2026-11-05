# Step 1 against matrix-product methods for the inverse

Written by `phase1_logm/tools/step1/matrix_product_baselines.py` on 2026-11-04 23:33, seed 0. 1280 spectra of dimension 1000 from the trainer's generator, in float64 (condition number: median 5.79e+03, from 26.4 to 9.36e+04); tables on the held-out half (640 spectra) unless said. Score: log(residual) / (10 log(1 - lambda_min / lambda_max)). Cost: matrix products, a product by a multiple of I being free.

## Hypotheses, stated before the run

The brief's: at 10 products the quadratic arm beats Newton-Schulz (score 3.2), Chebyshev degree 10 (12) and the Neumann series of degree 1024 (102, at 20 products), and is about 1.2 times Chebyshev by Paterson-Stockmeyer (127); the Polar Express-style baseline at 10 products is unknown; Chebyshev of degree 1024 is far above every composition.

Revised by Code before the run, for two reasons found while writing the tool:

1. Counting. From X_0 = I / lambda_max, Newton-Schulz's first step multiplies only by multiples of I, so 10 products give 6 steps, not 5: score exactly 6.4 (5 steps cost 8 products). The Neumann series with 1024 terms (10 steps) costs 18 products. Likewise the trainer's Chebyshev of degree 10 costs 9 products, not 10.
2. Composition. For the inverse, the greedy minimax step of degree d on [l, u] is the shifted Chebyshev polynomial T_d, and Chebyshev polynomials compose (T_a(T_b) = T_ab). So the Polar Express-style composition is not an approximation of the optimum: it is Chebyshev of degree d^k - 1 exactly, at 2 products per doubling. At 10 products this is degree 63 (d = 2), 80 (d = 3) or 124 (d = 5), against 36 for Paterson-Stockmeyer; Chebyshev of degree 1023 costs 18 products, not out of reach.

Expected therefore: the Polar Express-style rows at 10 products above Paterson-Stockmeyer's 127, and so above the quadratic arm (about 150), by a factor of about 2 to 4 for d = 2 to 5; the quadratic arm between Paterson-Stockmeyer's degree 36 and the composition's degree 63; Newton-Schulz at 10 products 6.4; the Neumann series with 1024 terms 102.4, below the quadratic arm; Chebyshev of degree 1023 far above every 10-product method.

Rerun of 4 November with the models trained without the cond penalty (loss log_ratio_exp, listed first): no new hypothesis for this file; the head's scratch check on this draw gave them held-out means of 720 to 952.

Rerun of 4 November with the models trained with state_norm exact ("exact" in their names, listed first; their hypotheses are in step1_exact_checks.md): the head's scratch check on this draw gave them held-out means of 825 to 1153 and medians of 336 to 851.

## Checks

Matrix products counted on a dense matrix (n = 40, condition number 100, float64) and the dense result against the eigenvalue version Q diag(P(lambda)) Q^T:

| Method | Products counted | Expected | Relative difference | Note |
|---|---|---|---|---|
| Chebyshev, three-term, degree 10 | 9 | 9 | 2.3e-15 |  |
| Chebyshev, three-term, degree 11 | 10 | 10 | 2.4e-15 |  |
| Newton-Schulz, 5 steps | 8 | 8 | 1.3e-15 |  |
| Newton-Schulz, 6 steps | 10 | 10 | 1.7e-15 |  |
| Polar Express-style, degree 2 x 6 | 10 | 10 | 3.3e-15 | remainder of the division by 1 - delta: 1e-15 |
| Polar Express-style, degree 3 x 4 | 10 | 10 | 3.4e-15 | remainder of the division by 1 - delta: 9e-16 |
| Polar Express-style, degree 5 x 3 | 10 | 10 | 3.3e-15 | remainder of the division by 1 - delta: 2e-13 |
| quadratic_e1300_exact_seed_8000_plateau_model | 10 | 10 | 2.9e-15 |  |

Paterson-Stockmeyer: the count used here equals chebyshev_ps.py's for every degree 2 to 60: yes; degree 36 costs 10, degree 1024 costs 62.

The composition is Chebyshev: largest |log residual difference| between the Polar Express-style composition and chebyshev_iteration at the same degree, on the 1280 spectra (residuals above 1e-8, where rounding is negligible): degree 31 (2 x 2 x 2 x 2 x 2): 6e-11; degree 63 (2 x 2 x 2 x 2 x 2 x 2): 1e-07; degree 80 (3 x 3 x 3 x 3): 2e-08; degree 124 (5 x 5 x 5): 2e-07; degree 1023 (2 x 2 x 2 x 2 x 2 x 2 x 2 x 2 x 2 x 2): 4e-05.

The Chebyshev table used for every degree equals chebyshev_iteration at degrees 10 and 36 to 0e+00.

The composition on a dense matrix in floating point (n = 300, eigenvalues 1, 1/kappa and the rest log-uniform between them; residual from the eigenvalues of A X):

| Condition number | Steps | Products | Residual, eigenvalue level | Dense, float64 | Dense, float32 |
|---|---|---|---|---|---|
| 1e+03 | degree 2 x 6 | 10 | 0.0674 | 0.0674 | 0.0674 |
| 1e+03 | degree 5 x 3 | 10 | 0.00147 | 0.00147 | 0.00147 |
| 1e+03 | degree 2 x 10 | 18 | 2.93e-28 | 1.95e-13 | 1.24e-05 |
| 1e+04 | degree 2 x 6 | 10 | 0.681 | 0.681 | 0.681 |
| 1e+04 | degree 5 x 3 | 10 | 0.28 | 0.28 | 0.28 |
| 1e+04 | degree 2 x 10 | 18 | 5.1e-09 | 5.1e-09 | 9.49e-05 |
| 1e+05 | degree 2 x 6 | 10 | 0.96 | 0.96 | 0.96 |
| 1e+05 | degree 5 x 3 | 10 | 0.859 | 0.859 | 0.859 |
| 1e+05 | degree 2 x 10 | 18 | 0.00614 | 0.00614 | 0.00621 |
| 1e+06 | degree 2 x 6 | 10 | 0.996 | 0.996 | 0.996 |
| 1e+06 | degree 5 x 3 | 10 | 0.985 | 0.985 | 0.985 |
| 1e+06 | degree 2 x 10 | 18 | 0.405 | 0.405 | 0.405 |

## About 10 matrix products

| Method | Products | Degree of P | Score: mean (selection) | mean | median | worst | Residual: mean | median | worst | Chebyshev-equivalent degree, median | Products to 1e-16 with Newton-Schulz: median | worst | At the floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chebyshev, three-term, degree 10 (the trainer's reference; it counts 10) | 9 | 10 | 12.0 | 12.0 | 12.1 | 8.0 | 0.9479 | 0.9796 | 0.9986 | 10 | 31 | 39 | 0 |
| Chebyshev, three-term, degree 11 | 10 | 11 | 14.2 | 14.2 | 14.3 | 9.1 | 0.9401 | 0.9758 | 0.9983 | 11 | 32 | 40 | 0 |
| Chebyshev, Paterson-Stockmeyer, degree 36 | 10 | 36 | 126.3 | 127.1 | 131.9 | 36.6 | 0.7154 | 0.7982 | 0.9838 | 36 | 26 | 34 | 0 |
| Newton-Schulz, 6 steps | 10 | 63 | 6.4 | 6.4 | 6.4 | 6.4 | 0.9682 | 0.9891 | 0.9992 | 8 | 34 | 42 | 0 |
| Polar Express-style, degree 2 x 6 steps | 10 | 63 | 345.7 | 349.1 | 369.2 | 66.3 | 0.5091 | 0.532 | 0.9526 | 64 | 22 | 30 | 0 |
| Polar Express-style, degree 3 x 4 steps | 10 | 80 | 522.7 | 528.9 | 561.0 | 85.0 | 0.4109 | 0.3833 | 0.9255 | 81 | 22 | 28 | 0 |
| Polar Express-style, degree 5 x 3 steps | 10 | 124 | 1075.9 | 1094.2 | 1144.8 | 108.6 | 0.2416 | 0.1412 | 0.8342 | 125 | 20 | 26 | 2 |
| quadratic_e1300_exact_seed_8000_plateau_model | 10 | 1024 | 770.2 | 825.3 | 335.9 | 15.7 | 0.4171 | 0.4944 | 0.6177 | 62 | 22 | 24 | 0 |
| quadratic_e1300_exact_seed_8100_plateau_model | 10 | 1024 | 1102.3 | 1152.6 | 850.5 | 15.1 | 0.2594 | 0.232 | 0.5349 | 103 | 20 | 22 | 0 |
| quadratic_e1300_exact_seed_8200_plateau_model | 10 | 1024 | 891.3 | 952.4 | 562.7 | 15.3 | 0.3481 | 0.3664 | 0.5898 | 81 | 22 | 24 | 0 |
| quadratic_e1300_exact_seed_8300_plateau_model | 10 | 1024 | 966.1 | 1026.8 | 695.7 | 16.5 | 0.303 | 0.3004 | 0.6215 | 92 | 20 | 24 | 0 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 10 | 1024 | 878.1 | 951.8 | 549.4 | 8.0 | 0.3591 | 0.3613 | 0.7111 | 80 | 22 | 24 | 0 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 10 | 1024 | 853.5 | 922.4 | 482.3 | 10.9 | 0.3842 | 0.4323 | 0.6977 | 74 | 22 | 24 | 0 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 10 | 1024 | 728.2 | 775.2 | 452.1 | 11.2 | 0.426 | 0.4456 | 0.7966 | 71 | 22 | 26 | 0 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 10 | 1024 | 680.7 | 720.0 | 425.2 | 6.4 | 0.4418 | 0.4721 | 0.7336 | 69 | 22 | 24 | 0 |
| quadratic_e1300_seed_7000_final_model | 10 | 1024 | 150.7 | 156.6 | 139.3 | 13.9 | 0.7581 | 0.7888 | 0.9735 | 38 | 26 | 32 | 0 |
| quadratic_e1300_seed_8000_plateau_model | 10 | 1024 | 146.0 | 151.7 | 136.9 | 13.4 | 0.7546 | 0.791 | 0.9795 | 37 | 26 | 32 | 0 |
| quadratic_e1300_seed_8100_plateau_model | 10 | 1024 | 147.8 | 153.8 | 134.4 | 11.3 | 0.7624 | 0.7956 | 0.9734 | 37 | 26 | 32 | 0 |
| quadratic_e1300_seed_8200_plateau_model | 10 | 1024 | 148.3 | 153.5 | 129.3 | 15.2 | 0.7622 | 0.8023 | 0.9772 | 36 | 26 | 32 | 0 |
| quadratic_e1300_seed_8300_plateau_model | 10 | 1024 | 147.7 | 152.3 | 136.8 | 9.5 | 0.7571 | 0.7888 | 0.9829 | 37 | 26 | 34 | 0 |
| quadratic_e400_seed_8000_plateau_model | 10 | 1024 | 147.8 | 152.9 | 134.5 | 9.9 | 0.7504 | 0.793 | 0.981 | 37 | 26 | 32 | 0 |
| quadratic_e400_seed_8300_plateau_model | 10 | 1024 | 140.3 | 144.9 | 133.2 | 9.7 | 0.7646 | 0.7969 | 0.9794 | 37 | 26 | 32 | 0 |
| quadratic_e400_seed_9900_plateau_model | 10 | 1024 | 136.1 | 141.0 | 130.9 | 8.8 | 0.7707 | 0.798 | 0.9812 | 36 | 26 | 32 | 0 |
| linear_e1300_nocond_seed_6000_plateau_model | 10 | 11 | 14.1 | 14.1 | 14.3 | 7.9 | 0.9408 | 0.9761 | 0.9983 | 11 | 32 | 40 | 0 |
| linear_e1300_nocond_seed_7000_plateau_model | 10 | 11 | 14.0 | 14.1 | 14.2 | 7.0 | 0.9413 | 0.9761 | 0.9983 | 11 | 32 | 40 | 0 |
| linear_e1300_seed_6000_final_model | 10 | 11 | 11.9 | 11.9 | 12.0 | 6.0 | 0.9488 | 0.9799 | 0.9985 | 10 | 32 | 40 | 0 |
| linear_e1300_seed_7000_final_model | 10 | 11 | 9.9 | 9.9 | 10.0 | 5.4 | 0.9556 | 0.9833 | 0.9987 | 10 | 34 | 40 | 0 |

## Degree about 1024, or about 20 products

| Method | Products | Degree of P | Score: mean (selection) | mean | median | worst | Residual: mean | median | worst | Chebyshev-equivalent degree, median | Products to 1e-16 with Newton-Schulz: median | worst | At the floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Newton-Schulz, 5 steps (the brief's 10-product count) | 8 | 31 | 3.2 | 3.2 | 3.2 | 3.2 | 0.9827 | 0.9945 | 0.9996 | 5 | 34 | 42 | 0 |
| Neumann series, 1024 terms (Newton-Schulz, 10 steps) | 18 | 1023 | 102.4 | 102.4 | 102.4 | 102.4 | 0.7464 | 0.8394 | 0.9878 | 32 | 34 | 42 | 0 |
| Newton-Schulz, 11 steps | 20 | 2047 | 204.3 | 204.5 | 204.8 | 108.6 | 0.6238 | 0.7046 | 0.9758 | 46 | 34 | 42 | 3 |
| Polar Express-style, degree 2 x 10 steps | 18 | 1023 | 16156.8 | 16826.4 | 14852.6 | 108.6 | 5.558e-05 | 9.383e-12 | 0.003356 | 1024 | 20 | 24 | 187 |
| Polar Express-style, degree 2 x 11 steps | 20 | 2047 | 28907.9 | 30465.9 | 21082.9 | 108.6 | 1.895e-08 | 2.201e-23 | 2.825e-06 | > 1100 | 20 | 24 | 433 |
| Chebyshev, Paterson-Stockmeyer, degree 1024 | 62 | 1024 | 15707.4 | 16399.0 | 14854.1 | 100.8 | 5.513e-05 | 9.386e-12 | 0.003333 | 1024 | 64 | 68 | 0 |

## The models against Chebyshev

Held-out mean score in float64 (this table) and in float32 (the trainer's precision); the Chebyshev degree with the same held-out mean score, and its cost by Paterson-Stockmeyer.

| Model | Mean, float64 | Mean, float32 | Chebyshev degree with the same mean | Its products (Paterson-Stockmeyer) | The best composition at 10 products (degree 5 x 3), times the model |
|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 825.3 | 825.3 | 105 | 19 | 1.33 |
| quadratic_e1300_exact_seed_8100_plateau_model | 1152.6 | 1152.6 | 129 | 21 | 0.95 |
| quadratic_e1300_exact_seed_8200_plateau_model | 952.4 | 952.4 | 114 | 20 | 1.15 |
| quadratic_e1300_exact_seed_8300_plateau_model | 1026.8 | 1026.8 | 120 | 20 | 1.07 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 951.8 | 951.8 | 114 | 20 | 1.15 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 922.4 | 922.4 | 112 | 20 | 1.19 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 775.2 | 775.2 | 101 | 19 | 1.41 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 720.0 | 720.0 | 97 | 18 | 1.52 |
| quadratic_e1300_seed_7000_final_model | 156.6 | 156.6 | 41 | 11 | 6.99 |
| quadratic_e1300_seed_8000_plateau_model | 151.7 | 151.7 | 40 | 11 | 7.21 |
| quadratic_e1300_seed_8100_plateau_model | 153.8 | 153.8 | 40 | 11 | 7.11 |
| quadratic_e1300_seed_8200_plateau_model | 153.5 | 153.5 | 40 | 11 | 7.13 |
| quadratic_e1300_seed_8300_plateau_model | 152.3 | 152.3 | 40 | 11 | 7.18 |
| quadratic_e400_seed_8000_plateau_model | 152.9 | 152.9 | 40 | 11 | 7.16 |
| quadratic_e400_seed_8300_plateau_model | 144.9 | 144.9 | 39 | 11 | 7.55 |
| quadratic_e400_seed_9900_plateau_model | 141.0 | 141.0 | 39 | 11 | 7.76 |
| linear_e1300_nocond_seed_6000_plateau_model | 14.1 | 14.1 | 11 | 5 | 77.39 |
| linear_e1300_nocond_seed_7000_plateau_model | 14.1 | 14.1 | 11 | 5 | 77.77 |
| linear_e1300_seed_6000_final_model | 11.9 | 11.9 | 10 | 5 | 91.75 |
| linear_e1300_seed_7000_final_model | 9.9 | 9.9 | 10 | 5 | 110.04 |

## By condition number (held-out mean score)

| Method | Products | 0 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to inf |
|---|---|---|---|---|---|
| (matrices) | | 70 | 343 | 227 | 0 |
| Chebyshev, three-term, degree 10 (the trainer's reference; it counts 10) | 9 | 11.4 | 12.0 | 12.1 | - |
| Chebyshev, three-term, degree 11 | 10 | 13.4 | 14.3 | 14.4 | - |
| Chebyshev, Paterson-Stockmeyer, degree 36 | 10 | 94.9 | 128.1 | 135.4 | - |
| Newton-Schulz, 6 steps | 10 | 6.4 | 6.4 | 6.4 | - |
| Polar Express-style, degree 2 x 6 steps | 10 | 207.6 | 346.3 | 397.1 | - |
| Polar Express-style, degree 3 x 4 steps | 10 | 281.0 | 515.9 | 625.0 | - |
| Polar Express-style, degree 5 x 3 steps | 10 | 471.8 | 1015.6 | 1404.9 | - |
| quadratic_e1300_exact_seed_8000_plateau_model | 10 | 143.9 | 324.5 | 1792.2 | - |
| quadratic_e1300_exact_seed_8100_plateau_model | 10 | 182.2 | 719.9 | 2105.5 | - |
| quadratic_e1300_exact_seed_8200_plateau_model | 10 | 112.2 | 464.9 | 1948.3 | - |
| quadratic_e1300_exact_seed_8300_plateau_model | 10 | 132.4 | 576.8 | 1982.7 | - |
| quadratic_e1300_nocond_seed_8000_plateau_model | 10 | 98.5 | 459.2 | 1959.1 | - |
| quadratic_e1300_nocond_seed_8100_plateau_model | 10 | 100.1 | 393.4 | 1975.4 | - |
| quadratic_e1300_nocond_seed_8200_plateau_model | 10 | 96.6 | 362.7 | 1608.0 | - |
| quadratic_e1300_nocond_seed_8300_plateau_model | 10 | 89.7 | 356.7 | 1463.4 | - |
| quadratic_e1300_seed_7000_final_model | 10 | 44.5 | 112.5 | 257.9 | - |
| quadratic_e1300_seed_8000_plateau_model | 10 | 47.8 | 112.0 | 243.7 | - |
| quadratic_e1300_seed_8100_plateau_model | 10 | 43.3 | 107.8 | 257.4 | - |
| quadratic_e1300_seed_8200_plateau_model | 10 | 45.5 | 106.1 | 258.6 | - |
| quadratic_e1300_seed_8300_plateau_model | 10 | 46.0 | 112.4 | 245.4 | - |
| quadratic_e400_seed_8000_plateau_model | 10 | 50.4 | 112.8 | 245.1 | - |
| quadratic_e400_seed_8300_plateau_model | 10 | 41.8 | 108.8 | 231.4 | - |
| quadratic_e400_seed_9900_plateau_model | 10 | 35.3 | 109.3 | 221.4 | - |
| linear_e1300_nocond_seed_6000_plateau_model | 10 | 13.2 | 14.2 | 14.3 | - |
| linear_e1300_nocond_seed_7000_plateau_model | 10 | 13.0 | 14.2 | 14.3 | - |
| linear_e1300_seed_6000_final_model | 10 | 11.1 | 12.0 | 12.1 | - |
| linear_e1300_seed_7000_final_model | 10 | 9.5 | 10.0 | 10.0 | - |
| Newton-Schulz, 5 steps (the brief's 10-product count) | 8 | 3.2 | 3.2 | 3.2 | - |
| Neumann series, 1024 terms (Newton-Schulz, 10 steps) | 18 | 102.4 | 102.4 | 102.4 | - |
| Newton-Schulz, 11 steps | 20 | 202.1 | 204.8 | 204.8 | - |
| Polar Express-style, degree 2 x 10 steps | 18 | 1858.7 | 11870.4 | 28930.4 | - |
| Polar Express-style, degree 2 x 11 steps | 20 | 1858.7 | 15791.8 | 61460.5 | - |
| Chebyshev, Paterson-Stockmeyer, degree 1024 | 62 | 1577.4 | 11109.3 | 28962.4 | - |

## Every composition that fits in 10 products

637 degree sequences (each degree at least 2, in any order) cost at most 10 products by the count above; they give 73 different degrees of P. The largest, 124, comes only from (5, 5, 5). A composition is Chebyshev of degree d_1 ... d_k - 1 on the exact interval (Checks), so its residual is that degree's. On the held-out half, a sequence does better than (5, 5, 5) on 0 matrices of 640; the best mean score in each band of the table above is degree 124, 124, 124.

## Methods alone to a residual of 1e-16 (held-out)

| Method | Products: median | worst |
|---|---|---|
| Newton-Schulz | 34 | 42 |
| Polar Express-style, degree 2 | 20 | 24 |
| Polar Express-style, degree 3 | 19 | 22 |
| Polar Express-style, degree 5 | 18 | 22 |

All measures are at the eigenvalue level, with the exact interval. A residual at the floor (2^-52) caps the score, so the worst score of a row with matrices at the floor is the cap of the best-conditioned matrix, not a failure. In the degree-1024 rows many matrices are at or near the floor, and the means depend on how it is reached: the composition is computed exactly at the eigenvalue level (then floored at 2^-52), while the three-term recurrence's own rounding stops near 1e-12; so the composition of degree 1023 can show a higher mean than Chebyshev of degree 1024, which is not possible in exact arithmetic. Compare those rows in the ill-conditioned band. Paterson-Stockmeyer at high degree is not checked on dense matrices here; the composition is (Checks).
