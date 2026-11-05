# The interval the learned polynomial is built for

Written by `phase1_logm/tools/step1/effective_interval.py` on 2026-11-05 14:45. Models: quadratic_e1300_exact_seed_8000_plateau_model, quadratic_e1300_exact_seed_8100_plateau_model, quadratic_e1300_exact_seed_8200_plateau_model, quadratic_e1300_exact_seed_8300_plateau_model, quadratic_e1300_neu1_seed_8000_plateau_model, quadratic_e1300_neu1_seed_8100_plateau_model, quadratic_e1300_neu1_seed_8200_plateau_model, quadratic_e1300_neu1_seed_8300_plateau_model, quadratic_e1300_neu1_seed_8400_plateau_model, quadratic_e1300_neu1_seed_8500_plateau_model, quadratic_e1300_neu1_seed_8600_plateau_model, quadratic_e1300_neu1_seed_8700_plateau_model. See the tool's docstring for the method: lambda_min / l_eff, where l_eff is the lowest point down to which the polynomial stays as good as on [lambda_min, lambda_max] (its normalized residual within 0% of its largest value there). Median by condition number, interquartile range in brackets; scanned down to lambda_min / 1e+04.

## Hypotheses, stated before the run

- The head's, written before the run (5 November). At small kappa, lambda_min / l_eff is well above 1 for every model: the network acts as if kappa were larger. Then the next arm would be an input that resolves small eigenvalues (for example log eigenvalues) instead of capacity. At large kappa, where the models win, lambda_min / l_eff is close to 1. If instead it is close to 1 at small kappa too, the polynomial is aimed at the right interval but suboptimal on it, which points to optimization (H2 of sessions/tasks/2026-11-05_small_kappa.md).
- What the run can test: where each polynomial stops being as good as on its own spectrum, below lambda_min. It cannot say why the network chose that interval, nor whether another input would change it.

## Part A's held-out draw (640)

| Polynomial | 0 to 1e+02 | 1e+02 to 3e+02 | 3e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to inf |
|---|---|---|---|---|---|
| (matrices) | 6 | 8 | 56 | 343 | 227 |
| composition 2 x 6 (degree 63) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1.01) | 1.03 (1.02 to 1.04) |
| composition 5 x 3 (degree 124) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1) | 1.01 (1 to 1.01) |
| quadratic_e1300_exact_seed_8000_plateau_model | 2.09 (1.29 to 3.1) | 1.96 (1.59 to 2.26) | 2.35 (2.09 to 2.82) | 1.06 (1.01 to 1.59) | 3.38 (2.79 to 3.67) |
| quadratic_e1300_exact_seed_8100_plateau_model | 1.18 (1.12 to 1.22) | 3.3 (2.78 to 3.66) | 3.22 (2.3 to 3.79) | 1.61 (1.17 to 2.13) | 1.9 (1.02 to 2.29) |
| quadratic_e1300_exact_seed_8200_plateau_model | 1.53 (1.18 to 2.05) | 1.53 (1.38 to 1.68) | 1.61 (1.11 to 2.01) | 1.28 (1.01 to 1.67) | 5.15 (3.88 to 6.63) |
| quadratic_e1300_exact_seed_8300_plateau_model | 1.33 (1.1 to 1.57) | 1.4 (1.31 to 1.44) | 1.64 (1.4 to 1.92) | 1.19 (1.01 to 1.59) | 6.73 (4.84 to 9.13) |
| quadratic_e1300_neu1_seed_8000_plateau_model | 1.69 (1.24 to 1.88) | 1.3 (1.29 to 1.34) | 1.12 (1 to 1.49) | 1.03 (1.01 to 1.13) | 2.94 (2.43 to 3.34) |
| quadratic_e1300_neu1_seed_8100_plateau_model | 2.42 (1.69 to 2.87) | 2.15 (1.53 to 2.37) | 3.31 (1.02 to 3.51) | 1.72 (1.14 to 3.3) | 3.77 (2.77 to 4.93) |
| quadratic_e1300_neu1_seed_8200_plateau_model | 1.33 (1.18 to 1.88) | 1.34 (1.23 to 1.44) | 1.32 (1.14 to 1.82) | 1.42 (1.01 to 5.18) | 3.44 (2.53 to 4.43) |
| quadratic_e1300_neu1_seed_8300_plateau_model | 1.83 (1.54 to 2.03) | 1.52 (1.23 to 1.68) | 1.06 (1 to 1.29) | 1.75 (1.08 to 2.64) | 2.79 (2.48 to 3.12) |
| quadratic_e1300_neu1_seed_8400_plateau_model | 2.04 (1.92 to 2.19) | 1.27 (1.13 to 1.55) | 2.59 (2.27 to 3.08) | 6.3 (1.11 to 8.17) | 3.1 (2.23 to 4.39) |
| quadratic_e1300_neu1_seed_8500_plateau_model | 1.3 (1.18 to 1.33) | 1.61 (1.47 to 1.69) | 1.5 (1.25 to 1.68) | 3.61 (2.82 to 4.24) | 2.48 (1.78 to 3.13) |
| quadratic_e1300_neu1_seed_8600_plateau_model | 1.2 (1.16 to 1.35) | 1.3 (1.24 to 1.55) | 1.53 (1.01 to 2.45) | 5.24 (1.29 to 7.09) | 1.9 (1.28 to 2.72) |
| quadratic_e1300_neu1_seed_8700_plateau_model | 1.19 (1.13 to 1.25) | 1.29 (1.21 to 1.33) | 1.2 (1.03 to 1.33) | 3.07 (1.01 to 4.17) | 2.81 (2.11 to 3.56) |

Chebyshev-equivalent degree, median: on [lambda_min, lambda_max] -> on [l_eff, lambda_max] (nan where the residual is at the float64 floor).

| Polynomial | 0 to 1e+02 | 1e+02 to 3e+02 | 3e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to inf |
|---|---|---|---|---|---|
| composition 2 x 6 (degree 63) | 63 -> 63 | 63 -> 63 | 63 -> 63 | 63 -> 63 | 63 -> 64 |
| composition 5 x 3 (degree 124) | 124 -> 124 | 124 -> 124 | 124 -> 124 | 124 -> 124 | 124 -> 124 |
| quadratic_e1300_exact_seed_8000_plateau_model | 18 -> 21 | 31 -> 45 | 49 -> 82 | 58 -> 63 | 132 -> 250 |
| quadratic_e1300_exact_seed_8100_plateau_model | 20 -> 21 | 33 -> 57 | 58 -> 104 | 99 -> 127 | 135 -> 188 |
| quadratic_e1300_exact_seed_8200_plateau_model | 20 -> 22 | 31 -> 38 | 40 -> 60 | 75 -> 87 | 138 -> 314 |
| quadratic_e1300_exact_seed_8300_plateau_model | 21 -> 21 | 32 -> 37 | 46 -> 63 | 86 -> 102 | 144 -> 363 |
| quadratic_e1300_neu1_seed_8000_plateau_model | 26 -> 36 | 41 -> 46 | 41 -> 44 | 66 -> 67 | 150 -> 265 |
| quadratic_e1300_neu1_seed_8100_plateau_model | 26 -> 42 | 41 -> 57 | 44 -> 75 | 57 -> 67 | 116 -> 229 |
| quadratic_e1300_neu1_seed_8200_plateau_model | 27 -> 33 | 46 -> 52 | 44 -> 50 | 59 -> 69 | 126 -> 232 |
| quadratic_e1300_neu1_seed_8300_plateau_model | 28 -> 34 | 44 -> 50 | 49 -> 53 | 64 -> 85 | 124 -> 214 |
| quadratic_e1300_neu1_seed_8400_plateau_model | 24 -> 41 | 41 -> 49 | 39 -> 64 | 49 -> 145 | 123 -> 218 |
| quadratic_e1300_neu1_seed_8500_plateau_model | 26 -> 28 | 43 -> 54 | 47 -> 62 | 54 -> 105 | 108 -> 172 |
| quadratic_e1300_neu1_seed_8600_plateau_model | 24 -> 26 | 36 -> 43 | 39 -> 42 | 52 -> 145 | 128 -> 177 |
| quadratic_e1300_neu1_seed_8700_plateau_model | 24 -> 28 | 38 -> 41 | 43 -> 47 | 46 -> 82 | 115 -> 198 |

## Part D's dimension-1000 set: kappa below 1e3 (all 1049) and every 8th above (1144)

| Polynomial | 0 to 1e+02 | 1e+02 to 3e+02 | 3e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to inf |
|---|---|---|---|---|---|
| (matrices) | 107 | 208 | 734 | 650 | 494 |
| composition 2 x 6 (degree 63) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1.01) | 1.03 (1.02 to 1.04) |
| composition 5 x 3 (degree 124) | 1 (1 to 1.06) | 1 (1 to 1) | 1 (1 to 1) | 1 (1 to 1) | 1.01 (1 to 1.01) |
| quadratic_e1300_exact_seed_8000_plateau_model | 1.57 (1.24 to 2.91) | 2.02 (1.64 to 2.45) | 2.19 (1.95 to 2.51) | 1.13 (1.01 to 1.67) | 3.27 (2.81 to 3.65) |
| quadratic_e1300_exact_seed_8100_plateau_model | 1.29 (1.14 to 2.17) | 3.55 (2.82 to 4.14) | 3.02 (2.31 to 3.86) | 1.56 (1.11 to 2.12) | 1.48 (1.01 to 2.29) |
| quadratic_e1300_exact_seed_8200_plateau_model | 1.71 (1.3 to 2.11) | 1.51 (1.35 to 1.77) | 1.71 (1.18 to 2.1) | 1.25 (1.01 to 1.75) | 5.51 (3.75 to 6.8) |
| quadratic_e1300_exact_seed_8300_plateau_model | 1.51 (1.22 to 1.69) | 1.44 (1.32 to 1.62) | 1.64 (1.42 to 1.86) | 1.16 (1.01 to 1.67) | 7.47 (4.7 to 9.64) |
| quadratic_e1300_neu1_seed_8000_plateau_model | 1.66 (1.32 to 2.11) | 1.3 (1.25 to 1.36) | 1.26 (1.01 to 1.55) | 1.04 (1.01 to 1.15) | 2.9 (2.44 to 3.37) |
| quadratic_e1300_neu1_seed_8100_plateau_model | 1.72 (1.4 to 2.3) | 2.11 (1.28 to 2.55) | 3.38 (1.78 to 3.57) | 1.83 (1.13 to 3.27) | 4 (2.62 to 5.03) |
| quadratic_e1300_neu1_seed_8200_plateau_model | 1.33 (1.15 to 1.9) | 1.33 (1.15 to 1.5) | 1.31 (1.12 to 1.81) | 1.46 (1.01 to 5.31) | 3.63 (2.5 to 4.58) |
| quadratic_e1300_neu1_seed_8300_plateau_model | 1.79 (1.43 to 2.22) | 1.41 (1.21 to 1.74) | 1.04 (1 to 1.23) | 1.71 (1.08 to 2.78) | 2.78 (2.44 to 3.15) |
| quadratic_e1300_neu1_seed_8400_plateau_model | 1.93 (1.48 to 2.28) | 1.4 (1.25 to 1.68) | 2.6 (2.21 to 2.94) | 6.21 (1.12 to 8.17) | 3.49 (2.18 to 4.75) |
| quadratic_e1300_neu1_seed_8500_plateau_model | 1.29 (1.15 to 1.51) | 1.61 (1.46 to 1.73) | 1.53 (1.27 to 1.69) | 3.57 (2.71 to 4.17) | 2.58 (1.82 to 3.24) |
| quadratic_e1300_neu1_seed_8600_plateau_model | 1.17 (1.13 to 1.28) | 1.47 (1.28 to 1.6) | 2.06 (1.01 to 2.58) | 4.78 (1.11 to 6.73) | 2.05 (1.29 to 2.97) |
| quadratic_e1300_neu1_seed_8700_plateau_model | 1.16 (1.05 to 1.24) | 1.24 (1.2 to 1.29) | 1.13 (1 to 1.31) | 3.01 (1.01 to 4.14) | 3 (2.13 to 3.69) |

Chebyshev-equivalent degree, median: on [lambda_min, lambda_max] -> on [l_eff, lambda_max] (nan where the residual is at the float64 floor).

| Polynomial | 0 to 1e+02 | 1e+02 to 3e+02 | 3e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to inf |
|---|---|---|---|---|---|
| composition 2 x 6 (degree 63) | 63 -> 63 | 63 -> 63 | 63 -> 63 | 63 -> 63 | 63 -> 64 |
| composition 5 x 3 (degree 124) | 124 -> 124 | 124 -> 124 | 124 -> 124 | 124 -> 124 | 124 -> 124 |
| quadratic_e1300_exact_seed_8000_plateau_model | 19 -> 21 | 32 -> 45 | 50 -> 80 | 58 -> 63 | 128 -> 244 |
| quadratic_e1300_exact_seed_8100_plateau_model | 20 -> 22 | 35 -> 72 | 60 -> 106 | 98 -> 126 | 129 -> 159 |
| quadratic_e1300_exact_seed_8200_plateau_model | 20 -> 26 | 31 -> 38 | 42 -> 62 | 76 -> 86 | 132 -> 311 |
| quadratic_e1300_exact_seed_8300_plateau_model | 22 -> 22 | 33 -> 43 | 47 -> 63 | 85 -> 102 | 133 -> 359 |
| quadratic_e1300_neu1_seed_8000_plateau_model | 27 -> 40 | 40 -> 47 | 42 -> 45 | 66 -> 67 | 144 -> 257 |
| quadratic_e1300_neu1_seed_8100_plateau_model | 27 -> 40 | 42 -> 57 | 43 -> 77 | 57 -> 68 | 113 -> 226 |
| quadratic_e1300_neu1_seed_8200_plateau_model | 28 -> 33 | 48 -> 52 | 44 -> 50 | 59 -> 69 | 121 -> 229 |
| quadratic_e1300_neu1_seed_8300_plateau_model | 28 -> 39 | 44 -> 53 | 49 -> 53 | 63 -> 85 | 120 -> 210 |
| quadratic_e1300_neu1_seed_8400_plateau_model | 25 -> 39 | 43 -> 51 | 39 -> 63 | 49 -> 143 | 116 -> 218 |
| quadratic_e1300_neu1_seed_8500_plateau_model | 27 -> 30 | 44 -> 55 | 47 -> 61 | 53 -> 106 | 104 -> 169 |
| quadratic_e1300_neu1_seed_8600_plateau_model | 25 -> 27 | 36 -> 44 | 40 -> 63 | 51 -> 143 | 122 -> 177 |
| quadratic_e1300_neu1_seed_8700_plateau_model | 26 -> 27 | 38 -> 41 | 44 -> 48 | 46 -> 82 | 111 -> 194 |
