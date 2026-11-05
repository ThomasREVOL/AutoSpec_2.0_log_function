# Step 1 by condition number

Written by `phase1_logm/tools/step1/condition_number.py` on 2026-11-04 23:32, seed 20261103. Scores as in `step1_matrix_product_baselines.md` (held-out means, eigenvalue level, float64); kappa = lambda_max / lambda_min.

## Hypotheses, stated before the run

- The quadratic arm's speedup over Chebyshev of degree 10 grows with kappa (Part A: about 4, 9 and 21 times in the bands below 1e3, 1e3 to 1e4 and 1e4 to 1e5) and keeps growing to 1e5; at 1e6, the edge of the training range, it may stop. Its fraction of the optimum at 10 products also grows with kappa.
- Chebyshev of degree 10 and the composition depend almost only on kappa, so mapped and natural spectra of the same kappa give scores within about 10% for them; for the models the difference may be larger.
- The well-conditioned matrices carry a larger share of L_obj than of the matrices (Oleg's suspicion), by a factor of 3 or more for kappa below 1e3, since their scores are several times lower.
- Added on 4 November by the head, before the rerun with the models trained without the cond penalty (loss log_ratio_exp, listed first): without the penalty, the decline past kappa = 3e4 and the collapse above 1e5 disappear (under it, the loss balance of `step1_loss_balance.md` predicted a zero score at kappa = 1.2e5); the new models stay above the composition of degree 5 x 3 from 3e4 up to 1e6. (The first run compared the models with the composition of degree 2 x 6, called the optimum at 10 products; Part A's search shows that 5 x 3 is the best composition at that cost, so the comparison now uses it.)
- Added on 4 November by Code, before the rerun with the models trained with state_norm exact ("exact" in their names, listed first; their hypotheses are in step1_exact_checks.md). Under exact the polynomial depends only on the 10 eigenvalues the network sees, and Part F found the rms models' polynomials as good on the whole interval as at the eigenvalues. So the exact models stay above the 5 x 3 composition from 3e4 to 1e6 on both kinds of spectra, about 4 to 5 times it at natural 1e6 like the rms models; none falls below it on mapped spectra at 1e6 (the rms seed 8000: 0.58 times it); and from 1e5 each exact model's mapped ratio is within 20% of its natural one.

## The training range

Training-like spectra, 1000 at each training size (the trainer keeps 1000 per size):

| Size | kappa: min | median | 99th percentile | max |
|---|---|---|---|---|
| 100 | 1.76 | 588 | 7.7e+03 | 9.71e+03 |
| 200 | 1.37 | 819 | 9.4e+03 | 1.38e+04 |
| 500 | 1.85 | 1.8e+03 | 1.93e+04 | 2.4e+04 |
| 1000 | 40.9 | 6.4e+03 | 7.69e+04 | 9.92e+04 |
| 2000 | 93.3 | 6.69e+04 | 7.62e+05 | 9.62e+05 |

Above about 9.6e+05 the spectra are out of the training distribution; the 1e6 band is the edge of the training range (only the largest training size reaches it).

## 1. Part A's test draw, by condition number

Held-out half of Part A's draw (640 spectra, dimension 1000). Mean score:

| Method | 0 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 |
|---|---|---|---|---|
| (matrices) | 6 | 64 | 343 | 227 |
| Chebyshev, degree 10 (the trainer's reference, 9 products) | 9.2 | 11.6 | 12.0 | 12.1 |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 47.6 | 99.3 | 128.1 | 135.4 |
| Newton-Schulz, 6 steps (10 products) | 6.4 | 6.4 | 6.4 | 6.4 |
| Polar Express-style, degree 2 x 6 (10 products) | 88.2 | 218.8 | 346.3 | 397.1 |
| Polar Express-style, degree 5 x 3 (10 products) | 174.9 | 499.6 | 1015.6 | 1404.9 |
| Neumann series, 1024 terms (18 products) | 102.4 | 102.4 | 102.4 | 102.4 |
| Chebyshev, degree 1023 (the composition, 18 products) | 210.0 | 2013.2 | 11870.4 | 28930.4 |
| quadratic_e1300_exact_seed_8000_plateau_model | 23.7 | 155.2 | 324.5 | 1792.2 |
| quadratic_e1300_exact_seed_8100_plateau_model | 25.8 | 196.9 | 719.9 | 2105.5 |
| quadratic_e1300_exact_seed_8200_plateau_model | 25.6 | 120.4 | 464.9 | 1948.3 |
| quadratic_e1300_exact_seed_8300_plateau_model | 28.0 | 142.2 | 576.8 | 1982.7 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 16.4 | 106.2 | 459.2 | 1959.1 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 19.4 | 107.7 | 393.4 | 1975.4 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 19.3 | 103.8 | 362.7 | 1608.0 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 13.3 | 96.9 | 356.7 | 1463.4 |
| quadratic_e1300_seed_7000_final_model | 26.2 | 46.2 | 112.5 | 257.9 |
| quadratic_e1300_seed_8000_plateau_model | 18.2 | 50.6 | 112.0 | 243.7 |
| quadratic_e1300_seed_8100_plateau_model | 18.8 | 45.6 | 107.8 | 257.4 |
| quadratic_e1300_seed_8200_plateau_model | 25.8 | 47.4 | 106.1 | 258.6 |
| quadratic_e1300_seed_8300_plateau_model | 15.0 | 48.9 | 112.4 | 245.4 |
| quadratic_e400_seed_8000_plateau_model | 17.5 | 53.5 | 112.8 | 245.1 |
| quadratic_e400_seed_8300_plateau_model | 17.6 | 44.1 | 108.8 | 231.4 |
| quadratic_e400_seed_9900_plateau_model | 16.2 | 37.1 | 109.3 | 221.4 |
| linear_e1300_nocond_seed_6000_plateau_model | 9.6 | 13.5 | 14.2 | 14.3 |
| linear_e1300_nocond_seed_7000_plateau_model | 8.9 | 13.4 | 14.2 | 14.3 |
| linear_e1300_seed_6000_final_model | 8.3 | 11.3 | 12.0 | 12.1 |
| linear_e1300_seed_7000_final_model | 7.1 | 9.7 | 10.0 | 10.0 |

The models' speedup over Chebyshev of degree 10, and their score over the composition of degree 5 x 3 (the best composition at 10 products, Part A): ratios of the band means; in brackets, the share of the band's matrices on which the model scores above the composition.

| Model | 0 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 |
|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model, speedup | 2.6 | 13.4 | 27.0 | 148.3 |
| quadratic_e1300_exact_seed_8100_plateau_model, speedup | 2.8 | 17.0 | 59.9 | 174.2 |
| quadratic_e1300_exact_seed_8200_plateau_model, speedup | 2.8 | 10.4 | 38.7 | 161.2 |
| quadratic_e1300_exact_seed_8300_plateau_model, speedup | 3.0 | 12.3 | 48.0 | 164.0 |
| quadratic_e1300_nocond_seed_8000_plateau_model, speedup | 1.8 | 9.2 | 38.2 | 162.1 |
| quadratic_e1300_nocond_seed_8100_plateau_model, speedup | 2.1 | 9.3 | 32.7 | 163.4 |
| quadratic_e1300_nocond_seed_8200_plateau_model, speedup | 2.1 | 9.0 | 30.2 | 133.0 |
| quadratic_e1300_nocond_seed_8300_plateau_model, speedup | 1.4 | 8.4 | 29.7 | 121.1 |
| quadratic_e1300_seed_7000_final_model, speedup | 2.8 | 4.0 | 9.4 | 21.3 |
| quadratic_e1300_seed_8000_plateau_model, speedup | 2.0 | 4.4 | 9.3 | 20.2 |
| quadratic_e1300_seed_8100_plateau_model, speedup | 2.0 | 3.9 | 9.0 | 21.3 |
| quadratic_e1300_seed_8200_plateau_model, speedup | 2.8 | 4.1 | 8.8 | 21.4 |
| quadratic_e1300_seed_8300_plateau_model, speedup | 1.6 | 4.2 | 9.3 | 20.3 |
| quadratic_e400_seed_8000_plateau_model, speedup | 1.9 | 4.6 | 9.4 | 20.3 |
| quadratic_e400_seed_8300_plateau_model, speedup | 1.9 | 3.8 | 9.0 | 19.1 |
| quadratic_e400_seed_9900_plateau_model, speedup | 1.8 | 3.2 | 9.1 | 18.3 |
| linear_e1300_nocond_seed_6000_plateau_model, speedup | 1.0 | 1.2 | 1.2 | 1.2 |
| linear_e1300_nocond_seed_7000_plateau_model, speedup | 1.0 | 1.2 | 1.2 | 1.2 |
| linear_e1300_seed_6000_final_model, speedup | 0.9 | 1.0 | 1.0 | 1.0 |
| linear_e1300_seed_7000_final_model, speedup | 0.8 | 0.8 | 0.8 | 0.8 |
| quadratic_e1300_exact_seed_8000_plateau_model, over 5 x 3 | 0.14 (0%) | 0.31 (0%) | 0.32 (0%) | 1.28 (60%) |
| quadratic_e1300_exact_seed_8100_plateau_model, over 5 x 3 | 0.15 (0%) | 0.39 (0%) | 0.71 (0%) | 1.50 (59%) |
| quadratic_e1300_exact_seed_8200_plateau_model, over 5 x 3 | 0.15 (0%) | 0.24 (0%) | 0.46 (0%) | 1.39 (62%) |
| quadratic_e1300_exact_seed_8300_plateau_model, over 5 x 3 | 0.16 (0%) | 0.28 (0%) | 0.57 (0%) | 1.41 (65%) |
| quadratic_e1300_nocond_seed_8000_plateau_model, over 5 x 3 | 0.09 (0%) | 0.21 (0%) | 0.45 (0%) | 1.39 (67%) |
| quadratic_e1300_nocond_seed_8100_plateau_model, over 5 x 3 | 0.11 (0%) | 0.22 (0%) | 0.39 (0%) | 1.41 (64%) |
| quadratic_e1300_nocond_seed_8200_plateau_model, over 5 x 3 | 0.11 (0%) | 0.21 (0%) | 0.36 (0%) | 1.14 (54%) |
| quadratic_e1300_nocond_seed_8300_plateau_model, over 5 x 3 | 0.08 (0%) | 0.19 (0%) | 0.35 (0%) | 1.04 (39%) |
| quadratic_e1300_seed_7000_final_model, over 5 x 3 | 0.15 (0%) | 0.09 (0%) | 0.11 (0%) | 0.18 (0%) |
| quadratic_e1300_seed_8000_plateau_model, over 5 x 3 | 0.10 (0%) | 0.10 (0%) | 0.11 (0%) | 0.17 (0%) |
| quadratic_e1300_seed_8100_plateau_model, over 5 x 3 | 0.11 (0%) | 0.09 (0%) | 0.11 (0%) | 0.18 (0%) |
| quadratic_e1300_seed_8200_plateau_model, over 5 x 3 | 0.15 (0%) | 0.09 (0%) | 0.10 (0%) | 0.18 (0%) |
| quadratic_e1300_seed_8300_plateau_model, over 5 x 3 | 0.09 (0%) | 0.10 (0%) | 0.11 (0%) | 0.17 (0%) |
| quadratic_e400_seed_8000_plateau_model, over 5 x 3 | 0.10 (0%) | 0.11 (0%) | 0.11 (0%) | 0.17 (0%) |
| quadratic_e400_seed_8300_plateau_model, over 5 x 3 | 0.10 (0%) | 0.09 (0%) | 0.11 (0%) | 0.16 (0%) |
| quadratic_e400_seed_9900_plateau_model, over 5 x 3 | 0.09 (0%) | 0.07 (0%) | 0.11 (0%) | 0.16 (0%) |
| linear_e1300_nocond_seed_6000_plateau_model, over 5 x 3 | 0.06 (0%) | 0.03 (0%) | 0.01 (0%) | 0.01 (0%) |
| linear_e1300_nocond_seed_7000_plateau_model, over 5 x 3 | 0.05 (0%) | 0.03 (0%) | 0.01 (0%) | 0.01 (0%) |
| linear_e1300_seed_6000_final_model, over 5 x 3 | 0.05 (0%) | 0.02 (0%) | 0.01 (0%) | 0.01 (0%) |
| linear_e1300_seed_7000_final_model, over 5 x 3 | 0.04 (0%) | 0.02 (0%) | 0.01 (0%) | 0.01 (0%) |

## 2. Prescribed condition number

Mapped: the 640 spectra of part 1 mapped to the target exactly. Natural: the generator's own spectra within a factor 10^0.25 of the target (the bands of adjacent targets touch), dimension 1000 below 1e5 and 2000 from 1e5. Mean score, mapped / natural. 1e6 is the edge of the training range; the mapped spectra keep dimension 1000, whose training spectra stop near 1e5, so from 1e5 on they are a size-condition pair the training never shows, while the natural ones are not.

| Method | 1e3 | 3e3 | 1e4 | 3e4 | 1e5 | 3e5 | 1e6 (edge) |
|---|---|---|---|---|---|---|---|
| (matrices, mapped / natural) | 640 / 654 | 640 / 1519 | 640 / 1467 | 640 / 1062 | 640 / 1548 | 640 / 1095 | 640 / 167 |
| Chebyshev, degree 10 (the trainer's reference, 9 products) | 11.9 / 11.9 | 12.0 / 12.0 | 12.1 / 12.1 | 12.1 / 12.1 | 12.1 / 12.1 | 12.1 / 12.1 | 12.1 / 12.1 |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 113.8 / 115.3 | 127.6 / 127.6 | 133.9 / 133.7 | 135.9 / 135.8 | 136.6 / 136.6 | 136.8 / 136.8 | 136.9 / 136.9 |
| Newton-Schulz, 6 steps (10 products) | 6.4 / 6.4 | 6.4 / 6.4 | 6.4 / 6.4 | 6.4 / 6.4 | 6.4 / 6.4 | 6.4 / 6.4 | 6.4 / 6.4 |
| Polar Express-style, degree 2 x 6 (10 products) | 269.6 / 277.6 | 340.5 / 341.3 | 384.4 / 383.2 | 400.6 / 399.6 | 406.8 / 406.6 | 408.7 / 408.6 | 409.3 / 409.2 |
| Polar Express-style, degree 5 x 3 (10 products) | 652.0 / 685.4 | 959.6 / 970.7 | 1271.5 / 1264.7 | 1443.2 / 1432.0 | 1523.4 / 1521.0 | 1549.1 / 1547.7 | 1558.4 / 1556.6 |
| Neumann series, 1024 terms (18 products) | 102.4 / 102.4 | 102.4 / 102.4 | 102.4 / 102.4 | 102.4 / 102.4 | 102.4 / 102.4 | 102.4 / 102.4 | 102.4 / 102.4 |
| Chebyshev, degree 1023 (the composition, 18 products) | 3602.6 / 4260.9 | 10800.9 / 10630.5 | 19093.4 / 19229.2 | 31313.4 / 30693.0 | 50931.3 / 50811.0 | 71994.7 / 70852.0 | 90436.0 / 85807.0 |
| quadratic_e1300_exact_seed_8000_plateau_model | 204.5 / 209.2 | 315.1 / 291.6 | 617.0 / 667.2 | 2052.6 / 1992.1 | 4865.0 / 5197.9 | 6711.9 / 7388.7 | 6097.6 / 7330.0 |
| quadratic_e1300_exact_seed_8100_plateau_model | 334.9 / 375.7 | 616.1 / 655.1 | 1074.5 / 1006.1 | 2339.2 / 2252.1 | 7234.5 / 7071.4 | 13130.1 / 12272.4 | 12794.2 / 12773.0 |
| quadratic_e1300_exact_seed_8200_plateau_model | 189.9 / 214.6 | 425.2 / 445.4 | 675.2 / 759.1 | 2215.2 / 2145.2 | 6244.6 / 6507.1 | 9748.0 / 9461.5 | 9431.3 / 9464.6 |
| quadratic_e1300_exact_seed_8300_plateau_model | 218.2 / 248.8 | 546.5 / 576.5 | 741.9 / 843.7 | 2239.4 / 2156.3 | 6379.6 / 6685.2 | 11805.3 / 11119.2 | 11593.9 / 11310.6 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 155.9 / 187.5 | 370.1 / 388.7 | 834.7 / 877.3 | 2152.6 / 2139.0 | 4792.5 / 4900.0 | 5655.3 / 6592.1 | 905.4 / 6674.9 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 146.4 / 167.2 | 343.9 / 365.6 | 635.0 / 726.9 | 2127.6 / 2214.9 | 4738.9 / 5520.8 | 6603.5 / 7612.5 | 5434.7 / 7741.5 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 138.8 / 151.4 | 268.4 / 288.9 | 748.8 / 777.4 | 1724.7 / 1695.7 | 4139.7 / 4202.4 | 6916.2 / 7036.5 | 6360.9 / 7516.1 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 167.9 / 175.2 | 295.4 / 293.9 | 689.8 / 711.4 | 1525.3 / 1555.0 | 4538.2 / 4836.4 | 7968.8 / 8287.4 | 4387.7 / 8451.1 |
| quadratic_e1300_seed_7000_final_model | 46.6 / 53.1 | 93.2 / 97.4 | 187.5 / 187.6 | 288.1 / 278.4 | 148.6 / 160.0 | 29.8 / 36.2 | 38.7 / 37.5 |
| quadratic_e1300_seed_8000_plateau_model | 54.5 / 59.5 | 94.4 / 98.2 | 179.7 / 179.8 | 302.6 / 272.5 | 145.8 / 143.9 | 93.6 / 88.9 | 65.8 / 65.5 |
| quadratic_e1300_seed_8100_plateau_model | 49.3 / 53.1 | 88.2 / 92.5 | 181.0 / 184.4 | 291.2 / 280.8 | 166.4 / 168.5 | 63.0 / 57.3 | 27.2 / 24.3 |
| quadratic_e1300_seed_8200_plateau_model | 49.5 / 53.5 | 86.9 / 90.9 | 184.9 / 188.3 | 294.0 / 279.8 | 164.5 / 164.3 | 65.4 / 63.5 | 22.9 / 26.0 |
| quadratic_e1300_seed_8300_plateau_model | 50.6 / 55.7 | 93.9 / 98.0 | 183.5 / 184.0 | 285.1 / 271.3 | 142.1 / 151.5 | 75.0 / 80.6 | 44.5 / 52.7 |
| quadratic_e400_seed_8000_plateau_model | 60.8 / 64.2 | 93.9 / 98.1 | 185.3 / 186.3 | 280.7 / 265.6 | 147.9 / 152.8 | 85.2 / 87.0 | 54.6 / 63.0 |
| quadratic_e400_seed_8300_plateau_model | 54.4 / 56.8 | 85.6 / 90.6 | 194.9 / 192.8 | 240.0 / 237.8 | 154.2 / 162.4 | 104.4 / 112.6 | 76.6 / 90.3 |
| quadratic_e400_seed_9900_plateau_model | 46.7 / 53.0 | 93.7 / 97.3 | 176.5 / 178.9 | 234.4 / 230.9 | 143.9 / 139.9 | 86.0 / 76.7 | 57.0 / 59.0 |
| linear_e1300_nocond_seed_6000_plateau_model | 14.0 / 14.0 | 14.2 / 14.2 | 14.1 / 14.3 | 13.0 / 14.2 | 6.0 / 14.3 | -23.8 / 14.3 | -161.2 / 14.3 |
| linear_e1300_nocond_seed_7000_plateau_model | 13.8 / 13.9 | 14.2 / 14.2 | 14.2 / 14.2 | 13.0 / 14.2 | 5.0 / 14.2 | -26.6 / 14.1 | -176.7 / 14.3 |
| linear_e1300_seed_6000_final_model | 11.8 / 11.9 | 12.0 / 12.0 | 12.0 / 12.1 | 12.0 / 12.1 | 12.0 / 12.0 | 12.0 / 12.0 | 11.9 / 12.1 |
| linear_e1300_seed_7000_final_model | 9.9 / 9.9 | 10.0 / 10.0 | 10.0 / 10.0 | 10.1 / 10.0 | 10.0 / 9.9 | 3.5 / 10.0 | -18.2 / 10.0 |

Speedup over Chebyshev of degree 10, mapped / natural:

| Model | 1e3 | 3e3 | 1e4 | 3e4 | 1e5 | 3e5 | 1e6 (edge) |
|---|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 17.2 / 17.6 | 26.2 / 24.3 | 51.1 / 55.3 | 169.8 / 164.8 | 402.1 / 429.7 | 554.7 / 610.7 | 503.9 / 605.8 |
| quadratic_e1300_exact_seed_8100_plateau_model | 28.2 / 31.6 | 51.3 / 54.5 | 89.0 / 83.3 | 193.5 / 186.3 | 598.0 / 584.5 | 1085.2 / 1014.3 | 1057.4 / 1055.7 |
| quadratic_e1300_exact_seed_8200_plateau_model | 16.0 / 18.1 | 35.4 / 37.1 | 55.9 / 62.9 | 183.2 / 177.4 | 516.2 / 537.9 | 805.7 / 782.0 | 779.5 / 782.2 |
| quadratic_e1300_exact_seed_8300_plateau_model | 18.4 / 20.9 | 45.5 / 48.0 | 61.4 / 69.9 | 185.2 / 178.3 | 527.3 / 552.6 | 975.7 / 919.0 | 958.2 / 934.8 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 13.1 / 15.8 | 30.8 / 32.3 | 69.1 / 72.7 | 178.0 / 176.9 | 396.2 / 405.0 | 467.4 / 544.8 | 74.8 / 551.7 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 12.3 / 14.1 | 28.6 / 30.4 | 52.6 / 60.2 | 176.0 / 183.2 | 391.7 / 456.4 | 545.8 / 629.2 | 449.2 / 639.8 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 11.7 / 12.7 | 22.3 / 24.0 | 62.0 / 64.4 | 142.6 / 140.2 | 342.2 / 347.4 | 571.6 / 581.6 | 525.7 / 621.2 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 14.1 / 14.7 | 24.6 / 24.5 | 57.1 / 58.9 | 126.1 / 128.6 | 375.1 / 399.8 | 658.6 / 685.0 | 362.6 / 698.5 |
| quadratic_e1300_seed_7000_final_model | 3.9 / 4.5 | 7.8 / 8.1 | 15.5 / 15.5 | 23.8 / 23.0 | 12.3 / 13.2 | 2.5 / 3.0 | 3.2 / 3.1 |
| quadratic_e1300_seed_8000_plateau_model | 4.6 / 5.0 | 7.9 / 8.2 | 14.9 / 14.9 | 25.0 / 22.5 | 12.1 / 11.9 | 7.7 / 7.4 | 5.4 / 5.4 |
| quadratic_e1300_seed_8100_plateau_model | 4.2 / 4.5 | 7.3 / 7.7 | 15.0 / 15.3 | 24.1 / 23.2 | 13.8 / 13.9 | 5.2 / 4.7 | 2.2 / 2.0 |
| quadratic_e1300_seed_8200_plateau_model | 4.2 / 4.5 | 7.2 / 7.6 | 15.3 / 15.6 | 24.3 / 23.1 | 13.6 / 13.6 | 5.4 / 5.2 | 1.9 / 2.1 |
| quadratic_e1300_seed_8300_plateau_model | 4.3 / 4.7 | 7.8 / 8.2 | 15.2 / 15.2 | 23.6 / 22.4 | 11.7 / 12.5 | 6.2 / 6.7 | 3.7 / 4.4 |
| quadratic_e400_seed_8000_plateau_model | 5.1 / 5.4 | 7.8 / 8.2 | 15.3 / 15.4 | 23.2 / 22.0 | 12.2 / 12.6 | 7.0 / 7.2 | 4.5 / 5.2 |
| quadratic_e400_seed_8300_plateau_model | 4.6 / 4.8 | 7.1 / 7.5 | 16.1 / 16.0 | 19.9 / 19.7 | 12.7 / 13.4 | 8.6 / 9.3 | 6.3 / 7.5 |
| quadratic_e400_seed_9900_plateau_model | 3.9 / 4.5 | 7.8 / 8.1 | 14.6 / 14.8 | 19.4 / 19.1 | 11.9 / 11.6 | 7.1 / 6.3 | 4.7 / 4.9 |
| linear_e1300_nocond_seed_6000_plateau_model | 1.2 / 1.2 | 1.2 / 1.2 | 1.2 / 1.2 | 1.1 / 1.2 | 0.5 / 1.2 | -2.0 / 1.2 | -13.3 / 1.2 |
| linear_e1300_nocond_seed_7000_plateau_model | 1.2 / 1.2 | 1.2 / 1.2 | 1.2 / 1.2 | 1.1 / 1.2 | 0.4 / 1.2 | -2.2 / 1.2 | -14.6 / 1.2 |
| linear_e1300_seed_6000_final_model | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| linear_e1300_seed_7000_final_model | 0.8 / 0.8 | 0.8 / 0.8 | 0.8 / 0.8 | 0.8 / 0.8 | 0.8 / 0.8 | 0.3 / 0.8 | -1.5 / 0.8 |

Score over the composition of degree 5 x 3 (the best composition at 10 products), mapped / natural:

| Model | 1e3 | 3e3 | 1e4 | 3e4 | 1e5 | 3e5 | 1e6 (edge) |
|---|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 0.31 / 0.31 | 0.33 / 0.30 | 0.49 / 0.53 | 1.42 / 1.39 | 3.19 / 3.42 | 4.33 / 4.77 | 3.91 / 4.71 |
| quadratic_e1300_exact_seed_8100_plateau_model | 0.51 / 0.55 | 0.64 / 0.67 | 0.85 / 0.80 | 1.62 / 1.57 | 4.75 / 4.65 | 8.48 / 7.93 | 8.21 / 8.21 |
| quadratic_e1300_exact_seed_8200_plateau_model | 0.29 / 0.31 | 0.44 / 0.46 | 0.53 / 0.60 | 1.53 / 1.50 | 4.10 / 4.28 | 6.29 / 6.11 | 6.05 / 6.08 |
| quadratic_e1300_exact_seed_8300_plateau_model | 0.33 / 0.36 | 0.57 / 0.59 | 0.58 / 0.67 | 1.55 / 1.51 | 4.19 / 4.40 | 7.62 / 7.18 | 7.44 / 7.27 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 0.24 / 0.27 | 0.39 / 0.40 | 0.66 / 0.69 | 1.49 / 1.49 | 3.15 / 3.22 | 3.65 / 4.26 | 0.58 / 4.29 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 0.22 / 0.24 | 0.36 / 0.38 | 0.50 / 0.57 | 1.47 / 1.55 | 3.11 / 3.63 | 4.26 / 4.92 | 3.49 / 4.97 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 0.21 / 0.22 | 0.28 / 0.30 | 0.59 / 0.61 | 1.20 / 1.18 | 2.72 / 2.76 | 4.46 / 4.55 | 4.08 / 4.83 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 0.26 / 0.26 | 0.31 / 0.30 | 0.54 / 0.56 | 1.06 / 1.09 | 2.98 / 3.18 | 5.14 / 5.35 | 2.82 / 5.43 |
| quadratic_e1300_seed_7000_final_model | 0.07 / 0.08 | 0.10 / 0.10 | 0.15 / 0.15 | 0.20 / 0.19 | 0.10 / 0.11 | 0.02 / 0.02 | 0.02 / 0.02 |
| quadratic_e1300_seed_8000_plateau_model | 0.08 / 0.09 | 0.10 / 0.10 | 0.14 / 0.14 | 0.21 / 0.19 | 0.10 / 0.09 | 0.06 / 0.06 | 0.04 / 0.04 |
| quadratic_e1300_seed_8100_plateau_model | 0.08 / 0.08 | 0.09 / 0.10 | 0.14 / 0.15 | 0.20 / 0.20 | 0.11 / 0.11 | 0.04 / 0.04 | 0.02 / 0.02 |
| quadratic_e1300_seed_8200_plateau_model | 0.08 / 0.08 | 0.09 / 0.09 | 0.15 / 0.15 | 0.20 / 0.20 | 0.11 / 0.11 | 0.04 / 0.04 | 0.01 / 0.02 |
| quadratic_e1300_seed_8300_plateau_model | 0.08 / 0.08 | 0.10 / 0.10 | 0.14 / 0.15 | 0.20 / 0.19 | 0.09 / 0.10 | 0.05 / 0.05 | 0.03 / 0.03 |
| quadratic_e400_seed_8000_plateau_model | 0.09 / 0.09 | 0.10 / 0.10 | 0.15 / 0.15 | 0.19 / 0.19 | 0.10 / 0.10 | 0.05 / 0.06 | 0.04 / 0.04 |
| quadratic_e400_seed_8300_plateau_model | 0.08 / 0.08 | 0.09 / 0.09 | 0.15 / 0.15 | 0.17 / 0.17 | 0.10 / 0.11 | 0.07 / 0.07 | 0.05 / 0.06 |
| quadratic_e400_seed_9900_plateau_model | 0.07 / 0.08 | 0.10 / 0.10 | 0.14 / 0.14 | 0.16 / 0.16 | 0.09 / 0.09 | 0.06 / 0.05 | 0.04 / 0.04 |
| linear_e1300_nocond_seed_6000_plateau_model | 0.02 / 0.02 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.00 / 0.01 | -0.02 / 0.01 | -0.10 / 0.01 |
| linear_e1300_nocond_seed_7000_plateau_model | 0.02 / 0.02 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.00 / 0.01 | -0.02 / 0.01 | -0.11 / 0.01 |
| linear_e1300_seed_6000_final_model | 0.02 / 0.02 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 |
| linear_e1300_seed_7000_final_model | 0.02 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.00 / 0.01 | -0.01 / 0.01 |

## 3. The weighting: each band's share of L_obj on training-like spectra

1000 spectra per training size; L_obj = 1 / score per matrix (0 where the residual is 1 or more), the trainer's formula. Share of the matrices, then each model's share of L_obj, by band:

| | 0 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to 1e+06 |
|---|---|---|---|---|---|
| Matrices | 4.6% | 28.0% | 39.9% | 19.5% | 8.0% |
| L_obj, quadratic_e1300_exact_seed_8000_plateau_model | 54.4% | 28.7% | 15.4% | 1.4% | 0.1% |
| L_obj, quadratic_e1300_exact_seed_8100_plateau_model | 45.1% | 20.5% | 33.4% | 1.0% | 0.1% |
| L_obj, quadratic_e1300_exact_seed_8200_plateau_model | 52.6% | 33.1% | 12.8% | 1.4% | 0.1% |
| L_obj, quadratic_e1300_exact_seed_8300_plateau_model | 55.6% | 31.5% | 11.4% | 1.3% | 0.1% |
| L_obj, quadratic_e1300_nocond_seed_8000_plateau_model | 52.6% | 33.7% | 12.4% | 1.2% | 0.1% |
| L_obj, quadratic_e1300_nocond_seed_8100_plateau_model | 52.4% | 33.2% | 13.1% | 1.2% | 0.1% |
| L_obj, quadratic_e1300_nocond_seed_8200_plateau_model | 51.5% | 32.4% | 14.7% | 1.3% | 0.1% |
| L_obj, quadratic_e1300_nocond_seed_8300_plateau_model | 54.2% | 31.7% | 12.8% | 1.2% | 0.1% |
| L_obj, quadratic_e1300_seed_7000_final_model | 27.4% | 31.3% | 26.9% | 4.4% | 10.0% |
| L_obj, quadratic_e1300_seed_8000_plateau_model | 28.8% | 34.6% | 26.7% | 4.8% | 5.1% |
| L_obj, quadratic_e1300_seed_8100_plateau_model | 26.6% | 30.2% | 30.9% | 4.4% | 7.9% |
| L_obj, quadratic_e1300_seed_8200_plateau_model | 25.4% | 32.2% | 29.3% | 5.0% | 8.1% |
| L_obj, quadratic_e1300_seed_8300_plateau_model | 30.1% | 32.6% | 26.7% | 4.7% | 5.9% |
| L_obj, quadratic_e400_seed_8000_plateau_model | 30.4% | 33.9% | 25.7% | 4.7% | 5.3% |
| L_obj, quadratic_e400_seed_8300_plateau_model | 30.5% | 35.1% | 26.0% | 4.7% | 3.7% |
| L_obj, quadratic_e400_seed_9900_plateau_model | 35.2% | 34.9% | 21.2% | 4.4% | 4.4% |
| L_obj, linear_e1300_nocond_seed_6000_plateau_model | 10.6% | 27.6% | 36.7% | 17.8% | 7.3% |
| L_obj, linear_e1300_nocond_seed_7000_plateau_model | 10.2% | 28.0% | 36.7% | 17.8% | 7.2% |
| L_obj, linear_e1300_seed_6000_final_model | 11.3% | 27.3% | 36.5% | 17.7% | 7.2% |
| L_obj, linear_e1300_seed_7000_final_model | 20.8% | 24.3% | 32.7% | 15.8% | 6.4% |

Mean L_obj per matrix, by band (the factor by which a matrix of the band outweighs the average one is this over the overall mean):

| Model | Overall | 0 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to 1e+06 |
|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 0.0091 | 0.1084 | 0.0093 | 0.0035 | 0.0007 | 0.0001 |
| quadratic_e1300_exact_seed_8100_plateau_model | 0.0110 | 0.1087 | 0.0080 | 0.0092 | 0.0006 | 0.0001 |
| quadratic_e1300_exact_seed_8200_plateau_model | 0.0089 | 0.1027 | 0.0105 | 0.0028 | 0.0006 | 0.0001 |
| quadratic_e1300_exact_seed_8300_plateau_model | 0.0083 | 0.1007 | 0.0093 | 0.0024 | 0.0006 | 0.0001 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 0.0105 | 0.1215 | 0.0127 | 0.0033 | 0.0006 | 0.0002 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 0.0104 | 0.1195 | 0.0123 | 0.0034 | 0.0006 | 0.0001 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 0.0106 | 0.1201 | 0.0123 | 0.0039 | 0.0007 | 0.0002 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 0.0122 | 0.1453 | 0.0138 | 0.0039 | 0.0008 | 0.0001 |
| quadratic_e1300_seed_7000_final_model | 0.0181 | 0.1086 | 0.0202 | 0.0122 | 0.0041 | 0.0227 |
| quadratic_e1300_seed_8000_plateau_model | 0.0183 | 0.1156 | 0.0226 | 0.0123 | 0.0045 | 0.0116 |
| quadratic_e1300_seed_8100_plateau_model | 0.0190 | 0.1107 | 0.0204 | 0.0147 | 0.0042 | 0.0189 |
| quadratic_e1300_seed_8200_plateau_model | 0.0167 | 0.0927 | 0.0192 | 0.0122 | 0.0042 | 0.0169 |
| quadratic_e1300_seed_8300_plateau_model | 0.0184 | 0.1216 | 0.0214 | 0.0123 | 0.0044 | 0.0136 |
| quadratic_e400_seed_8000_plateau_model | 0.0185 | 0.1232 | 0.0223 | 0.0119 | 0.0045 | 0.0123 |
| quadratic_e400_seed_8300_plateau_model | 0.0188 | 0.1259 | 0.0236 | 0.0122 | 0.0045 | 0.0088 |
| quadratic_e400_seed_9900_plateau_model | 0.0223 | 0.1723 | 0.0278 | 0.0119 | 0.0050 | 0.0123 |
| linear_e1300_nocond_seed_6000_plateau_model | 0.0767 | 0.1783 | 0.0757 | 0.0706 | 0.0700 | 0.0698 |
| linear_e1300_nocond_seed_7000_plateau_model | 0.0770 | 0.1731 | 0.0770 | 0.0708 | 0.0702 | 0.0697 |
| linear_e1300_seed_6000_final_model | 0.0924 | 0.2281 | 0.0899 | 0.0846 | 0.0836 | 0.0837 |
| linear_e1300_seed_7000_final_model | 0.1257 | 0.5729 | 0.1088 | 0.1032 | 0.1016 | 0.1016 |

By training size (share of L_obj; every size has 20% of the matrices):

| Model | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 40.8% | 30.6% | 20.6% | 6.5% | 1.6% |
| quadratic_e1300_exact_seed_8100_plateau_model | 58.4% | 22.5% | 14.7% | 3.5% | 0.9% |
| quadratic_e1300_exact_seed_8200_plateau_model | 41.3% | 30.8% | 20.6% | 6.0% | 1.4% |
| quadratic_e1300_exact_seed_8300_plateau_model | 41.9% | 30.4% | 20.9% | 5.5% | 1.3% |
| quadratic_e1300_nocond_seed_8000_plateau_model | 41.9% | 30.9% | 20.0% | 5.8% | 1.4% |
| quadratic_e1300_nocond_seed_8100_plateau_model | 40.6% | 31.1% | 20.9% | 6.0% | 1.4% |
| quadratic_e1300_nocond_seed_8200_plateau_model | 40.8% | 30.1% | 21.2% | 6.4% | 1.5% |
| quadratic_e1300_nocond_seed_8300_plateau_model | 41.7% | 30.8% | 20.2% | 5.9% | 1.4% |
| quadratic_e1300_seed_7000_final_model | 30.3% | 26.2% | 20.0% | 10.1% | 13.3% |
| quadratic_e1300_seed_8000_plateau_model | 33.6% | 27.5% | 20.3% | 9.9% | 8.8% |
| quadratic_e1300_seed_8100_plateau_model | 34.0% | 25.0% | 19.7% | 10.0% | 11.3% |
| quadratic_e1300_seed_8200_plateau_model | 29.4% | 26.2% | 21.2% | 11.3% | 12.0% |
| quadratic_e1300_seed_8300_plateau_model | 32.8% | 27.3% | 20.4% | 10.0% | 9.5% |
| quadratic_e400_seed_8000_plateau_model | 35.1% | 26.8% | 19.6% | 9.7% | 8.8% |
| quadratic_e400_seed_8300_plateau_model | 33.5% | 27.8% | 21.0% | 10.4% | 7.4% |
| quadratic_e400_seed_9900_plateau_model | 34.7% | 27.6% | 20.8% | 9.2% | 7.7% |
| linear_e1300_nocond_seed_6000_plateau_model | 22.5% | 20.9% | 19.9% | 18.4% | 18.2% |
| linear_e1300_nocond_seed_7000_plateau_model | 22.4% | 21.0% | 19.9% | 18.5% | 18.2% |
| linear_e1300_seed_6000_final_model | 22.6% | 21.0% | 19.9% | 18.3% | 18.1% |
| linear_e1300_seed_7000_final_model | 20.5% | 29.4% | 17.6% | 16.3% | 16.2% |
