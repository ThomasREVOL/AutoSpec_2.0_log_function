# Step 1 against the 0.1% target

Written by `phase1_logm/tools/step1/robustness.py` on 2026-11-05 14:25, seed 20261110. Scores as in `step1_matrix_product_baselines.md` (eigenvalue level, float64). Target: fewer than 0.1% of the matrices below the series, the 10-term series of the meeting and, as agreed with Oleg on 3 November, the 1024-term series (floored at float32 rounding, 2^-24). The last three rows are references at the same 10 products, given the exact lambda_min and lambda_max.

## Hypotheses, stated before the run

- The brief's: no model fails the series on more than 0.1% of the matrices; failures, if any, sit at the largest condition numbers.
- Added from Part C, before the first run: the quadratic models' scores fall to 3 to 7 times Chebyshev near kappa = 1e6, so if they fail anywhere it is at size 2000 near the top of its range. The linear models are below Chebyshev on most matrices (seed 7000 at 0.8 times it), so that column measures nothing for them.
- Added with the 1024-term column, before its run (the first run showed every quadratic failure of the series at kappa below 3): against the 1024-term series, floored at 2^-24, the quadratic models fail on about a third of the matrices (the head's count on Part A's draw: 34 to 39%), every one with kappa below about 1e4, so none meets 0.1% on that bar; more often on the training-size set, whose small sizes have smaller kappa. The composition of degree 63 fails on about 1% (the head's count: 0.8%), in a narrow band just above the floor (kappa about 60 to 100), and the one of degree 124 on fewer.
- Added on 4 November by the head, before the rerun with the models trained without the cond penalty (loss log_ratio_exp, listed first): on the dimension-1000 set they fail against the floored 1024-term series on about 5% of the matrices, all with kappa below 1e3; more on the training-size set, whose small sizes have small kappa; none meets 0.1%.
- Added on 4 November by Code, before the rerun with the models trained with state_norm exact ("exact" in their names, listed first; their hypotheses are in step1_exact_checks.md; the head's count on Part A's draw: 1.9 to 4.4% fail): at dimension 1000 they fail against the floored 1024-term series on 2 to 5% of the matrices, all with kappa below 1e3, fewer than the rms models (5.0 to 6.4%); on the training-size set more, but fewer than the rms models (19 to 21%); none meets 0.1%; residuals above 1 on no more matrices than the rms models (0 to 3 per set).
- Added on 5 November, before the run on the models trained with the per-matrix penalty (loss log_ratio_exp_neu_1, "neu1" in their names, seeds 8000 to 8300 paired with the exact runs), from the head's check on Part A's draw (1.6 to 4.5% below the floored series, against 1.9 to 4.4% for the exact models): the penalty barely moves the failures. At dimension 1000 each penalty model fails on about as many matrices as its exact twin (within 2 points), all with kappa below 1e3, and every matrix below 1e2 fails; the training floor 2^-16 changes the counts by less than a point, since below kappa = 1e2 the residuals are far above both floors.

## Dimension 1000, 10240 spectra

condition number: median 6.03e+03, largest 1.24e+05.

| Model | Mean score | Worst score | below the series: count (fraction, 95% upper bound) | below the 1024-term series: count (fraction, 95% upper bound) | residual above 1: count (fraction, 95% upper bound) | below Chebyshev: count (fraction, 95% upper bound) | Meets 0.1%: the series | Meets 0.1%: the 1024-term series |
|---|---|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 832.0 | 1.10 | 0 (0%, 0.029%) | 335 (3.3%, 3.6%) | 0 (0%, 0.029%) | 15 (0.15%, 0.23%) | yes | no |
| quadratic_e1300_exact_seed_8100_plateau_model | 1167.0 | 0.78 | 1 (0.0098%, 0.046%) | 286 (2.8%, 3.1%) | 0 (0%, 0.029%) | 14 (0.14%, 0.21%) | yes | no |
| quadratic_e1300_exact_seed_8200_plateau_model | 959.3 | 0.86 | 1 (0.0098%, 0.046%) | 468 (4.6%, 4.9%) | 0 (0%, 0.029%) | 13 (0.13%, 0.2%) | yes | no |
| quadratic_e1300_exact_seed_8300_plateau_model | 1030.2 | 0.87 | 1 (0.0098%, 0.046%) | 355 (3.5%, 3.8%) | 0 (0%, 0.029%) | 15 (0.15%, 0.23%) | yes | no |
| quadratic_e1300_neu1_seed_8000_plateau_model | 967.5 | 1.05 | 0 (0%, 0.029%) | 329 (3.2%, 3.5%) | 0 (0%, 0.029%) | 13 (0.13%, 0.2%) | yes | no |
| quadratic_e1300_neu1_seed_8100_plateau_model | 720.4 | 0.84 | 1 (0.0098%, 0.046%) | 243 (2.4%, 2.6%) | 0 (0%, 0.029%) | 9 (0.088%, 0.15%) | yes | no |
| quadratic_e1300_neu1_seed_8200_plateau_model | 788.5 | 0.85 | 1 (0.0098%, 0.046%) | 193 (1.9%, 2.1%) | 0 (0%, 0.029%) | 13 (0.13%, 0.2%) | yes | no |
| quadratic_e1300_neu1_seed_8300_plateau_model | 795.3 | 0.89 | 1 (0.0098%, 0.046%) | 241 (2.4%, 2.6%) | 0 (0%, 0.029%) | 9 (0.088%, 0.15%) | yes | no |
| quadratic_e1300_neu1_seed_8400_plateau_model | 726.9 | 0.75 | 1 (0.0098%, 0.046%) | 274 (2.7%, 3%) | 0 (0%, 0.029%) | 14 (0.14%, 0.21%) | yes | no |
| quadratic_e1300_neu1_seed_8500_plateau_model | 625.0 | 0.80 | 1 (0.0098%, 0.046%) | 225 (2.2%, 2.5%) | 0 (0%, 0.029%) | 9 (0.088%, 0.15%) | yes | no |
| quadratic_e1300_neu1_seed_8600_plateau_model | 765.5 | 0.86 | 1 (0.0098%, 0.046%) | 475 (4.6%, 5%) | 0 (0%, 0.029%) | 16 (0.16%, 0.24%) | yes | no |
| quadratic_e1300_neu1_seed_8700_plateau_model | 667.8 | 0.85 | 1 (0.0098%, 0.046%) | 288 (2.8%, 3.1%) | 0 (0%, 0.029%) | 11 (0.11%, 0.18%) | yes | no |
| quadratic_e1300_nocond_seed_8000_plateau_model | 951.7 | 0.91 | 1 (0.0098%, 0.046%) | 510 (5%, 5.3%) | 0 (0%, 0.029%) | 28 (0.27%, 0.37%) | yes | no |
| quadratic_e1300_nocond_seed_8100_plateau_model | 930.0 | -1948.65 | 3 (0.029%, 0.076%) | 515 (5%, 5.4%) | 1 (0.0098%, 0.046%) | 18 (0.18%, 0.26%) | yes | no |
| quadratic_e1300_nocond_seed_8200_plateau_model | 767.0 | 0.82 | 1 (0.0098%, 0.046%) | 538 (5.3%, 5.6%) | 0 (0%, 0.029%) | 19 (0.19%, 0.27%) | yes | no |
| quadratic_e1300_nocond_seed_8300_plateau_model | 731.7 | 0.79 | 1 (0.0098%, 0.046%) | 651 (6.4%, 6.8%) | 0 (0%, 0.029%) | 37 (0.36%, 0.48%) | yes | no |
| quadratic_e1300_seed_7000_final_model | 157.0 | 0.65 | 1 (0.0098%, 0.046%) | 3585 (35%, 36%) | 0 (0%, 0.029%) | 16 (0.16%, 0.24%) | yes | no |
| quadratic_e400_seed_8000_plateau_model | 153.1 | 0.74 | 1 (0.0098%, 0.046%) | 3614 (35%, 36%) | 0 (0%, 0.029%) | 25 (0.24%, 0.34%) | yes | no |
| quadratic_e400_seed_8300_plateau_model | 145.1 | 0.76 | 1 (0.0098%, 0.046%) | 3994 (39%, 40%) | 0 (0%, 0.029%) | 15 (0.15%, 0.23%) | yes | no |
| quadratic_e400_seed_9900_plateau_model | 141.3 | 0.50 | 1 (0.0098%, 0.046%) | 3585 (35%, 36%) | 0 (0%, 0.029%) | 26 (0.25%, 0.35%) | yes | no |
| linear_e1300_seed_6000_final_model | 11.9 | 0.72 | 2 (0.02%, 0.061%) | 10240 (1e+02%, 1e+02%) | 0 (0%, 0.029%) | 5317 (52%, 53%) | yes | no |
| linear_e1300_seed_7000_final_model | 9.9 | 0.08 | 4 (0.039%, 0.089%) | 10240 (1e+02%, 1e+02%) | 0 (0%, 0.029%) | 10240 (1e+02%, 1e+02%) | yes | no |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 349.2 | 4.44 | 0 (0%, 0.029%) | 35 (0.34%, 0.45%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | no |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 1095.8 | 4.44 | 0 (0%, 0.029%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | yes |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 127.0 | 4.36 | 0 (0%, 0.029%) | 579 (5.7%, 6%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | no |

## Training sizes, 2048 each

condition number: median 2.49e+03, largest 9.31e+05.

| Model | Mean score | Worst score | below the series: count (fraction, 95% upper bound) | below the 1024-term series: count (fraction, 95% upper bound) | residual above 1: count (fraction, 95% upper bound) | below Chebyshev: count (fraction, 95% upper bound) | Meets 0.1%: the series | Meets 0.1%: the 1024-term series |
|---|---|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 1095.1 | 0.61 | 1 (0.0098%, 0.046%) | 1456 (14%, 15%) | 0 (0%, 0.029%) | 53 (0.52%, 0.65%) | yes | no |
| quadratic_e1300_exact_seed_8100_plateau_model | 1642.1 | 0.76 | 2 (0.02%, 0.061%) | 1292 (13%, 13%) | 0 (0%, 0.029%) | 49 (0.48%, 0.61%) | yes | no |
| quadratic_e1300_exact_seed_8200_plateau_model | 1332.1 | 0.73 | 1 (0.0098%, 0.046%) | 1794 (18%, 18%) | 0 (0%, 0.029%) | 41 (0.4%, 0.52%) | yes | no |
| quadratic_e1300_exact_seed_8300_plateau_model | 1465.4 | 0.70 | 1 (0.0098%, 0.046%) | 1505 (15%, 15%) | 0 (0%, 0.029%) | 39 (0.38%, 0.5%) | yes | no |
| quadratic_e1300_neu1_seed_8000_plateau_model | 1120.4 | 0.79 | 1 (0.0098%, 0.046%) | 1132 (11%, 12%) | 0 (0%, 0.029%) | 39 (0.38%, 0.5%) | yes | no |
| quadratic_e1300_neu1_seed_8100_plateau_model | 894.0 | 0.69 | 2 (0.02%, 0.061%) | 952 (9.3%, 9.8%) | 0 (0%, 0.029%) | 37 (0.36%, 0.48%) | yes | no |
| quadratic_e1300_neu1_seed_8200_plateau_model | 947.7 | 0.81 | 1 (0.0098%, 0.046%) | 780 (7.6%, 8.1%) | 0 (0%, 0.029%) | 37 (0.36%, 0.48%) | yes | no |
| quadratic_e1300_neu1_seed_8300_plateau_model | 1032.2 | 0.74 | 2 (0.02%, 0.061%) | 906 (8.8%, 9.3%) | 0 (0%, 0.029%) | 40 (0.39%, 0.51%) | yes | no |
| quadratic_e1300_neu1_seed_8400_plateau_model | 816.6 | 0.48 | 3 (0.029%, 0.076%) | 961 (9.4%, 9.9%) | 0 (0%, 0.029%) | 41 (0.4%, 0.52%) | yes | no |
| quadratic_e1300_neu1_seed_8500_plateau_model | 657.9 | 0.75 | 1 (0.0098%, 0.046%) | 856 (8.4%, 8.8%) | 0 (0%, 0.029%) | 37 (0.36%, 0.48%) | yes | no |
| quadratic_e1300_neu1_seed_8600_plateau_model | 693.5 | 0.44 | 2 (0.02%, 0.061%) | 1662 (16%, 17%) | 0 (0%, 0.029%) | 47 (0.46%, 0.58%) | yes | no |
| quadratic_e1300_neu1_seed_8700_plateau_model | 724.7 | 0.50 | 2 (0.02%, 0.061%) | 1251 (12%, 13%) | 0 (0%, 0.029%) | 36 (0.35%, 0.46%) | yes | no |
| quadratic_e1300_nocond_seed_8000_plateau_model | 1086.2 | -18849.00 | 2 (0.02%, 0.061%) | 2051 (20%, 21%) | 1 (0.0098%, 0.046%) | 69 (0.67%, 0.82%) | yes | no |
| quadratic_e1300_nocond_seed_8100_plateau_model | 1164.1 | -51626.53 | 4 (0.039%, 0.089%) | 1916 (19%, 19%) | 3 (0.029%, 0.076%) | 56 (0.55%, 0.68%) | yes | no |
| quadratic_e1300_nocond_seed_8200_plateau_model | 990.6 | 0.61 | 1 (0.0098%, 0.046%) | 1994 (19%, 20%) | 0 (0%, 0.029%) | 63 (0.62%, 0.76%) | yes | no |
| quadratic_e1300_nocond_seed_8300_plateau_model | 1057.9 | -811.89 | 3 (0.029%, 0.076%) | 2182 (21%, 22%) | 1 (0.0098%, 0.046%) | 107 (1%, 1.2%) | yes | no |
| quadratic_e1300_seed_7000_final_model | 107.6 | 0.61 | 2 (0.02%, 0.061%) | 6641 (65%, 66%) | 0 (0%, 0.029%) | 44 (0.43%, 0.55%) | yes | no |
| quadratic_e400_seed_8000_plateau_model | 105.9 | 0.62 | 1 (0.0098%, 0.046%) | 6500 (63%, 64%) | 0 (0%, 0.029%) | 62 (0.61%, 0.75%) | yes | no |
| quadratic_e400_seed_8300_plateau_model | 104.4 | 0.62 | 1 (0.0098%, 0.046%) | 6265 (61%, 62%) | 0 (0%, 0.029%) | 50 (0.49%, 0.62%) | yes | no |
| quadratic_e400_seed_9900_plateau_model | 98.2 | 0.42 | 6 (0.059%, 0.12%) | 6466 (63%, 64%) | 0 (0%, 0.029%) | 114 (1.1%, 1.3%) | yes, observed rate; not shown at 95% | no |
| linear_e1300_seed_6000_final_model | 11.5 | 0.50 | 14 (0.14%, 0.21%) | 10240 (1e+02%, 1e+02%) | 0 (0%, 0.029%) | 7150 (70%, 71%) | no | no |
| linear_e1300_seed_7000_final_model | 9.5 | -256.86 | 21 (0.21%, 0.3%) | 10240 (1e+02%, 1e+02%) | 8 (0.078%, 0.14%) | 10240 (1e+02%, 1e+02%) | no | no |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 303.9 | 3.30 | 0 (0%, 0.029%) | 123 (1.2%, 1.4%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | no |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 911.6 | 3.30 | 0 (0%, 0.029%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | yes |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 116.0 | 3.23 | 0 (0%, 0.029%) | 2234 (22%, 22%) | 0 (0%, 0.029%) | 0 (0%, 0.029%) | yes | no |

Below the series, by size (count of 2048):

| Model | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_exact_seed_8100_plateau_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e1300_exact_seed_8200_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_exact_seed_8300_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8000_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8100_plateau_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8200_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8300_plateau_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8400_plateau_model | 1 | 2 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8500_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8600_plateau_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e1300_neu1_seed_8700_plateau_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 1 | 0 | 0 | 0 | 1 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 1 | 0 | 1 | 1 | 1 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 1 | 1 | 0 | 0 | 1 |
| quadratic_e1300_seed_7000_final_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e400_seed_8000_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e400_seed_8300_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e400_seed_9900_plateau_model | 3 | 2 | 1 | 0 | 0 |
| linear_e1300_seed_6000_final_model | 8 | 4 | 2 | 0 | 0 |
| linear_e1300_seed_7000_final_model | 12 | 6 | 3 | 0 | 0 |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 0 | 0 | 0 | 0 | 0 |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 0 | 0 | 0 | 0 | 0 |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 0 | 0 | 0 | 0 | 0 |

Below the 1024-term series, by size (fraction of the 2048):

| Model | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 31.6% | 24.7% | 11.7% | 2.7% | 0.3% |
| quadratic_e1300_exact_seed_8100_plateau_model | 29.2% | 21.2% | 10.2% | 2.3% | 0.2% |
| quadratic_e1300_exact_seed_8200_plateau_model | 37.3% | 30.7% | 15.3% | 3.9% | 0.4% |
| quadratic_e1300_exact_seed_8300_plateau_model | 31.6% | 26.2% | 12.4% | 3.0% | 0.3% |
| quadratic_e1300_neu1_seed_8000_plateau_model | 22.2% | 19.1% | 11.0% | 2.6% | 0.3% |
| quadratic_e1300_neu1_seed_8100_plateau_model | 20.4% | 16.4% | 7.8% | 1.7% | 0.2% |
| quadratic_e1300_neu1_seed_8200_plateau_model | 18.0% | 13.3% | 5.4% | 1.3% | 0.1% |
| quadratic_e1300_neu1_seed_8300_plateau_model | 18.7% | 16.0% | 7.8% | 1.6% | 0.1% |
| quadratic_e1300_neu1_seed_8400_plateau_model | 20.4% | 16.5% | 7.6% | 2.1% | 0.3% |
| quadratic_e1300_neu1_seed_8500_plateau_model | 18.3% | 14.8% | 7.0% | 1.5% | 0.2% |
| quadratic_e1300_neu1_seed_8600_plateau_model | 30.1% | 30.9% | 15.3% | 4.4% | 0.5% |
| quadratic_e1300_neu1_seed_8700_plateau_model | 28.7% | 19.9% | 10.0% | 2.3% | 0.2% |
| quadratic_e1300_nocond_seed_8000_plateau_model | 47.2% | 32.8% | 15.7% | 4.1% | 0.5% |
| quadratic_e1300_nocond_seed_8100_plateau_model | 40.0% | 32.4% | 16.2% | 4.4% | 0.5% |
| quadratic_e1300_nocond_seed_8200_plateau_model | 42.5% | 32.6% | 17.0% | 4.7% | 0.5% |
| quadratic_e1300_nocond_seed_8300_plateau_model | 43.8% | 36.3% | 20.0% | 5.7% | 0.7% |
| quadratic_e1300_seed_7000_final_model | 95.6% | 88.1% | 68.4% | 36.7% | 35.4% |
| quadratic_e400_seed_8000_plateau_model | 97.6% | 89.5% | 68.9% | 36.7% | 24.7% |
| quadratic_e400_seed_8300_plateau_model | 94.9% | 88.5% | 70.8% | 40.0% | 11.8% |
| quadratic_e400_seed_9900_plateau_model | 93.8% | 87.5% | 68.6% | 36.7% | 29.1% |
| linear_e1300_seed_6000_final_model | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| linear_e1300_seed_7000_final_model | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 3.0% | 2.2% | 0.7% | 0.1% | 0.0% |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 45.7% | 38.9% | 18.7% | 5.2% | 0.6% |

## Where: by condition number, both sets together

Count below the series, then residual above 1, per band (matrices in the band in the first row).

| Model | 0 to 1e+01 | 1e+01 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to 1e+06 |
|---|---|---|---|---|---|---|
| (matrices) | 55 | 500 | 3862 | 9490 | 5808 | 765 |
| quadratic_e1300_exact_seed_8000_plateau_model | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_exact_seed_8100_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_exact_seed_8200_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_exact_seed_8300_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8000_plateau_model | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8100_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8200_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8300_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8400_plateau_model | 4 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8500_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8600_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_neu1_seed_8700_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 3 | 1 / 1 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| quadratic_e1300_seed_7000_final_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_8000_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_8300_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_9900_plateau_model | 7 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| linear_e1300_seed_6000_final_model | 16 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| linear_e1300_seed_7000_final_model | 17 / 0 | 0 / 0 | 4 / 4 | 4 / 4 | 0 / 0 | 0 / 0 |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Below the 1024-term series (floored at 2^-24), as a fraction of the band's matrices:

| Model | 0 to 1e+01 | 1e+01 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to 1e+06 |
|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 100.0% | 100.0% | 32.0% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_exact_seed_8100_plateau_model | 100.0% | 100.0% | 26.5% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_exact_seed_8200_plateau_model | 100.0% | 100.0% | 44.2% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_exact_seed_8300_plateau_model | 100.0% | 100.0% | 33.8% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8000_plateau_model | 100.0% | 100.0% | 23.5% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8100_plateau_model | 100.0% | 100.0% | 16.6% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8200_plateau_model | 100.0% | 100.0% | 10.8% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8300_plateau_model | 100.0% | 100.0% | 15.3% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8400_plateau_model | 100.0% | 100.0% | 17.6% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8500_plateau_model | 100.0% | 100.0% | 13.6% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8600_plateau_model | 100.0% | 100.0% | 41.0% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_neu1_seed_8700_plateau_model | 100.0% | 100.0% | 25.5% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_nocond_seed_8000_plateau_model | 100.0% | 100.0% | 51.9% | 0.0% | 0.0% | 0.1% |
| quadratic_e1300_nocond_seed_8100_plateau_model | 100.0% | 100.0% | 48.4% | 0.0% | 0.1% | 0.1% |
| quadratic_e1300_nocond_seed_8200_plateau_model | 100.0% | 100.0% | 51.2% | 0.0% | 0.0% | 0.0% |
| quadratic_e1300_nocond_seed_8300_plateau_model | 100.0% | 100.0% | 58.8% | 0.0% | 0.0% | 0.1% |
| quadratic_e1300_seed_7000_final_model | 100.0% | 100.0% | 100.0% | 54.4% | 0.0% | 85.1% |
| quadratic_e400_seed_8000_plateau_model | 100.0% | 100.0% | 100.0% | 55.4% | 0.2% | 55.8% |
| quadratic_e400_seed_8300_plateau_model | 100.0% | 100.0% | 100.0% | 59.9% | 0.0% | 20.0% |
| quadratic_e400_seed_9900_plateau_model | 100.0% | 100.0% | 100.0% | 53.9% | 0.1% | 68.0% |
| linear_e1300_seed_6000_final_model | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| linear_e1300_seed_7000_final_model | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Polar Express-style, degree 2 x 6 (degree 63, 10 products) | 0.0% | 31.6% | 0.0% | 0.0% | 0.0% | 0.0% |
| Polar Express-style, degree 5 x 3 (degree 124, 10 products) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Chebyshev, Paterson-Stockmeyer, degree 36 (10 products) | 0.0% | 94.2% | 60.6% | 0.0% | 0.0% | 0.0% |

The eigenvalue level ignores rounding: on a dense matrix in float32 a model at score s also meets the precision limits of T71 (`inference_precision.md`). The norm estimate is the evaluation's, without the training's random factor. The floor 2^-24 is float32's unit roundoff; the 1024-term series is below it for kappa under about 62.
