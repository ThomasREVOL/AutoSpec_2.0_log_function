# Step 1 against the 0.1% target

Written by `phase1_logm/tools/step1/robustness.py` on 2026-11-03 12:34, seed 20261110. Scores as in `step1_matrix_product_baselines.md` (eigenvalue level, float64). Target: fewer than 0.1% of the matrices below the series.

## Hypotheses, stated before the run

- The brief's: no model fails the series on more than 0.1% of the matrices; failures, if any, sit at the largest condition numbers.
- Added from Part C, before this run: the quadratic models' scores fall to 3 to 7 times Chebyshev near kappa = 1e6, so if they fail anywhere it is at size 2000 near the top of its range. The linear models are below Chebyshev on most matrices (seed 7000 at 0.8 times it), so that column measures nothing for them.

## Dimension 1000, 10240 spectra

condition number: median 6.03e+03, largest 1.24e+05.

| Model | Mean score | Worst score | below the series: count (fraction, 95% upper bound) | residual above 1: count (fraction, 95% upper bound) | below Chebyshev: count (fraction, 95% upper bound) | Meets the target |
|---|---|---|---|---|---|---|
| quadratic_e1300_seed_7000_final_model | 157.0 | 0.65 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 16 (0.16%, 0.24%) | yes |
| quadratic_e400_seed_8000_plateau_model | 153.1 | 0.74 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 25 (0.24%, 0.34%) | yes |
| quadratic_e400_seed_8300_plateau_model | 145.1 | 0.76 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 15 (0.15%, 0.23%) | yes |
| quadratic_e400_seed_9900_plateau_model | 141.3 | 0.50 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 26 (0.25%, 0.35%) | yes |
| linear_e1300_seed_6000_final_model | 11.9 | 0.72 | 2 (0.02%, 0.061%) | 0 (0%, 0.029%) | 5317 (52%, 53%) | yes |
| linear_e1300_seed_7000_final_model | 9.9 | 0.08 | 4 (0.039%, 0.089%) | 0 (0%, 0.029%) | 10240 (1e+02%, 1e+02%) | yes |

## Training sizes, 2048 each

condition number: median 2.49e+03, largest 9.31e+05.

| Model | Mean score | Worst score | below the series: count (fraction, 95% upper bound) | residual above 1: count (fraction, 95% upper bound) | below Chebyshev: count (fraction, 95% upper bound) | Meets the target |
|---|---|---|---|---|---|---|
| quadratic_e1300_seed_7000_final_model | 107.6 | 0.61 | 2 (0.02%, 0.061%) | 0 (0%, 0.029%) | 44 (0.43%, 0.55%) | yes |
| quadratic_e400_seed_8000_plateau_model | 105.9 | 0.62 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 62 (0.61%, 0.75%) | yes |
| quadratic_e400_seed_8300_plateau_model | 104.4 | 0.62 | 1 (0.0098%, 0.046%) | 0 (0%, 0.029%) | 50 (0.49%, 0.62%) | yes |
| quadratic_e400_seed_9900_plateau_model | 98.2 | 0.42 | 6 (0.059%, 0.12%) | 0 (0%, 0.029%) | 114 (1.1%, 1.3%) | yes, observed rate; not shown at 95% |
| linear_e1300_seed_6000_final_model | 11.5 | 0.50 | 14 (0.14%, 0.21%) | 0 (0%, 0.029%) | 7150 (70%, 71%) | no |
| linear_e1300_seed_7000_final_model | 9.5 | -256.86 | 21 (0.21%, 0.3%) | 8 (0.078%, 0.14%) | 10240 (1e+02%, 1e+02%) | no |

Below the series, by size (count of 2048):

| Model | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| quadratic_e1300_seed_7000_final_model | 1 | 1 | 0 | 0 | 0 |
| quadratic_e400_seed_8000_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e400_seed_8300_plateau_model | 1 | 0 | 0 | 0 | 0 |
| quadratic_e400_seed_9900_plateau_model | 3 | 2 | 1 | 0 | 0 |
| linear_e1300_seed_6000_final_model | 8 | 4 | 2 | 0 | 0 |
| linear_e1300_seed_7000_final_model | 12 | 6 | 3 | 0 | 0 |

## Where: by condition number, both sets together

Count below the series, then residual above 1, per band (matrices in the band in the first row).

| Model | 0 to 1e+01 | 1e+01 to 1e+02 | 1e+02 to 1e+03 | 1e+03 to 1e+04 | 1e+04 to 1e+05 | 1e+05 to 1e+06 |
|---|---|---|---|---|---|---|
| (matrices) | 55 | 500 | 3862 | 9490 | 5808 | 765 |
| quadratic_e1300_seed_7000_final_model | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_8000_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_8300_plateau_model | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| quadratic_e400_seed_9900_plateau_model | 7 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| linear_e1300_seed_6000_final_model | 16 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| linear_e1300_seed_7000_final_model | 17 / 0 | 0 / 0 | 4 / 4 | 4 / 4 | 0 / 0 | 0 / 0 |

The eigenvalue level ignores rounding: on a dense matrix in float32 a model at score s also meets the precision limits of T71 (`inference_precision.md`). The norm estimate is the evaluation's, without the training's random factor.
