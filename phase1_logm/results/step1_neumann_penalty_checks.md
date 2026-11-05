# Checks of the per-matrix penalty against the floored Neumann series

Written by `phase1_logm/tools/step1/neumann_penalty_checks.py` on 2026-11-04 23:52. Loss log_ratio_exp_neu_1; NEU_FLOOR = 1.53e-05 = 2^-16.00 (src/utils/train_utils.py). Models: quadratic_e1300_exact_seed_8000_plateau_model, quadratic_e1300_exact_seed_8100_plateau_model, quadratic_e1300_exact_seed_8200_plateau_model, quadratic_e1300_exact_seed_8300_plateau_model. See the tool's docstring for the checks; everything is in float32.

## Hypotheses, stated before the runs

- The head's, written before the runs (4 November). With w = 1, failures against the floored 1024-term series fall from 1.9 to 4.4% to below 1% on Part A's draw, at a cost of less than 20% in the kappa = 3e4 to 1e5 band, with 4 of 4 usable. Alternative: failures barely move. L_obj already puts 51 to 54% of its weight on kappa below 1e2, so a weak small kappa may not be a weighting problem but capacity or input representation; the next diagnostic would then be training on small kappa only.

## 1. The floor

The trainer's float32 residual of two exact methods. Rounding: the matrices whose float64 residual is below a thousandth of the float32 one; on those, the float32 residual is rounding alone.

| Spectra | Method | float64 residual, largest | Rounding | float32 residual there: median / 99th percentile / largest |
|---|---|---|---|---|
| Part A held-out, mapped to kappa = 10; evaluation scaling, dimension 1000 | Chebyshev, degree 124 | 1.9e-15 | 640 of 640 | 7.15e-07 / 9.54e-07 / 1.01e-06 |
| Part A held-out, mapped to kappa = 10; evaluation scaling, dimension 1000 | hand-set composition, degree 63, exact | 1.1e-15 | 0 of 640 | - |
| Part A held-out, mapped to kappa = 30; evaluation scaling, dimension 1000 | Chebyshev, degree 124 | 6.1e-15 | 640 of 640 | 1.91e-06 / 2.78e-06 / 2.86e-06 |
| Part A held-out, mapped to kappa = 30; evaluation scaling, dimension 1000 | hand-set composition, degree 63, exact | 2.2e-10 | 640 of 640 | 3.58e-07 / 4.77e-07 / 5.96e-07 |
| Part A held-out, mapped to kappa = 60; evaluation scaling, dimension 1000 | Chebyshev, degree 124 | 3.9e-14 | 640 of 640 | 3.40e-06 / 4.82e-06 / 7.09e-06 |
| Part A held-out, mapped to kappa = 60; evaluation scaling, dimension 1000 | hand-set composition, degree 63, exact | 2.4e-07 | 0 of 640 | - |
| Part A held-out, mapped to kappa = 100; evaluation scaling, dimension 1000 | Chebyshev, degree 124 | 5.1e-11 | 640 of 640 | 5.13e-06 / 7.98e-06 / 9.06e-06 |
| Part A held-out, mapped to kappa = 100; evaluation scaling, dimension 1000 | hand-set composition, degree 63, exact | 1.1e-05 | 0 of 640 | - |
| Part D training sizes, kappa below 100 (217, 152, 64, 14, 1 per size); training scaling, padded to 2000 | Chebyshev, degree 124 | 4.9e-11 | 448 of 448 | 2.03e-06 / 5.46e-06 / 6.62e-06 |
| Part D training sizes, kappa below 100 (217, 152, 64, 14, 1 per size); training scaling, padded to 2000 | hand-set composition, degree 63, exact | nan | 85 of 448 | 2.98e-07 / 4.17e-07 / 4.17e-07 |

Largest float32 residual where it is rounding alone: 9.06e-06 = 2^-16.75. NEU_FLOOR = 1.53e-05 is at or above it.

## 2. The new loss is log_ratio_exp plus the penalty

Model quadratic_e1300_exact_seed_8000_plateau_model, a training-like batch (100 per training size, training scaling, padded).

| Check | Value |
|---|---|
| L_obj, L_reg and r identical under both names | yes |
| loss(log_ratio_exp_neu_1) - (loss(log_ratio_exp) + penalty) | 0.0e+00 |
| penalty from the loss / recomputed from neumann_rho | 0.0298165 / 0.0298165 |
| batch: matrices, below the series (rho < 1), L_obj, penalty | 500, 75, 0.007224, 0.02982 |

## 3. Zero on Chebyshev of degree 124 (the composition of degree 5 x 3)

| Spectra | Penalty (w = 1), mean | Matrices with rho < 1 | Smallest rho |
|---|---|---|---|
| Part A, both halves (1280), evaluation scaling | 0 | 0 | 1.11 |
| Part D training sizes (10240), training scaling, padded | 0 | 0 | 1.09 |

## 4. The gradient where rho < 0

A fresh model under exact with random weights (standard deviation 0.05) in the last-layer rows of the new coefficients, so that some residuals are above 1. Backward of the whole loss, then of the penalty alone.

| Spectra | Term | Matrices with rho < 0 | Smallest rho | Term value | Gradients finite | Gradient norm |
|---|---|---|---|---|---|---|
| training-like batch (500) | loss | 26 of 500 | -0.0374 | 2.27 | yes | 455 |
| training-like batch (500) | loss_neu_penalty | 26 of 500 | -0.0374 | 1 | yes | 0.867 |
| the same mapped to kappa = 1e6, times 1.75 | loss | 81 of 500 | -6.43 | 2.64 | yes | 933 |
| the same mapped to kappa = 1e6, times 1.75 | loss_neu_penalty | 81 of 500 | -6.43 | 1.63 | yes | 931 |

## 5. The weight

Per model, float32: the share of matrices below the floored series (rho < 1), rho among those (10th / median / 90th percentile), the mean of L_obj, the mean of the penalty at w = 1, and their ratio. Part A's held-out spectra are scaled as in the trainer's held-out evaluation; Part D's training-size set as in training (random factor, padded).

| Model | Spectra | rho < 1 | rho there | L_obj | Penalty | Penalty / L_obj |
|---|---|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | Part A held-out (640) | 2.66% | 0.36 / 0.53 / 0.98 | 0.003196 | 0.005387 | 1.69 |
| quadratic_e1300_exact_seed_8000_plateau_model | Part D training sizes (10240) | 14.51% | 0.35 / 0.55 / 0.90 | 0.008179 | 0.0301 | 3.68 |
| quadratic_e1300_exact_seed_8100_plateau_model | Part A held-out (640) | 1.88% | 0.39 / 0.48 / 0.80 | 0.002064 | 0.00455 | 2.20 |
| quadratic_e1300_exact_seed_8100_plateau_model | Part D training sizes (10240) | 13.03% | 0.38 / 0.59 / 0.91 | 0.007041 | 0.02512 | 3.57 |
| quadratic_e1300_exact_seed_8200_plateau_model | Part A held-out (640) | 4.38% | 0.40 / 0.77 / 0.93 | 0.00286 | 0.005788 | 2.02 |
| quadratic_e1300_exact_seed_8200_plateau_model | Part D training sizes (10240) | 17.98% | 0.39 / 0.65 / 0.93 | 0.008198 | 0.02933 | 3.58 |
| quadratic_e1300_exact_seed_8300_plateau_model | Part A held-out (640) | 2.97% | 0.43 / 0.57 / 0.96 | 0.002444 | 0.004464 | 1.83 |
| quadratic_e1300_exact_seed_8300_plateau_model | Part D training sizes (10240) | 15.11% | 0.41 / 0.63 / 0.92 | 0.007308 | 0.02486 | 3.40 |

Where the penalty comes from, Part D's training-size set: share of the penalty by condition number.

| Model | kappa below 1e2 | 1e2 to 1e3 | above 1e3 |
|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 54% | 45% | 1% |
| quadratic_e1300_exact_seed_8100_plateau_model | 62% | 38% | 0% |
| quadratic_e1300_exact_seed_8200_plateau_model | 51% | 49% | 0% |
| quadratic_e1300_exact_seed_8300_plateau_model | 56% | 44% | 0% |

Gradient norms with respect to the network's parameters on 8 training-like batches of 500 (100 per size), median over the batches. The trainer clips the total gradient at norm 1.

| Model | L_obj | L_reg / L_obj | Penalty / L_obj | Total |
|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 0.97 | 0.757 | 2.42 | 5.28 |
| quadratic_e1300_exact_seed_8100_plateau_model | 1.01 | 0.58 | 3.57 | 7.9 |
| quadratic_e1300_exact_seed_8200_plateau_model | 0.583 | 1.74 | 2.33 | 3.81 |
| quadratic_e1300_exact_seed_8300_plateau_model | 1.69 | 0.907 | 3 | 8.45 |
