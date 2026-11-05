# Checks of state_norm = exact

Written by `phase1_logm/tools/step1/exact_checks.py` on 2026-11-05 14:30. Models: quadratic_e1300_exact_seed_8000_plateau_model, quadratic_e1300_exact_seed_8100_plateau_model, quadratic_e1300_exact_seed_8200_plateau_model, quadratic_e1300_exact_seed_8300_plateau_model, quadratic_e1300_nocond_seed_8000_plateau_model, quadratic_e1300_nocond_seed_8100_plateau_model, quadratic_e1300_nocond_seed_8200_plateau_model, quadratic_e1300_nocond_seed_8300_plateau_model, quadratic_e1300_seed_8000_plateau_model, quadratic_e1300_seed_8100_plateau_model, quadratic_e1300_seed_8200_plateau_model, quadratic_e1300_seed_8300_plateau_model. See the tool's docstring for the checks.

## Hypotheses for the runs with exact, stated before them

- The head's, written before the checks and the runs (4 November). By construction the interior fills change nothing: a check of the implementation, not a finding. Small kappa improves, because coefficients that build the compositions now exist as functions of lambda_min and lambda_max alone: fewer failures against the floored 1024-term series than the rms models' 5.0 to 6.4%. Large kappa: Part F shows that the rms models' polynomial is good on the whole interval, so 10-product polynomials above 5 x 3 exist; whether the network finds them without the scales is open. A gain that holds means rms was not needed; a gain that drops means the scales carried information, and the fallback would be to give them to the network. Risk: training may be harder, since the coefficients must span wider ranges; watch the collapses and the usability.
- Code's, written before the runs. Reliability: at least 3 of the 4 seeds usable, with more collapses after start-up than the rms models (0 or 1), since early in training a change of coefficients now moves the polynomial's scale exponentially. Quality: from kappa = 3e4 to 1e5 on Part A's draw the exact models score below the rms models (2285 to 3219) but above the 5 x 3 composition (1477); below kappa = 1e3 they score above the rms models (90 to 100), and so fail the floored 1024-term series less often. No sign changes at large kappa (Part D's residuals above 1) beyond those of the rms models.

## After the runs: which hypotheses hold

- The head's. The fills change nothing: check 2 here, and in Part F (step1_dense_grid.md) on the trained exact models the fill scores lie between the interval's and the eigenvalues' on every matrix where x P(x) stays positive, as they must for an unchanged polynomial. Small kappa improves, as predicted: below the floored 1024-term series on 3.3, 2.8, 4.6 and 3.5% of Part D's dimension-1000 set, against 5.0, 5.0, 5.3 and 6.4% for the rms twins (training sizes 14, 13, 18 and 15%, against 20, 19, 19 and 21%); from kappa = 3e2 to 1e3 on Part A's draw 129 to 214, against 105 to 116 (5 x 3: 525). Every matrix below kappa = 1e2 still fails. Large kappa: the gain holds without the scales, so rms was not needed: from 3e4 to 1e5 on Part A's draw 2873 to 3641, against 2285 to 3219 (paired by seed, 8000 is lower: 2873 against 3080); on Part C's natural spectra at 1e6, 4.7 to 8.2 times 5 x 3, against 4.3 to 5.4. Risk: 4 of 4 usable; collapses after start-up 4, 0, 0 and 0, against 0 or 1.
- Code's. Reliability: usability holds (4 of 4); more collapses after start-up holds for seed 8000 only. Quality from kappa = 3e4 to 1e5: above 5 x 3 holds (on every matrix of the band, Part F); below the rms models is refuted (above them for 3 of 4 seeds). Below 1e3, above the rms models and fewer failures against the series: holds. No sign changes at large kappa beyond the rms models: holds on natural spectra, where the exact models have no residual at or above 1 (Part D's two sets of 10,240, against 0 to 3 per set for the rms models, and Part F's natural sets). It does not hold for every seed on mapped spectra (Part A's 640 spectra mapped to kappa = 1e5, 3e5 and 1e6, in Parts C and F): at the eigenvalues the residual reaches 1 on 18, 37 and 60 matrices for seed 8000, on 1 and 5 (3e5, 1e6) for 8300, on 1 (1e6) for 8200 and on none for 8100, always at the top of the spectrum, where x P(x) falls below about 1e-6 of its maximum or crosses zero; the rms twins have 72, 78, 14 and 82 at 1e6, but seed 8000 has more under exact at 1e5 (18 against 0) and 3e5 (37 against 31). Below lambda_min (x P(x) changes sign on [lambda_min / 2, lambda_max]): 15, 20 and 28 matrices for seed 8000, at most 4 for the others, against 0 to 115 for the rms twins (seed 8000's: 0, 42 and 83).
- In the other files, stated before the runs. Part C (step1_condition_number.md): holds, beyond the prediction at 1e6 (natural spectra 4.7 to 8.2 times 5 x 3; mapped 3.9 to 8.2, seed 8000's drop gone, 3.91 against 0.58; mapped within 20% of natural from 1e5, the widest gap 0.83 for seed 8000 at 1e6). Part D (step1_robustness.md): holds (above). Part E (step1_coefficients.md): the structure survives in all 16 models (the tied rows of the last layer are bitwise equal); Code's prediction that the exact models keep less of their score with their median coefficients is refuted: 26, 57, 52 and 82%, against 13, 57, 51 and 20% for the rms twins. Part F (step1_dense_grid.md): the exact polynomial is as good on the interval as at the eigenvalues (median ratio 1.00 in every set where no matrix scores 0; seed 8000's mapped sets and seed 8300's at 1e6 have such matrices, above) and the share above 5 x 3 is the same on both.

## 1. exact equals none (float64)

Part A's held-out spectra, each model's own coefficients. Relative difference: the largest |P_exact - P_none| over the matrix's largest |P_none|, worst matrix; l1 is the log scale of P under exact.

| Model | Matrices where none is finite and nonzero | Relative difference | l1 after 10 steps |
|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | 640 of 640 | 7.2e-14 | 0.109 to 7.21 |
| quadratic_e1300_exact_seed_8100_plateau_model | 640 of 640 | 2.4e-13 | 2.34 to 9.71 |
| quadratic_e1300_exact_seed_8200_plateau_model | 640 of 640 | 1.5e-13 | 1.74 to 9.03 |
| quadratic_e1300_exact_seed_8300_plateau_model | 640 of 640 | 1.0e-13 | 2.56 to 9.17 |
| quadratic_e1300_nocond_seed_8000_plateau_model | 9 of 640 | 1.7e-13 | 529 to 2.87e+03 |
| quadratic_e1300_nocond_seed_8100_plateau_model | 0 of 640 | - (none overflows on every matrix) | 739 to 1.15e+03 |
| quadratic_e1300_nocond_seed_8200_plateau_model | 640 of 640 | 2.8e-13 | 2.27 to 77.5 |
| quadratic_e1300_nocond_seed_8300_plateau_model | 640 of 640 | 6.0e-13 | 62.9 to 108 |
| quadratic_e1300_seed_8000_plateau_model | 640 of 640 | 5.5e-13 | 138 to 592 |
| quadratic_e1300_seed_8100_plateau_model | 556 of 640 | 8.1e-13 | 281 to 1.58e+03 |
| quadratic_e1300_seed_8200_plateau_model | 640 of 640 | 1.6e-13 | 3.44 to 143 |
| quadratic_e1300_seed_8300_plateau_model | 640 of 640 | 2.2e-13 | 126 to 502 |

## 2. The interior does not matter

Part A's held-out spectra; each fill keeps the 5 largest and 5 smallest eigenvalues. Per fill: the largest difference between the coefficients / the largest difference of P, divided by its largest |value|, on a geometric grid of 1000 points of the interval (with the scales of each spectrum's own eigenvalues, the grid masked out).

| Model | state_norm | eta = 1 | eta = 2 | eta = 4 |
|---|---|---|---|---|
| quadratic_e1300_exact_seed_8000_plateau_model | exact | 0.0e+00 / 7.5e-14 | 0.0e+00 / 8.1e-14 | 0.0e+00 / 8.0e-14 |
| quadratic_e1300_exact_seed_8000_plateau_model | rms | 0.0e+00 / 2.0e+00 | 0.0e+00 / 2.0e+00 | 0.0e+00 / 2.0e+00 |
| quadratic_e1300_exact_seed_8100_plateau_model | exact | 0.0e+00 / 1.6e-13 | 0.0e+00 / 1.7e-13 | 0.0e+00 / 1.7e-13 |
| quadratic_e1300_exact_seed_8100_plateau_model | rms | 0.0e+00 / 3.8e-01 | 0.0e+00 / 1.6e-01 | 0.0e+00 / 1.3e-01 |
| quadratic_e1300_exact_seed_8200_plateau_model | exact | 0.0e+00 / 1.2e-13 | 0.0e+00 / 1.4e-13 | 0.0e+00 / 1.2e-13 |
| quadratic_e1300_exact_seed_8200_plateau_model | rms | 0.0e+00 / 1.7e+00 | 0.0e+00 / 1.3e+00 | 0.0e+00 / 1.2e+00 |
| quadratic_e1300_exact_seed_8300_plateau_model | exact | 0.0e+00 / 7.1e-14 | 0.0e+00 / 6.8e-14 | 0.0e+00 / 7.2e-14 |
| quadratic_e1300_exact_seed_8300_plateau_model | rms | 0.0e+00 / 9.7e-01 | 0.0e+00 / 9.0e-01 | 0.0e+00 / 9.3e-01 |
| quadratic_e1300_nocond_seed_8000_plateau_model | exact | 0.0e+00 / 3.3e-13 | 0.0e+00 / 3.1e-13 | 0.0e+00 / 3.4e-13 |
| quadratic_e1300_nocond_seed_8000_plateau_model | rms | 0.0e+00 / 1.0e+00 | 0.0e+00 / 3.9e-01 | 0.0e+00 / 4.2e-01 |
| quadratic_e1300_nocond_seed_8100_plateau_model | exact | 0.0e+00 / 2.5e-13 | 0.0e+00 / 2.5e-13 | 0.0e+00 / 2.3e-13 |
| quadratic_e1300_nocond_seed_8100_plateau_model | rms | 0.0e+00 / 6.9e-01 | 0.0e+00 / 3.3e-01 | 0.0e+00 / 2.6e-01 |
| quadratic_e1300_nocond_seed_8200_plateau_model | exact | 0.0e+00 / 3.8e-13 | 0.0e+00 / 4.0e-13 | 0.0e+00 / 3.7e-13 |
| quadratic_e1300_nocond_seed_8200_plateau_model | rms | 0.0e+00 / 1.0e+00 | 0.0e+00 / 2.7e-01 | 0.0e+00 / 3.4e-01 |
| quadratic_e1300_nocond_seed_8300_plateau_model | exact | 0.0e+00 / 5.4e-13 | 0.0e+00 / 6.0e-13 | 0.0e+00 / 5.2e-13 |
| quadratic_e1300_nocond_seed_8300_plateau_model | rms | 0.0e+00 / 2.0e+00 | 0.0e+00 / 2.7e-01 | 0.0e+00 / 2.1e-01 |
| quadratic_e1300_seed_8000_plateau_model | exact | 0.0e+00 / 4.4e-13 | 0.0e+00 / 4.2e-13 | 0.0e+00 / 4.7e-13 |
| quadratic_e1300_seed_8000_plateau_model | rms | 0.0e+00 / 9.3e-01 | 0.0e+00 / 1.2e-01 | 0.0e+00 / 7.9e-02 |
| quadratic_e1300_seed_8100_plateau_model | exact | 0.0e+00 / 7.1e-13 | 0.0e+00 / 5.5e-13 | 0.0e+00 / 6.4e-13 |
| quadratic_e1300_seed_8100_plateau_model | rms | 0.0e+00 / 1.5e-01 | 0.0e+00 / 9.1e-02 | 0.0e+00 / 1.3e-01 |
| quadratic_e1300_seed_8200_plateau_model | exact | 0.0e+00 / 1.6e-13 | 0.0e+00 / 1.9e-13 | 0.0e+00 / 1.6e-13 |
| quadratic_e1300_seed_8200_plateau_model | rms | 0.0e+00 / 8.6e-01 | 0.0e+00 / 6.8e-02 | 0.0e+00 / 6.5e-02 |
| quadratic_e1300_seed_8300_plateau_model | exact | 0.0e+00 / 1.2e-13 | 0.0e+00 / 1.1e-13 | 0.0e+00 / 1.3e-13 |
| quadratic_e1300_seed_8300_plateau_model | rms | 0.0e+00 / 1.0e+00 | 0.0e+00 / 3.6e-01 | 0.0e+00 / 3.6e-01 |

## 3. The hand-set composition of degree 63

composition_in_quadratic_step.py's coefficients for no rescaling, on Part A's held-out spectra (lambda_max = 1). Held-out mean score.

| Recurrence | Score |
|---|---|
| Chebyshev, degree 63 (chebyshev_iteration) | 349.1 |
| hand-set, not corrected, none | 349.1 |
| hand-set, not corrected, exact | 349.1 |
| hand-set, not corrected, rms | -754.8 |

## 4. float32, kappa = 1e6, times 1.75

Per state_norm: P finite / loss finite / gradients finite (all entries, all matrices).

| Spectra | Model | exact | none | rms |
|---|---|---|---|---|
| dimension 1000, unpadded | fresh model, as initialised | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| dimension 1000, unpadded | fresh model, new rows random | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_exact_seed_8000_plateau_model | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_exact_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_exact_seed_8200_plateau_model | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_exact_seed_8300_plateau_model | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_nocond_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_nocond_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_nocond_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_nocond_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | quadratic_e1300_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| dimension 1000, unpadded | random coefficients of the trained models' size | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | fresh model, as initialised | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | fresh model, new rows random | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_exact_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_exact_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_exact_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_exact_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | random coefficients of the trained models' size | yes / yes / yes | NO / NO / NO | yes / yes / yes |
