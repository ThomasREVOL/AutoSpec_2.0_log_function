# Checks of state_norm = exact

Written by `phase1_logm/tools/step1/exact_checks.py` on 2026-11-04 17:28. Models: quadratic_e1300_nocond_seed_8000_plateau_model, quadratic_e1300_nocond_seed_8100_plateau_model, quadratic_e1300_nocond_seed_8200_plateau_model, quadratic_e1300_nocond_seed_8300_plateau_model, quadratic_e1300_seed_8000_plateau_model, quadratic_e1300_seed_8100_plateau_model, quadratic_e1300_seed_8200_plateau_model, quadratic_e1300_seed_8300_plateau_model. See the tool's docstring for the checks.

## Hypotheses for the runs with exact, stated before them

- The head's, written before the checks and the runs (4 November). By construction the interior fills change nothing: a check of the implementation, not a finding. Small kappa improves, because coefficients that build the compositions now exist as functions of lambda_min and lambda_max alone: fewer failures against the floored 1024-term series than the rms models' 5.0 to 6.4%. Large kappa: Part F shows that the rms models' polynomial is good on the whole interval, so 10-product polynomials above 5 x 3 exist; whether the network finds them without the scales is open. A gain that holds means rms was not needed; a gain that drops means the scales carried information, and the fallback would be to give them to the network. Risk: training may be harder, since the coefficients must span wider ranges; watch the collapses and the usability.
- Code's, written before the runs. Reliability: at least 3 of the 4 seeds usable, with more collapses after start-up than the rms models (0 or 1), since early in training a change of coefficients now moves the polynomial's scale exponentially. Quality: from kappa = 3e4 to 1e5 on Part A's draw the exact models score below the rms models (2285 to 3219) but above the 5 x 3 composition (1477); below kappa = 1e3 they score above the rms models (90 to 100), and so fail the floored 1024-term series less often. No sign changes at large kappa (Part D's residuals above 1) beyond those of the rms models.

## 1. exact equals none (float64)

Part A's held-out spectra, each model's own coefficients. Relative difference: the largest |P_exact - P_none| over the matrix's largest |P_none|, worst matrix; l1 is the log scale of P under exact.

| Model | Matrices where none is finite and nonzero | Relative difference | l1 after 10 steps |
|---|---|---|---|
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
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_nocond_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8000_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8100_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8200_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | quadratic_e1300_seed_8300_plateau_model | yes / yes / yes | NO / NO / NO | yes / yes / yes |
| sizes 100 and 500, padded to 2000 | random coefficients of the trained models' size | yes / yes / yes | NO / NO / NO | yes / yes / yes |
