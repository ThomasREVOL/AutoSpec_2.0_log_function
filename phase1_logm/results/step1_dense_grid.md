# Step 1: the learned polynomial on its whole interval

Written by `phase1_logm/tools/step1/dense_grid.py` on 2026-11-05 00:17. Models: quadratic_e1300_exact_seed_8000_plateau_model, quadratic_e1300_exact_seed_8100_plateau_model, quadratic_e1300_exact_seed_8200_plateau_model, quadratic_e1300_exact_seed_8300_plateau_model, quadratic_e1300_nocond_seed_8000_plateau_model, quadratic_e1300_nocond_seed_8100_plateau_model, quadratic_e1300_nocond_seed_8200_plateau_model, quadratic_e1300_nocond_seed_8300_plateau_model, quadratic_e1300_seed_8000_plateau_model, quadratic_e1300_seed_8100_plateau_model, quadratic_e1300_seed_8200_plateau_model, quadratic_e1300_seed_8300_plateau_model. Scores as in `step1_matrix_product_baselines.md` (eigenvalue level, float64); see the tool's docstring for the points and the measures.

## Hypotheses, stated before the run

- Code's, written before the run. The gain is the polynomial's, not the positions': the spectra are dense on a log scale (on Part A's held-out draw the largest gap between consecutive eigenvalues is a median 1.3% of log kappa, 2.0% at the 90th percentile), which leaves a degree-1024 polynomial little room to be small only at the eigenvalues. So the score on the interval is within 20% of the score at the eigenvalues in every set, and above kappa = 3e4 the models stay above the 5 x 3 composition on the interval wherever they are above it at the eigenvalues.
- The geometric fill changes the score by less than 20%: the rms scales depend on the interior, but only through one number per step.
- Below lambda_min the models do worse than the composition, whose x P(x) stays between 0 and 1 there, and some have a residual above 1 on [lambda_min / 2, lambda_max] (x P(x) changes sign below lambda_min).
- What the run can test: all three. The points resolve a polynomial of degree 1025 to 0.3% (the nodes) and show where it is worst; the fill keeps the network's input exactly, so only the scales and the positions change. It cannot say why the polynomial is good, nor whether a model trained on other spectra would behave the same.
- Added after a smoke test on 16 spectra and the geometric fill on Part A's 640, before the other fills were run and before the models trained with the cond penalty were added: the geometric fill (eta = 1) breaks the new models (a residual above 1 on 258 of the 343 matrices from kappa = 1e3 to 1e4 and on all 227 above 1e4), which refutes the second hypothesis. The generator draws eta between 2 and 4: on Part A's draw 41% of the eigenvalues lie in the top tenth of the log range and 3% in the bottom tenth, so a geometric interior is outside the training family. Hypothesis: within the family the fill keeps the score within 20% (eta = 2 and 4, the family's ends); the models trained with the cond penalty, whose polynomials are lower in score, break less under the geometric fill.
- Added on 4 November by Code, before the run on the models trained with state_norm exact ("exact" in their names, listed first; their hypotheses are in step1_exact_checks.md). Under exact the scales change only rounding, so a fill gives the same polynomial (step1_exact_checks.md, check 2) at the fill's eigenvalues, which lie in the interval: here a check on the trained models, whose fill score must be at least their interval score. The exact polynomial is as good on the interval as at the eigenvalues (median interval / eigenvalue ratio at least 0.95 in every set), and above kappa = 3e4 the share of matrices above the 5 x 3 composition is the same on the interval as at the eigenvalues, within 3 points; on [lambda_min / 2, lambda_max], residuals above 1 on no more matrices than the rms models trained without the penalty.

## Checks

- x P(x) at the eigenvalues, with the added points masked out of the rms, against the model's own forward pass: largest relative difference 1.7e-12.
- The fill keeps the network's input: largest difference between the coefficients 0.0e+00.
- The composition by T_125 against Part A's pe_delta at the eigenvalues: largest |log residual difference| 5.9e-13; its interval residual over its eigenvalue residual: at most 1.000000.
- The interval residual with 80000 nodes against 20000, on 16 spectra of "natural, about 1e6 (edge)": largest ratio 1.000000.

## On the interval

Mean scores. "Interval / eigenvalues" is the median over the matrices of the score on the interval over the score at the eigenvalues (1 = the polynomial is as good everywhere between the eigenvalues). "Above 5 x 3" is the share of the matrices on which the model scores above the composition, at the eigenvalues and on the interval (the composition's score is the same on both). "Worst point" is where the interval residual is reached: at or below the 5th smallest eigenvalue, between, or at or above the 5th largest (shares of the matrices).

**quadratic_e1300_exact_seed_8000_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 143.9 | 143.8 | 1.00 | 471.8 | 0% | 0% | 13 / 83 / 4 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 324.5 | 324.0 | 1.00 | 1015.6 | 0% | 0% | 55 / 45 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1269.6 | 1259.1 | 1.00 | 1370.2 | 41% | 41% | 0 / 100 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 2872.8 | 2868.4 | 1.00 | 1476.6 | 100% | 100% | 0 / 100 / 0 |
| mapped to 1e5 | 640 | 4865.0 | 4859.6 | nan | 1523.4 | 96% | 96% | 0 / 97 / 3 |
| mapped to 3e5 | 640 | 6711.9 | 6666.7 | nan | 1549.1 | 93% | 93% | 93 / 0 / 7 |
| mapped to 1e6 (edge) | 640 | 6097.6 | 6066.7 | nan | 1558.4 | 90% | 90% | 90 / 0 / 10 |
| natural, about 1e5 | 1548 | 5197.9 | 5196.5 | 1.00 | 1521.0 | 100% | 100% | 9 / 91 / 0 |
| natural, about 3e5 | 1095 | 7388.7 | 7388.3 | 1.00 | 1547.7 | 100% | 100% | 100 / 0 / 0 |
| natural, about 1e6 (edge) | 167 | 7330.0 | 7329.6 | 1.00 | 1556.6 | 100% | 100% | 100 / 0 / 0 |

**quadratic_e1300_exact_seed_8100_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 182.2 | 182.1 | 1.00 | 471.8 | 0% | 0% | 4 / 90 / 6 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 719.9 | 719.3 | 1.00 | 1015.6 | 0% | 0% | 21 / 79 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1362.6 | 1361.3 | 1.00 | 1370.2 | 40% | 40% | 63 / 37 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 3641.4 | 3633.6 | 1.00 | 1476.6 | 100% | 100% | 0 / 100 / 0 |
| mapped to 1e5 | 640 | 7234.5 | 7201.1 | 1.00 | 1523.4 | 100% | 100% | 0 / 100 / 0 |
| mapped to 3e5 | 640 | 13130.1 | 13114.4 | 1.00 | 1549.1 | 100% | 100% | 95 / 5 / 0 |
| mapped to 1e6 (edge) | 640 | 12794.2 | 12776.4 | 1.00 | 1558.4 | 100% | 100% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 7071.4 | 7068.8 | 1.00 | 1521.0 | 100% | 100% | 1 / 99 / 0 |
| natural, about 3e5 | 1095 | 12272.4 | 12270.7 | 1.00 | 1547.7 | 100% | 100% | 72 / 28 / 0 |
| natural, about 1e6 (edge) | 167 | 12773.0 | 12772.3 | 1.00 | 1556.6 | 100% | 100% | 100 / 0 / 0 |

**quadratic_e1300_exact_seed_8200_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 112.2 | 112.1 | 1.00 | 471.8 | 0% | 0% | 21 / 74 / 4 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 464.9 | 463.8 | 1.00 | 1015.6 | 0% | 0% | 40 / 59 / 1 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1344.5 | 1342.5 | 1.00 | 1370.2 | 44% | 44% | 6 / 94 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 3196.6 | 3191.7 | 1.00 | 1476.6 | 100% | 100% | 0 / 100 / 0 |
| mapped to 1e5 | 640 | 6244.6 | 6226.2 | 1.00 | 1523.4 | 100% | 100% | 0 / 100 / 0 |
| mapped to 3e5 | 640 | 9748.0 | 9744.2 | 1.00 | 1549.1 | 100% | 100% | 99 / 1 / 0 |
| mapped to 1e6 (edge) | 640 | 9431.3 | 9429.1 | 1.00 | 1558.4 | 99% | 99% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 6507.1 | 6503.8 | 1.00 | 1521.0 | 100% | 100% | 10 / 90 / 0 |
| natural, about 3e5 | 1095 | 9461.5 | 9460.6 | 1.00 | 1547.7 | 100% | 100% | 98 / 2 / 0 |
| natural, about 1e6 (edge) | 167 | 9464.6 | 9464.0 | 1.00 | 1556.6 | 100% | 100% | 100 / 0 / 0 |

**quadratic_e1300_exact_seed_8300_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 132.4 | 132.1 | 1.00 | 471.8 | 0% | 0% | 1 / 74 / 24 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 576.8 | 575.9 | 1.00 | 1015.6 | 0% | 0% | 44 / 55 / 1 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1433.7 | 1432.2 | 1.00 | 1370.2 | 48% | 48% | 10 / 90 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 3118.0 | 3114.9 | 1.00 | 1476.6 | 100% | 100% | 0 / 100 / 0 |
| mapped to 1e5 | 640 | 6379.6 | 6373.8 | 1.00 | 1523.4 | 100% | 100% | 0 / 100 / 0 |
| mapped to 3e5 | 640 | 11805.3 | 11782.8 | 1.00 | 1549.1 | 99% | 99% | 94 / 5 / 1 |
| mapped to 1e6 (edge) | 640 | 11593.9 | 11565.7 | nan | 1558.4 | 99% | 99% | 99 / 0 / 1 |
| natural, about 1e5 | 1548 | 6685.2 | 6683.5 | 1.00 | 1521.0 | 100% | 100% | 3 / 97 / 0 |
| natural, about 3e5 | 1095 | 11119.2 | 11118.3 | 1.00 | 1547.7 | 100% | 100% | 91 / 9 / 0 |
| natural, about 1e6 (edge) | 167 | 11310.6 | 11310.0 | 1.00 | 1556.6 | 100% | 100% | 100 / 0 / 0 |

**quadratic_e1300_nocond_seed_8000_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 98.5 | 98.4 | 1.00 | 471.8 | 0% | 0% | 0 / 100 / 0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 459.2 | 458.9 | 1.00 | 1015.6 | 0% | 0% | 19 / 81 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1417.1 | 1415.7 | 1.00 | 1370.2 | 50% | 50% | 21 / 79 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 3079.9 | 3076.9 | 1.00 | 1476.6 | 100% | 100% | 16 / 84 / 0 |
| mapped to 1e5 | 640 | 4792.5 | 4774.0 | 1.00 | 1523.4 | 99% | 99% | 34 / 61 / 5 |
| mapped to 3e5 | 640 | 5655.3 | 5509.0 | 1.00 | 1549.1 | 93% | 92% | 85 / 7 / 8 |
| mapped to 1e6 (edge) | 640 | 905.4 | 308.5 | 1.00 | 1558.4 | 88% | 87% | 86 / 2 / 12 |
| natural, about 1e5 | 1548 | 4900.0 | 4897.9 | 1.00 | 1521.0 | 100% | 100% | 35 / 64 / 1 |
| natural, about 3e5 | 1095 | 6592.1 | 6590.3 | 1.00 | 1547.7 | 100% | 100% | 88 / 12 / 0 |
| natural, about 1e6 (edge) | 167 | 6674.9 | 6674.3 | 1.00 | 1556.6 | 99% | 99% | 99 / 1 / 0 |

**quadratic_e1300_nocond_seed_8100_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 100.1 | 100.1 | 1.00 | 471.8 | 0% | 0% | 19 / 77 / 4 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 393.4 | 392.8 | 1.00 | 1015.6 | 0% | 0% | 47 / 53 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1373.9 | 1372.6 | 1.00 | 1370.2 | 46% | 46% | 13 / 87 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 3219.1 | 3193.2 | 1.00 | 1476.6 | 100% | 99% | 0 / 99 / 1 |
| mapped to 1e5 | 640 | 4738.9 | 4622.8 | 1.00 | 1523.4 | 92% | 90% | 6 / 81 / 13 |
| mapped to 3e5 | 640 | 6603.5 | 6461.6 | 1.00 | 1549.1 | 88% | 88% | 78 / 7 / 15 |
| mapped to 1e6 (edge) | 640 | 5434.7 | 4963.4 | 1.00 | 1558.4 | 83% | 80% | 80 / 0 / 20 |
| natural, about 1e5 | 1548 | 5520.8 | 5513.1 | 1.00 | 1521.0 | 100% | 100% | 14 / 85 / 1 |
| natural, about 3e5 | 1095 | 7612.5 | 7608.4 | 1.00 | 1547.7 | 100% | 100% | 89 / 10 / 0 |
| natural, about 1e6 (edge) | 167 | 7741.5 | 7740.4 | 1.00 | 1556.6 | 100% | 100% | 100 / 0 / 0 |

**quadratic_e1300_nocond_seed_8200_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 96.6 | 96.6 | 1.00 | 471.8 | 0% | 0% | 4 / 96 / 0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 362.7 | 362.1 | 1.00 | 1015.6 | 0% | 0% | 18 / 62 / 20 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1254.4 | 1253.6 | 1.00 | 1370.2 | 34% | 34% | 17 / 77 / 6 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 2339.0 | 2338.1 | 1.00 | 1476.6 | 95% | 95% | 4 / 96 / 0 |
| mapped to 1e5 | 640 | 4139.7 | 4137.4 | 1.00 | 1523.4 | 99% | 99% | 27 / 72 / 0 |
| mapped to 3e5 | 640 | 6916.2 | 6908.4 | 1.00 | 1549.1 | 98% | 98% | 85 / 14 / 0 |
| mapped to 1e6 (edge) | 640 | 6360.9 | 6260.8 | 1.00 | 1558.4 | 93% | 92% | 82 / 16 / 1 |
| natural, about 1e5 | 1548 | 4202.4 | 4201.9 | 1.00 | 1521.0 | 100% | 100% | 21 / 78 / 0 |
| natural, about 3e5 | 1095 | 7036.5 | 7033.7 | 1.00 | 1547.7 | 100% | 100% | 83 / 17 / 0 |
| natural, about 1e6 (edge) | 167 | 7516.1 | 7501.1 | 1.00 | 1556.6 | 100% | 100% | 99 / 1 / 0 |

**quadratic_e1300_nocond_seed_8300_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 89.7 | 89.7 | 1.00 | 471.8 | 0% | 0% | 1 / 93 / 6 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 356.7 | 356.6 | 1.00 | 1015.6 | 0% | 0% | 27 / 68 / 5 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 1066.1 | 1065.4 | 1.00 | 1370.2 | 10% | 10% | 37 / 63 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 2284.6 | 2282.1 | 1.00 | 1476.6 | 97% | 97% | 11 / 86 / 3 |
| mapped to 1e5 | 640 | 4538.2 | 4519.0 | 1.00 | 1523.4 | 98% | 98% | 0 / 90 / 9 |
| mapped to 3e5 | 640 | 7968.8 | 7952.2 | 1.00 | 1549.1 | 95% | 95% | 98 / 2 / 0 |
| mapped to 1e6 (edge) | 640 | 4387.7 | 4323.4 | 1.00 | 1558.4 | 78% | 78% | 78 / 22 / 0 |
| natural, about 1e5 | 1548 | 4836.4 | 4830.7 | 1.00 | 1521.0 | 100% | 100% | 4 / 91 / 5 |
| natural, about 3e5 | 1095 | 8287.4 | 8282.4 | 1.00 | 1547.7 | 100% | 100% | 83 / 17 / 0 |
| natural, about 1e6 (edge) | 167 | 8451.1 | 8438.7 | 1.00 | 1556.6 | 99% | 99% | 99 / 1 / 0 |

**quadratic_e1300_seed_8000_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 47.8 | 47.8 | 1.00 | 471.8 | 0% | 0% | 84 / 10 / 6 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 112.0 | 112.0 | 1.00 | 1015.6 | 0% | 0% | 93 / 7 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 235.9 | 235.9 | 1.00 | 1370.2 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 259.9 | 259.8 | 1.00 | 1476.6 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e5 | 640 | 145.8 | 145.8 | 1.00 | 1523.4 | 0% | 0% | 100 / 0 / 0 |
| mapped to 3e5 | 640 | 93.6 | 93.5 | 1.00 | 1549.1 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e6 (edge) | 640 | 65.8 | 65.8 | 1.00 | 1558.4 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 143.9 | 143.9 | 1.00 | 1521.0 | 0% | 0% | 100 / 0 / 0 |
| natural, about 3e5 | 1095 | 88.9 | 88.9 | 1.00 | 1547.7 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e6 (edge) | 167 | 65.5 | 65.5 | 1.00 | 1556.6 | 0% | 0% | 100 / 0 / 0 |

**quadratic_e1300_seed_8100_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 43.3 | 43.3 | 1.00 | 471.8 | 0% | 0% | 86 / 14 / 0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 107.8 | 107.8 | 1.00 | 1015.6 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 246.7 | 246.7 | 1.00 | 1370.2 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 279.4 | 279.4 | 1.00 | 1476.6 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e5 | 640 | 166.4 | 166.3 | 1.00 | 1523.4 | 0% | 0% | 100 / 0 / 0 |
| mapped to 3e5 | 640 | 63.0 | 63.0 | 1.00 | 1549.1 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e6 (edge) | 640 | 27.2 | 27.2 | 1.00 | 1558.4 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 168.5 | 168.4 | 1.00 | 1521.0 | 0% | 0% | 100 / 0 / 0 |
| natural, about 3e5 | 1095 | 57.3 | 57.3 | 1.00 | 1547.7 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e6 (edge) | 167 | 24.3 | 24.3 | 1.00 | 1556.6 | 0% | 0% | 100 / 0 / 0 |

**quadratic_e1300_seed_8200_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 45.5 | 45.5 | 1.00 | 471.8 | 0% | 0% | 83 / 9 / 9 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 106.1 | 106.1 | 1.00 | 1015.6 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 255.1 | 255.1 | 1.00 | 1370.2 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 265.7 | 265.7 | 1.00 | 1476.6 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e5 | 640 | 164.5 | 164.5 | 1.00 | 1523.4 | 0% | 0% | 100 / 0 / 0 |
| mapped to 3e5 | 640 | 65.4 | 65.4 | 1.00 | 1549.1 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e6 (edge) | 640 | 22.9 | 22.9 | 1.00 | 1558.4 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 164.3 | 164.3 | 1.00 | 1521.0 | 0% | 0% | 100 / 0 / 0 |
| natural, about 3e5 | 1095 | 63.5 | 63.5 | 1.00 | 1547.7 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e6 (edge) | 167 | 26.0 | 26.0 | 1.00 | 1556.6 | 0% | 0% | 100 / 0 / 0 |

**quadratic_e1300_seed_8300_plateau_model**

| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: eigenvalues | interval | Worst point: bottom / between / top |
|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 70 | 46.0 | 46.0 | 1.00 | 471.8 | 0% | 0% | 81 / 17 / 1 |
| Part A's draw, kappa 1e+03 to 1e+04 | 343 | 112.4 | 112.4 | 1.00 | 1015.6 | 0% | 0% | 97 / 3 / 0 |
| Part A's draw, kappa 1e+04 to 3e+04 | 153 | 236.5 | 236.5 | 1.00 | 1370.2 | 0% | 0% | 100 / 0 / 0 |
| Part A's draw, kappa 3e+04 to 1e+05 | 74 | 264.0 | 264.0 | 1.00 | 1476.6 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e5 | 640 | 142.1 | 142.1 | 1.00 | 1523.4 | 0% | 0% | 100 / 0 / 0 |
| mapped to 3e5 | 640 | 75.0 | 75.0 | 1.00 | 1549.1 | 0% | 0% | 100 / 0 / 0 |
| mapped to 1e6 (edge) | 640 | 44.5 | 44.5 | 1.00 | 1558.4 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e5 | 1548 | 151.5 | 151.5 | 1.00 | 1521.0 | 0% | 0% | 100 / 0 / 0 |
| natural, about 3e5 | 1095 | 80.6 | 80.6 | 1.00 | 1547.7 | 0% | 0% | 100 / 0 / 0 |
| natural, about 1e6 (edge) | 167 | 52.7 | 52.7 | 1.00 | 1556.6 | 0% | 0% | 100 / 0 / 0 |

## The fills, and below the interval

Mean scores. The fills keep the network's input (the 5 largest and 5 smallest eigenvalues) and replace the others by top (bottom / top)^(t^eta): eta = 1 is geometric, 2 and 4 are the generator's ends. Below: the interval extended to [lambda_min / 2, lambda_max], with the real spectrum's coefficients and scales (kappa of the real spectrum, so a score below the interval's means a loss below lambda_min). "Residual above 1": the matrices on which x P(x) changes sign.

**quadratic_e1300_exact_seed_8000_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 143.9 | 143.8 | 143.8 | 143.8 | 0 | 0 | 0 | 138.3 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 324.5 | 324.3 | 324.3 | 324.4 | 0 | 0 | 0 | 236.2 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1269.6 | 1266.9 | 1267.1 | 1267.8 | 0 | 0 | 0 | 1259.0 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 2872.8 | 2868.7 | 2869.1 | 2870.1 | 0 | 0 | 0 | 2835.3 | 0 | 717.8 |
| mapped to 1e5 | 4865.0 | 4860.5 | 4860.8 | 4862.1 | 1 | 1 | 1 | 3533.3 | 15 | 752.1 |
| mapped to 3e5 | 6711.9 | 6710.5 | 6710.6 | 6711.0 | 5 | 5 | 5 | 3186.6 | 20 | 771.2 |
| mapped to 1e6 (edge) | 6097.6 | 6096.5 | 6096.6 | 6096.9 | 4 | 4 | 4 | 2793.8 | 28 | 778.2 |
| natural, about 1e5 | 5197.9 | 5196.6 | 5196.7 | 5197.0 | 0 | 0 | 0 | 3641.2 | 0 | 750.4 |
| natural, about 3e5 | 7388.7 | 7388.3 | 7388.3 | 7388.4 | 0 | 0 | 0 | 3632.6 | 0 | 770.2 |
| natural, about 1e6 (edge) | 7330.0 | 7329.7 | 7329.7 | 7329.8 | 0 | 0 | 0 | 3641.5 | 0 | 776.9 |

**quadratic_e1300_exact_seed_8100_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 182.2 | 182.1 | 182.1 | 182.1 | 0 | 0 | 0 | 175.5 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 719.9 | 719.5 | 719.5 | 719.7 | 0 | 0 | 0 | 570.7 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1362.6 | 1361.4 | 1361.5 | 1361.8 | 0 | 0 | 0 | 1176.8 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 3641.4 | 3633.9 | 3634.3 | 3635.7 | 0 | 0 | 0 | 3594.0 | 0 | 717.8 |
| mapped to 1e5 | 7234.5 | 7225.2 | 7225.7 | 7228.1 | 0 | 0 | 0 | 6351.7 | 0 | 752.1 |
| mapped to 3e5 | 13130.1 | 13126.2 | 13126.5 | 13127.6 | 0 | 0 | 0 | 6386.3 | 0 | 771.2 |
| mapped to 1e6 (edge) | 12794.2 | 12791.4 | 12791.6 | 12792.3 | 0 | 0 | 0 | 6335.8 | 0 | 778.2 |
| natural, about 1e5 | 7071.4 | 7068.9 | 7069.1 | 7069.8 | 0 | 0 | 0 | 5814.6 | 0 | 750.4 |
| natural, about 3e5 | 12272.4 | 12270.8 | 12270.8 | 12271.3 | 0 | 0 | 0 | 6202.7 | 0 | 770.2 |
| natural, about 1e6 (edge) | 12773.0 | 12772.4 | 12772.4 | 12772.6 | 0 | 0 | 0 | 6308.7 | 0 | 776.9 |

**quadratic_e1300_exact_seed_8200_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 112.2 | 112.2 | 112.2 | 112.2 | 0 | 0 | 0 | 98.2 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 464.9 | 464.2 | 464.2 | 464.4 | 0 | 0 | 0 | 334.1 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1344.5 | 1343.0 | 1343.1 | 1343.6 | 0 | 0 | 0 | 1342.2 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 3196.6 | 3192.1 | 3192.4 | 3193.9 | 0 | 0 | 0 | 3186.4 | 0 | 717.8 |
| mapped to 1e5 | 6244.6 | 6228.3 | 6229.3 | 6234.1 | 0 | 0 | 0 | 4921.1 | 0 | 752.1 |
| mapped to 3e5 | 9748.0 | 9744.7 | 9744.8 | 9745.7 | 0 | 0 | 0 | 4774.7 | 0 | 771.2 |
| mapped to 1e6 (edge) | 9431.3 | 9429.3 | 9429.4 | 9429.9 | 0 | 0 | 0 | 4685.8 | 1 | 778.2 |
| natural, about 1e5 | 6507.1 | 6504.0 | 6504.1 | 6504.9 | 0 | 0 | 0 | 4628.0 | 0 | 750.4 |
| natural, about 3e5 | 9461.5 | 9460.6 | 9460.7 | 9460.9 | 0 | 0 | 0 | 4628.0 | 0 | 770.2 |
| natural, about 1e6 (edge) | 9464.6 | 9464.0 | 9464.0 | 9464.2 | 0 | 0 | 0 | 4690.0 | 0 | 776.9 |

**quadratic_e1300_exact_seed_8300_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 132.4 | 132.3 | 132.3 | 132.3 | 0 | 0 | 0 | 113.8 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 576.8 | 576.4 | 576.4 | 576.5 | 0 | 0 | 0 | 392.8 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1433.7 | 1432.4 | 1432.4 | 1432.8 | 0 | 0 | 0 | 1396.7 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 3118.0 | 3115.4 | 3115.6 | 3116.3 | 0 | 0 | 0 | 3101.2 | 0 | 717.8 |
| mapped to 1e5 | 6379.6 | 6374.4 | 6374.9 | 6376.6 | 0 | 0 | 0 | 5739.1 | 1 | 752.1 |
| mapped to 3e5 | 11805.3 | 11802.3 | 11802.4 | 11803.4 | 0 | 0 | 0 | 5780.5 | 4 | 771.2 |
| mapped to 1e6 (edge) | 11593.9 | 11591.0 | 11591.1 | 11591.8 | 0 | 0 | 0 | 5739.9 | 4 | 778.2 |
| natural, about 1e5 | 6685.2 | 6683.6 | 6683.7 | 6684.1 | 0 | 0 | 0 | 5177.8 | 0 | 750.4 |
| natural, about 3e5 | 11119.2 | 11118.3 | 11118.4 | 11118.6 | 0 | 0 | 0 | 5465.2 | 0 | 770.2 |
| natural, about 1e6 (edge) | 11310.6 | 11310.0 | 11310.1 | 11310.2 | 0 | 0 | 0 | 5595.8 | 0 | 776.9 |

**quadratic_e1300_nocond_seed_8000_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 98.5 | 38.4 | 105.4 | 76.7 | 0 | 0 | 0 | 80.7 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 459.2 | -6.2 | 379.2 | 205.2 | 258 | 0 | 0 | 397.0 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1417.1 | -1.0 | 965.3 | 934.6 | 153 | 0 | 0 | 1255.0 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 3079.9 | -2.5 | 2160.4 | 3399.8 | 74 | 0 | 0 | 2309.5 | 0 | 717.8 |
| mapped to 1e5 | 4792.5 | -4.6 | 3762.9 | 4839.0 | 640 | 0 | 0 | 2864.1 | 0 | 752.1 |
| mapped to 3e5 | 5655.3 | -10.9 | 6087.5 | 5191.7 | 640 | 13 | 33 | 2518.1 | 42 | 771.2 |
| mapped to 1e6 (edge) | 905.4 | -36.9 | 3591.4 | -3996.5 | 639 | 25 | 134 | -2636.1 | 83 | 778.2 |
| natural, about 1e5 | 4900.0 | -6.4 | 3848.6 | 4837.1 | 1548 | 0 | 0 | 2959.7 | 0 | 750.4 |
| natural, about 3e5 | 6592.1 | -12.3 | 6390.8 | 5888.1 | 1095 | 0 | 4 | 3317.9 | 0 | 770.2 |
| natural, about 1e6 (edge) | 6674.9 | -17.9 | 6268.6 | 6157.2 | 167 | 0 | 3 | 3221.2 | 1 | 776.9 |

**quadratic_e1300_nocond_seed_8100_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 100.1 | 58.4 | 104.3 | 87.1 | 0 | 0 | 0 | 74.2 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 393.4 | 82.2 | 415.5 | 343.3 | 0 | 0 | 0 | 280.5 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1373.9 | 72.4 | 1305.5 | 1145.8 | 0 | 0 | 0 | 1299.4 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 3219.1 | 45.3 | 2034.9 | 2403.2 | 0 | 0 | 0 | 2814.4 | 0 | 717.8 |
| mapped to 1e5 | 4738.9 | 54.1 | 3402.2 | 3323.3 | 5 | 13 | 47 | 3288.3 | 46 | 752.1 |
| mapped to 3e5 | 6603.5 | 16.2 | 7279.4 | 6018.6 | 12 | 29 | 86 | 3171.7 | 71 | 771.2 |
| mapped to 1e6 (edge) | 5434.7 | -9.0 | 4945.5 | 5420.7 | 52 | 57 | 101 | 1944.9 | 115 | 778.2 |
| natural, about 1e5 | 5520.8 | 45.4 | 3683.4 | 3867.8 | 7 | 0 | 1 | 3616.7 | 0 | 750.4 |
| natural, about 3e5 | 7612.5 | 23.3 | 7498.7 | 7072.6 | 31 | 0 | 1 | 3784.1 | 0 | 770.2 |
| natural, about 1e6 (edge) | 7741.5 | 4.5 | 7223.2 | 7551.0 | 5 | 0 | 1 | 3841.9 | 0 | 776.9 |

**quadratic_e1300_nocond_seed_8200_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 96.6 | 52.5 | 98.2 | 77.8 | 0 | 0 | 0 | 63.4 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 362.7 | 102.1 | 325.7 | 336.1 | 0 | 0 | 0 | 228.0 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1254.4 | 49.5 | 940.0 | 1152.7 | 0 | 0 | 0 | 960.9 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 2339.0 | 8.5 | 1575.2 | 2131.3 | 10 | 0 | 0 | 1838.1 | 0 | 717.8 |
| mapped to 1e5 | 4139.7 | -5.0 | 2976.0 | 3355.3 | 621 | 0 | 0 | 2630.4 | 0 | 752.1 |
| mapped to 3e5 | 6916.2 | -104.5 | 6176.5 | 5193.8 | 640 | 0 | 0 | 3504.7 | 0 | 771.2 |
| mapped to 1e6 (edge) | 6360.9 | -4021.3 | 1915.9 | 6523.6 | 640 | 130 | 1 | 3217.1 | 17 | 778.2 |
| natural, about 1e5 | 4202.4 | -31.2 | 2861.5 | 3460.1 | 1214 | 0 | 0 | 2674.2 | 0 | 750.4 |
| natural, about 3e5 | 7036.5 | -439.1 | 5057.7 | 5658.9 | 1095 | 0 | 0 | 3560.3 | 0 | 770.2 |
| natural, about 1e6 (edge) | 7516.1 | -4870.4 | 3579.0 | 6855.1 | 167 | 0 | 0 | 3744.2 | 0 | 776.9 |

**quadratic_e1300_nocond_seed_8300_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 89.7 | 47.4 | 104.9 | 66.8 | 0 | 0 | 0 | 70.4 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 356.7 | -125.1 | 419.7 | 240.0 | 310 | 0 | 0 | 214.6 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 1066.1 | -78.7 | 908.7 | 812.4 | 153 | 0 | 0 | 636.4 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 2284.6 | -36.8 | 1668.4 | 1436.6 | 73 | 0 | 0 | 1707.9 | 0 | 717.8 |
| mapped to 1e5 | 4538.2 | 0.7 | 3696.5 | 2421.5 | 51 | 0 | 0 | 3324.4 | 0 | 752.1 |
| mapped to 3e5 | 7968.8 | -5.3 | 6629.5 | 7234.5 | 97 | 0 | 0 | 3906.1 | 1 | 771.2 |
| mapped to 1e6 (edge) | 4387.7 | -14.8 | -9022.3 | 5902.5 | 96 | 539 | 0 | 1471.6 | 78 | 778.2 |
| natural, about 1e5 | 4836.4 | -9.9 | 4145.0 | 2761.1 | 407 | 0 | 0 | 3310.3 | 0 | 750.4 |
| natural, about 3e5 | 8287.4 | 0.3 | 7403.4 | 7260.4 | 10 | 0 | 0 | 4137.9 | 0 | 770.2 |
| natural, about 1e6 (edge) | 8451.1 | 0.8 | 2778.5 | 6868.9 | 1 | 31 | 0 | 4149.6 | 1 | 776.9 |

**quadratic_e1300_seed_8000_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 47.8 | 27.5 | 46.5 | 53.2 | 0 | 0 | 0 | 25.1 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 112.0 | 55.8 | 112.3 | 117.6 | 0 | 0 | 0 | 58.1 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 235.9 | 20.2 | 240.0 | 258.1 | 0 | 0 | 0 | 119.9 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 259.9 | 8.6 | 250.8 | 292.6 | 3 | 0 | 0 | 131.1 | 0 | 717.8 |
| mapped to 1e5 | 145.8 | 12.0 | 105.9 | 185.6 | 0 | 0 | 0 | 73.4 | 0 | 752.1 |
| mapped to 3e5 | 93.6 | 10.0 | 46.8 | 138.7 | 0 | 0 | 0 | 46.9 | 0 | 771.2 |
| mapped to 1e6 (edge) | 65.8 | 8.8 | 21.3 | 115.9 | 0 | 0 | 0 | 32.9 | 0 | 778.2 |
| natural, about 1e5 | 143.9 | 13.1 | 104.9 | 185.0 | 0 | 0 | 0 | 72.4 | 0 | 750.4 |
| natural, about 3e5 | 88.9 | 11.0 | 45.4 | 133.6 | 0 | 0 | 0 | 44.6 | 0 | 770.2 |
| natural, about 1e6 (edge) | 65.5 | 9.6 | 25.6 | 115.2 | 0 | 0 | 0 | 32.8 | 0 | 776.9 |

**quadratic_e1300_seed_8100_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 43.3 | 30.3 | 42.2 | 35.5 | 0 | 0 | 0 | 24.2 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 107.8 | 129.1 | 101.5 | 105.4 | 0 | 0 | 0 | 55.8 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 246.7 | 107.7 | 242.4 | 239.6 | 0 | 0 | 0 | 123.8 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 279.4 | 52.2 | 248.0 | 246.3 | 0 | 0 | 0 | 139.7 | 0 | 717.8 |
| mapped to 1e5 | 166.4 | 35.4 | 135.7 | 134.1 | 0 | 0 | 0 | 83.3 | 0 | 752.1 |
| mapped to 3e5 | 63.0 | 27.6 | 51.4 | 39.2 | 0 | 0 | 0 | 31.5 | 0 | 771.2 |
| mapped to 1e6 (edge) | 27.2 | 25.6 | 22.4 | 10.2 | 0 | 0 | 0 | 13.6 | 0 | 778.2 |
| natural, about 1e5 | 168.5 | 32.2 | 133.6 | 142.5 | 0 | 0 | 0 | 84.4 | 0 | 750.4 |
| natural, about 3e5 | 57.3 | 25.3 | 50.9 | 42.6 | 0 | 0 | 0 | 28.7 | 0 | 770.2 |
| natural, about 1e6 (edge) | 24.3 | 25.3 | 27.0 | 14.4 | 0 | 0 | 0 | 12.1 | 0 | 776.9 |

**quadratic_e1300_seed_8200_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 45.5 | 20.7 | 49.7 | 41.8 | 0 | 0 | 0 | 28.0 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 106.1 | 66.3 | 99.0 | 101.4 | 0 | 0 | 0 | 55.5 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 255.1 | 40.5 | 240.8 | 207.3 | 0 | 0 | 0 | 127.6 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 265.7 | 12.2 | 270.3 | 237.9 | 0 | 0 | 0 | 132.8 | 0 | 717.8 |
| mapped to 1e5 | 164.5 | 2.3 | 162.6 | 178.6 | 0 | 0 | 0 | 82.4 | 0 | 752.1 |
| mapped to 3e5 | 65.4 | 4.9 | 59.7 | 74.4 | 0 | 0 | 0 | 32.7 | 0 | 771.2 |
| mapped to 1e6 (edge) | 22.9 | 11.2 | 19.5 | 22.6 | 0 | 0 | 0 | 11.4 | 0 | 778.2 |
| natural, about 1e5 | 164.3 | 2.0 | 164.7 | 192.0 | 0 | 0 | 0 | 82.3 | 0 | 750.4 |
| natural, about 3e5 | 63.5 | 4.2 | 64.0 | 85.9 | 0 | 0 | 0 | 31.8 | 0 | 770.2 |
| natural, about 1e6 (edge) | 26.0 | 9.0 | 28.3 | 37.5 | 0 | 0 | 0 | 13.0 | 0 | 776.9 |

**quadratic_e1300_seed_8300_plateau_model**

| Spectra | Model: eigenvalues | fill, eta = 1 | fill, eta = 2 | fill, eta = 4 | Residual above 1: eta = 1 | eta = 2 | eta = 4 | Below: model | residual above 1 | 5 x 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Part A's draw, kappa 0 to 1e+03 | 46.0 | 13.3 | 48.4 | 39.2 | 0 | 0 | 0 | 24.8 | 0 | 159.0 |
| Part A's draw, kappa 1e+03 to 1e+04 | 112.4 | 3.8 | 114.6 | 109.8 | 0 | 0 | 0 | 57.4 | 0 | 420.7 |
| Part A's draw, kappa 1e+04 to 3e+04 | 236.5 | -935.4 | 250.5 | 258.6 | 112 | 0 | 0 | 119.7 | 0 | 642.4 |
| Part A's draw, kappa 3e+04 to 1e+05 | 264.0 | -1966.3 | 248.5 | 323.5 | 57 | 0 | 0 | 133.0 | 0 | 717.8 |
| mapped to 1e5 | 142.1 | -2.2 | 93.7 | 252.7 | 2 | 0 | 0 | 71.6 | 0 | 752.1 |
| mapped to 3e5 | 75.0 | -0.6 | 40.4 | 177.3 | 1 | 0 | 0 | 37.6 | 0 | 771.2 |
| mapped to 1e6 (edge) | 44.5 | -6054.2 | 21.0 | 117.5 | 233 | 0 | 0 | 22.3 | 0 | 778.2 |
| natural, about 1e5 | 151.5 | -72.6 | 96.0 | 255.1 | 66 | 0 | 0 | 76.3 | 0 | 750.4 |
| natural, about 3e5 | 80.6 | -3.7 | 39.6 | 181.6 | 3 | 0 | 0 | 40.4 | 0 | 770.2 |
| natural, about 1e6 (edge) | 52.7 | -531.9 | 24.4 | 136.5 | 10 | 0 | 0 | 26.4 | 0 | 776.9 |
