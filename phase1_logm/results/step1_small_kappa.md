# Step 1 at small κ: two arms

Task: `sessions/tasks/2026-11-05_small_kappa.md`. This file holds the hypotheses, written on 5 November before the
runs. The results will be added below them.

## The runs

Each arm changes one thing against the exact runs. Those runs are quadratic, `state_norm=exact`, loss
`log_ratio_exp`, 1300 epochs, `job_summary/2026-11-04/q1300_exact/`.
- **Arm 1, small κ only:** `MAX_KAPPA=1e3`, seeds 8000 and 8100. The training spectra and the trainer's held-out set
  keep only κ < 1e3, by rejection in `generate_linsolve`.
- **Arm 2, a wider coefficient network:** `MLP_BLOCK=relu_mlp_norm_hid HID_DIM=64`, full range, seeds 8000 and 8100.
  - As first planned (`HID_DIM=64` alone) it would have changed nothing. The block every run uses, `relu_mlp_norm`
    (`TwoLayerReluMLPwithNorm`, `src/model/modules.py`), ignores `hid_dim`: its hidden layer has `state_dim` = 2 x 5 +
    1 = 11 units.
  - So the baseline width is 11, not 16: 11 x 11 + 13 x 11 weights and 24 biases, 288 parameters per step (13
    outputs: the 12 coefficients and |c₄|'s). `hid_dim` only reached the checkpoint path.
  - The new block `relu_mlp_norm_hid` (`TwoLayerReluMLPwithNormHid`) is the same network with a hidden layer of
    `hid_dim` units: 64 x 11 + 13 x 64 weights and 77 biases, 1,613 parameters per step.
  - Whether capacity limits the arm is now an open question.
- **Two more facts about the block.**
  - It has no normalization layer despite its name: "withNorm" refers to its extra output, the step's divisor |c₄|.
    The network reads the raw input: the 5 largest and 5 smallest eigenvalues, divided by the norm estimate, and a 1.
    That bears on the hedging found in `step1_effective_interval.md`, since a tiny λmin enters next to λmax ≈ 1.
  - Phase 0's LinsolveBackbone used the same block, so Phase 0's "hid_dim 16" was 11 too.

## Hypotheses, stated before the runs

The head's (5 November):
- **Arm 1, H1, competition between bands.** Trained alone, the network reaches at least the 2 x 6 composition from
  κ = 1e2 to 1e3. On Part A's draw that is 151 from 1e2 to 3e2 and 229 from 3e2 to 1e3, against 62 to 107 and 120
  to 214 for the exact and penalty models. The failure would then come from one network covering five decades of κ.
- **Arm 1, H2, optimization.** Trained alone, it still stays well below 2 x 6. Then the training path from the
  linear start does not find the composition's structure, which the step can express exactly under exact (the
  hand-set check: 349.1). The next test would be to start from the hand-set composition.
- **Arm 2.** If small κ improves and large κ is kept, the 16-wide network's capacity was the limit, which would
  explain H1. If nothing changes, capacity is not the cause.

Code's, written after the diagnostic below and before the runs:
- **Arm 1: H2 rather than H1.**
  - Below κ = 1e2, L_obj already puts 51 to 54% of its weight on these matrices. Still, the exact models' polynomial
    there is worth a Chebyshev polynomial of degree about 20, and 21 to 26 even on the wider interval it is built for.
  - So removing the large-κ matrices changes the weighting less than it seems, and the training path is the more
    likely limit.
  - Prediction: arm 1's mean score from κ = 1e2 to 1e3 rises by less than 30% over the exact runs on the same
    matrices, and stays below 2 x 6 in both bands.
  - What would refute it: arm 1 at or above 2 x 6 in both bands. Then its failures against the series floored at
    2^-16 below κ = 1e3 would also fall below 1%: 2 x 6 reaches the floor up to about κ = 92 and beats the series
    above it.
- **Arm 2: capacity is not the cause (withdrawn).**
  - First version: the 2 x 6 composition's coefficients are smooth functions of λmin and λmax alone, which a 16-wide
    network can represent. Prediction: small κ within the exact runs' seed spread (±30%), and large κ unchanged
    within that spread.
  - Withdrawn on 5 November, before any run. The network is 11 wide, not 16. One layer of 11 ReLU units must give 13
    coefficients per step across five decades of κ, so capacity is a more plausible limit than I assumed.
  - New prediction, for the corrected arm (`relu_mlp_norm_hid`, width 64), before the runs:
    - capacity is part of the cause;
    - from κ = 1e2 to 1e3, the score rises by more than 30% over the exact twins, but stays below 2 x 6;
    - large κ is kept within the seed spread.

The diagnostic behind Code's predictions (`step1_effective_interval.md`, run before these):
- The exact and penalty models act as if λmin were smaller than it is: by a factor of 1.3 to 3.5 below κ = 1e3, and
  1.5 to 7.5 above 1e4.
- On their own effective interval their polynomials are worth a Chebyshev polynomial of degree:
  - 21 to 40 below κ = 1e2;
  - 38 to 106 from 1e2 to 1e3;
  - 160 to 360 above 1e4.
- So at small κ the polynomial is mainly poor on the interval it aims at, not aimed at the wrong interval.

## Caveats

- **Arm 1's usability rule and plateau model judge κ < 1e3 only.** Its held-out set is filtered like its training
  set. A model that is good below 1e3 and diverges above it is therefore usable; its behaviour above 1e3 is not part
  of the question. The comparison with the other arms is made offline on Part A's and Part D's κ < 1e3 matrices.
- **Arm 1 has a different mix of sizes.** The trainer still draws 10,000 spectra per training size. So sizes 1000 and
  2000 weigh far more in arm 1's small-κ training than in the full run's small-κ matrices, where κ < 1e3 is 63% of
  size 100 and 34% of size 500, but 10% of size 1000 and 1% of size 2000.
- **Arm 1 generates its spectra slowly.** At size 2000 only 0.6% of draws pass the filter: the smoke run needed
  166,736 draws for 1,000 spectra, in about 10 minutes on a laptop CPU. The trainer draws 10,000 per size, so this
  costs about 1.5 to 2 hours per job, once, before training starts.
- **Arm 2 starts from a different network.** The coefficient network has another width, so the same seed does not
  give the same starting network as the exact run. Its pairing with the exact runs is by seed and spectra only.

## Evaluation (after the runs)

- The usability rule, and reliability and quality reported separately.
- Per κ band, against the 2 x 6 and 5 x 3 compositions:
  - on Part A's draw;
  - on Part D's sets, which have more small-κ matrices (1,049 below κ = 1e3 at dimension 1000; 3,368 on the
    training sizes).
- Failures against the series floored at 2^-16 and 2^-24.
- The effective-interval diagnostic.
- For arm 1, only κ < 1e3.

## Results (5 November, evening)

Models: `job_summary/2026-11-06/q1300_k1e3/` (arm 1) and `q1300_h64/` (arm 2), seeds 8000 and 8100. Twins:
`job_summary/2026-11-04/q1300_exact/`. Head's scratch check: `small_kappa_arms.py`. Code's tables below come from
`robustness.py` and `effective_interval.py` run on the three folders. Their per-matrix numbers are in
`job_summary/2026-11-06/step1_robustness_arms.csv` and `step1_effective_interval_arms.csv` (ignored by git).

**Reliability.** 4 of 4 usable, with no collapse in the plateau and none after start-up. Trainer held-out:
- arm 1: 212.1 and 174.9 (on κ < 1e3 only);
- arm 2: 1044.9 and 951.6, against the twins' 832.4 and 1249.5.

**Quality below κ = 1e3, Part D's sets** (eigenvalue level, float64; mean score per band):

| Set | Model | < 30 | 30 to 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | Below the floored series, κ < 1e3 |
|---|---|---|---|---|---|---|
| Dimension 1000 (29, 78, 208, 734 matrices) | 2 x 6 | 38.3 | 94.2 | 149.2 | 232.7 | 3.3% (2^-24), 0% (2^-16) |
| | 5 x 3 | 47.0 | 190.0 | 317.0 | 537.3 | 0% |
| | arm 1, 8000 / 8100 | 9.2 / 8.1 | 43.4 / 37.3 | 115.5 / 99.5 | **261.7** / 209.3 | 18.6% / 22.0% |
| | arm 2, 8000 / 8100 | 8.6 / 7.8 | 35.8 / 37.6 | 79.9 / 75.0 | 158.8 / 136.5 | 29.1% / 32.8% |
| | exact twins, 8000 / 8100 | 6.7 / 6.8 | 26.3 / 28.5 | 65.9 / 75.3 | 172.5 / 223.8 | 31.9% / 27.3% |
| | exact, 8200 / 8300 | 7.3 / 7.1 | 28.8 / 31.4 | 62.3 / 68.1 | 134.0 / 158.3 | 44.6% / 33.8% |
| Training sizes (132, 316, 967, 1953 matrices) | 2 x 6 | 43.4 | 94.4 | 151.7 | 228.8 | 3.7% (2^-24), 0% (2^-16) |
| | 5 x 3 | 56.8 | 191.0 | 322.7 | 526.0 | 0% |
| | arm 1, 8000 / 8100 | 10.8 / 9.8 | 42.9 / 37.0 | 116.9 / 102.7 | **254.7** / 199.3 | 23.2% / 27.9% |
| | arm 2, 8000 / 8100 | 10.2 / 9.4 | 35.6 / 37.2 | 84.8 / 79.7 | 163.6 / 145.2 | 36.8% / 41.7% |
| | exact twins, 8000 / 8100 | 8.0 / 7.5 | 26.2 / 29.2 | 68.9 / 78.4 | 174.0 / 218.1 | 43.2% / 38.4% |

- The models' failures are the same at both floors: they miss the series by far more than rounding. The 2 x 6's
  failures at 2^-24 are matrices where it sits at float32's floor.
- Below κ = 1e2 every model of every arm is below the floored series on 100% of the matrices, as before.
- The head's numbers on his own dimension-1000 κ < 1e3 set agree:
  - arm 1: 123 and 106 from 1e2 to 3e2, 261 and 209 from 3e2 to 1e3;
  - twins: 70 and 80, then 173 and 227;
  - 2 x 6: 154 and 234;
  - failures below 1e3: arm 1 16 and 19%, twins 33 and 26%.
- Large κ, arm 2 (head's, Part A's draw): from 3e4 to 1e5, 3522 and 3086, against the twins' 2873 and 3641. Part A's
  mean: 1030 and 887, against 825 and 1153.

**Effective interval, Part D's dimension-1000 set.** Median λmin / l_eff, then the Chebyshev-equivalent degree on
[λmin, λmax] → on [l_eff, λmax]:

| Model | < 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | above 1e4 |
|---|---|---|---|---|---|
| arm 1, 8000 | 1.60; 28 → 38 | 1.41; 49 → 58 | **1.00**; 69 → 74 | (not trained there) | (not trained there) |
| arm 1, 8100 | 1.43; 24 → 34 | 1.13; 42 → 43 | **1.01**; 58 → 61 | | |
| arm 2, 8000 | 1.43; 24 → 31 | 1.90; 37 → 53 | 1.45; 47 → 53 | 1.33; 77 → 102 | 5.54; 134 → 337 |
| arm 2, 8100 | 1.62; 25 → 35 | 1.73; 36 → 47 | 1.52; 43 → 52 | 1.41; 70 → 81 | 5.35; 128 → 298 |
| exact twin, 8000 | 1.57; 19 → 21 | 2.02; 32 → 45 | 2.19; 50 → 80 | 1.13; 58 → 63 | 3.27; 128 → 244 |
| exact twin, 8100 | 1.29; 20 → 22 | 3.55; 35 → 72 | 3.02; 60 → 106 | 1.56; 98 → 126 | 1.48; 129 → 159 |

The compositions: 1.00 in every band below 1e4; degree 63 for 2 x 6 and 124 for 5 x 3.

**The loss, κ < 1e3** (`step1_composition_start.md`, 256 spectra at each training size, κ < 1e3 kept, float32,
`log_ratio_exp`; L_reg is 0 there for every model). L_obj:
- 2 x 6: 0.0083;
- arm 1: 0.0126 and 0.0143;
- arm 2: 0.0155 and 0.0166;
- the four exact seeds: 0.0169 to 0.0191.

**The linear arm at small κ** (head's check, `l1300_nocond`, against Chebyshev of degree 12 through the score's
normalized residual 2ε/(1 + ε), which reproduces CONTEXT's 14.2). Share of that optimum:

| κ band | Share |
|---|---|
| 1e2 to 1e3 | 96 to 99% |
| 30 to 1e2 | 85 to 93% |
| below 30 | 69 to 75% |

The linear arm also weakens at small κ, but much less than the quadratic arm. The head's reading: both arms fall
short where their degree exceeds √κ (12 for the linear arm, so κ below about 144). There the best polynomial depends
sharply on [λmin, λmax].

## Verdicts

- **Head's H1 (arm 1 reaches 2 x 6 from 1e2 to 1e3): refuted; H2 holds.**
  - From 1e2 to 3e2 both arm 1 seeds stay well below 2 x 6 (115.5 and 99.5, against 149.2 at dimension 1000).
  - From 3e2 to 1e3 seed 8000 is above it (261.7 against 232.7) and 8100 below (209.3).
  - Training on small κ alone helps (failures below 1e3: 18.6 and 22.0%, against the twins' 31.9 and 27.3%) but does
    not reach the composition.
  - Arm 1 also ends at a worse point of its own loss than the composition: L_obj 0.0126 and 0.0143, against 0.0083.
    So the shortfall is not the loss's preference. It is the training path, or what the network can represent.
- **Code's arm 1 prediction: half refuted.**
  - "A rise of less than 30% over the twins" is refuted from 1e2 to 3e2 (+75% and +32%), and from 3e2 to 1e3 for
    seed 8000 (+52%; 8100: -6%).
  - "Below 2 x 6 in both bands" holds from 1e2 to 3e2, but not for seed 8000 from 3e2 to 1e3.
  - H2 rather than H1 holds.
- **Head's arm 2 and Code's corrected prediction: capacity is not the cause.**
  - From 1e2 to 1e3, the 64-wide network changes the twins' scores by +21% and 0% (1e2 to 3e2) and by -8% and -39%
    (3e2 to 1e3). Its failures below 1e3 are 29.1 and 32.8%, within the four exact seeds' 27.3 to 44.6%.
  - Code's prediction of a rise above 30% is refuted.
  - Large κ is kept within the seed spread.
- **New, from the effective interval: without large κ, the hedging largely goes.**
  - From 3e2 to 1e3, arm 1's λmin / l_eff is 1.00 and 1.01, against the twins' 2.19 and 3.02. From 1e2 to 3e2 it is
    1.41 and 1.13, against 2.02 and 3.55.
  - Arm 2 hedges as the twins do (1.43 to 1.90 below 1e3; 5.35 and 5.54 above 1e4).
  - So the hedging at small κ comes with training on large κ, not with the network's width.
  - But arm 1's polynomial is still poor on its own interval below 3e2: degree 24 to 28 below 1e2, and 42 to 49 from
    1e2 to 3e2, where 2 x 6 holds 63 and 5 x 3 124.
  - A possible link with `step1_composition_start.md`: polynomials of this degree are very sensitive to their
    coefficients at large κ, and one built for a wider interval tolerates errors better.
- **What remains below κ = 1e2:** neither the weighting (L_obj already puts about half its weight there), nor
  competition with large κ (arm 1), nor capacity (arm 2) explains the shortfall.
  - The planned next test was a start from the composition, which cannot be run as built: it leaves the composition
    in its first epoch (`step1_composition_start.md`).
  - The log input (B, four seeds, jobs 1091314 to 1091317, launched on the night of 5 November) tests the input's
    resolution.
