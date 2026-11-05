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
