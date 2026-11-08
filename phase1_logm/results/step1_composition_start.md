# Step 1: starting at the composition, and a log-eigenvalue input

Task: `sessions/tasks/2026-11-05_composition_start.md`. This file holds the hypotheses, written on 5 November before the
runs, and the checks made before them. The results will be added below.

## The runs

Each arm changes one thing against the exact runs. Those runs are quadratic, `state_norm=exact`, loss
`log_ratio_exp`, 1300 epochs, the 11-wide block `relu_mlp_norm`, `job_summary/2026-11-04/q1300_exact/`. The twins are
seeds 8000 and 8100.
- **A, composition start:** `COEFF_BASE=comp_2x6`.
  - Each step's coefficients are the hand-set 2 x 6 composition's plus the network's output.
  - The composition is computed from the input's λmin and λmax: the smallest and largest of the 10 eigenvalues the
    network sees, divided by the norm estimate (`src/model/logm_composition.py`).
  - The network's last layer starts at zero, weights and bias, so the model starts as the composition. Its first
    layer is the twin's (same seed, same draws).
  - How the 10 steps hold the composition (as in `exact_checks.py`, check 3):
    - step 1 forms X1 = a + bA, and A X1 with its product;
    - step 2 forms X2 = X1 (a + b A X1);
    - steps 3, 5, 7 and 9 form A X;
    - steps 4, 6, 8 and 10 form X (a + b A X).
    So there are 6 doublings, of degree 2^6 - 1 = 63.
  - The step's formulas are rewritten so that nothing cancels in float32: the original ones divide by 0 once the
    interval has shrunk below rounding, at κ below about 20 in float64.
- **B, log input:** `INPUT_TRANSFORM=log`. The network reads the logs of its 10 input eigenvalues; the constant 1 is
  kept. With the 1 in the input, that is the same as the logs of the ratios to λmax plus log λmax. Same starting
  weights as the twin.
  - B runs on four seeds, 8000 to 8300, each paired with an exact twin: their seed spread is wide (held-out 832 to
    1250).
  - A's jobs are held (the check below). B's four were launched on the night of 5 November: jobs 1091314 to 1091317
    (commit 32f8ce9).
- **A on κ < 1e3:** `COEFF_BASE=comp_2x6 MAX_KAPPA=1e3`, seeds 8000 and 8100, queued after the four jobs above. Its
  training spectra and held-out set keep only κ < 1e3, as arm 1's (`step1_small_kappa.md`). There L_reg is about 0,
  so the loss is L_obj alone. Its twins are A (full range) and arm 1 (`job_summary/2026-11-06/q1300_k1e3/`).
  - DATA_DIR `quadratic_exact_k1e3_comp_2x6_e1300_log_ratio_exp_seed_<seed>`.
  - Checkpoint segment `shift_0.0_maxkappa_1000_base_comp_2x6`, which the job script finds with
    `shift_0.0_maxkappa_*_base_comp_2x6`. Both differ from every other run's.
- Both options are buffers of the state dict when on. So `load_model` (`phase1_logm/tools/inference/dense_precision.py`)
  rebuilds each model from its checkpoint alone, and every older checkpoint loads as before.

## Checks before the runs (Code, 5 November)

- **The defaults change nothing** (`src/test/test_logm_composition.py`):
  - the default model builds the same input and the same coefficients as before;
  - its state dict has no new entry;
  - with the same seed, A changes only the zeroed last layer, and B changes no weight.
  - All 29 tests pass in the autospec environment (21 before, 8 new).
- **A starts at the composition.**
  - At initialisation the model's coefficients equal the hand-set ones (exact_checks' original formulas) to 1e-6
    relative, from κ = 10.
  - On Part A's held-out draw, divided by the evaluation's norm estimate, the model at initialisation scores 349.12
    in float64, the same as the hand-set coefficients, and 348.96 in float32 (hand-set 348.99).
  - In the 1300-epoch schedule the learning rate is 0 during epoch 0: the warmup factor is the epoch over 130. So
    the trainer's epoch-0 evaluation is the composition itself.
  - In a run at the launcher's settings (10,000 spectra per size, batch 500, the 1300-epoch schedule; seed 8000, cut
    after a few epochs), the trainer's epoch-0 held-out score is 348.43. B's is -853.13, the same as its twin's
    (-853.13): the linear start.
- **B's log input is active.** With the same seed, B and its twin have the same weights. Their 11 inputs differ (for
  the first matrix, 0.80 ... 0.00029 against -0.22 ... -8.16), and their step-0 coefficients differ by up to 2.2.
  Their epoch-0 score is the same because it is saturated: r = 2 (P changes sign) on 615 of 640 matrices for the twin
  and on 640 for B, and a score with r = 2 does not depend on the model.
- **A leaves the composition in its first epoch of training, so it cannot test H_path against H_loss.**
  - At the launcher's settings, epoch 1 trains at a learning rate of 5e-4 / 130 = 3.8e-6.
  - After it, A's held-out score is 40.6, against 348.4 at epoch 0. On Part A's draw every band falls by a factor of 7
    to 30: 79, 151, 229, 346, 394 and 403 become 6, 5, 8, 29, 48 and 58 (κ below 1e2, then up to 3e2, 1e3, 1e4, 3e4
    and 1e5).
  - A's own loss rises tenfold (L_obj 0.003 to 0.048, L_reg 0.047 to 0.47). So this is not the loss preferring
    another point: the optimizer's steps are too large for the composition.
  - The trainer's held-out score over the first epochs is 348.4, 40.6, -616.6 and 0.03 (epochs 0 to 3). By epoch 3, A
    is where a linear start is: its twin's run scored -1.3 at epoch 3 and 0.65 at epoch 5. B over the same epochs:
    -853.1, -0.003, -0.21 and 0.64.
  - The reason is the composition's sensitivity to its coefficients (float32, Part A's draw, mean score per band as
    above):

    | Noise on the coefficients | < 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 |
    |---|---|---|---|---|---|---|
    | none | 79 | 151 | 229 | 346 | 394 | 403 |
    | absolute 1e-6, every coefficient of steps 2 to 10 | 30 | 80 | 76 | -32 | -671 | -1579 |
    | absolute 1e-5, step 1 only | 79 | 150 | 226 | 331 | 325 | 245 |
    | relative 1e-6, nonzero coefficients only | 79 | 151 | 228 | 345 | 390 | 393 |
    | relative 1e-4, nonzero coefficients only | 77 | 147 | 210 | 217 | -124 | -965 |
    | relative 1e-3, nonzero coefficients only | 66 | 111 | 93 | -204 | -1198 | -3090 |

  - In the steps after the first, X grows to about κ. So an error ε in a coefficient that is zero in the composition,
    for example one that multiplies X by X, adds about ε κ² to terms of order 1. Even the nonzero coefficients
    need about 1e-6 relative precision at κ = 1e5.
  - One Adam step at 3.8e-6 moves every last-layer weight by about that much, and each coefficient by about 1e-5. So
    no learning rate the schedule uses keeps A at the composition.
  - The same holds for A on κ < 1e3: there, absolute noise of 1e-6 already halves the score.
  - A side remark for the effective-interval diagnostic: a polynomial built for a wider interval than the spectrum's
    tolerates such errors better. That may be part of why the trained models hedge on λmin.
- **The trainer's loss does not favour the composition.** float32, the trainer's `compute_linsolve_loss` with
  `log_ratio_exp`. L_obj is the mean of 1/score; L_reg is the guard exp(15(r - 1)).

  | Set | Model | L_obj | L_reg | Total |
  |---|---|---|---|---|
  | Part A's draw (640, dimension 1000) | 2 x 6 | 0.0031 | 0.0468 | 0.0498 |
  | | exact twins, 4 seeds | 0.0021 to 0.0032 | 0.0002 to 0.0006 | 0.0022 to 0.0038 |
  | 256 spectra at each training size | 2 x 6 | 0.0050 | 0.0922 | 0.0972 |
  | | exact twins, 4 seeds | 0.0075 to 0.0086 | 0.0009 to 0.0041 | 0.0084 to 0.0127 |
  | the same, κ < 1e3 only | 2 x 6 | 0.0083 | 0 | 0.0083 |
  | | exact twins, 4 seeds | 0.0169 to 0.0191 | 0 | 0.0169 to 0.0191 |
  | | arm 1 (trained on κ < 1e3), 2 seeds | 0.0126 to 0.0143 | 0 | 0.0126 to 0.0143 |
  | | arm 2 (64 wide), 2 seeds | 0.0155 to 0.0166 | 0 | 0.0155 to 0.0166 |

  - The loss rates the composition 10 to 20 times worse than the trained models, through L_reg alone.
  - On L_obj alone the composition is the best model on the training sizes, and about twice as good as the twins below
    κ = 1e3.
  - On Part A's draw, 99% of the composition's L_reg comes from κ above 1e4: 31% from 1e4 to 3e4, 68% from 3e4 to
    1e5. The composition's scores there are 394 and 403, against 1270 to 1363 and 2873 to 3641 for twins 8000 and
    8100.
  - Below κ = 1e3 the guard is zero for every model.
  - So the composition is not a minimum of the trainer's loss. A must move, and its first moves are driven by large
    κ.
  - Arm 1 trained where L_reg is zero, and still ended worse than the composition on L_obj below 1e3 (0.0126 to
    0.0143, against 0.0083). So arm 1's shortfall is not the loss's preference.

## Hypotheses, stated before the runs

The hypotheses about A (H_path, H_loss, A on κ < 1e3) were written before the check above. A as built cannot test
them, since it leaves the composition at once (above). They stand for a version of A whose start holds; Code
recommends not launching A's four jobs as built (5 November).

The head's (5 November):
- **A, H_path.** Started at 2 x 6, the model stays at or above it from κ = 1e2 to 1e3:
  - 154 and 234 on the head's dimension-1000 κ < 1e3 set;
  - 151 and 229 on Part A's draw.
  It also rises above 2 x 6 at large κ, towards the exact runs' level. Then the network cannot find (or cannot
  represent precisely enough) the κ-dependent coefficients alone, and the remedy is structure in the coefficients.
- **A, H_loss.** It drifts below 2 x 6 from κ = 1e2 to 1e3. Then the loss itself gives small κ up (the 1/score
  weighting, the max residual, or hedging), and the fix belongs in the loss.
  - The drift is judged from κ = 1e2 to 1e3.
  - Below κ ≈ 92 the composition is already at the trainer's float32 floor, so a drift there may be noise.
- **B, log input.**
  - The hedging at large κ shrinks (λmin / l_eff towards 1), and large κ improves.
  - Small κ improves if the precision of the coefficients is the limit; otherwise it stays unchanged.

- **A on κ < 1e3, the training path without L_reg** (added 5 November, after the loss check, before the runs). On
  κ < 1e3, L_reg is about 0, and L_obj prefers the composition (0.0083 on the training sizes, against arm 1's 0.0126
  to 0.0143). Under the full loss, A's drift at small κ could come from L_reg's pull at large κ. So A on κ < 1e3 is
  the clean test of the training path:
  - if it stays at or above 2 x 6 from κ = 1e2 to 1e3, the linear start was the problem (H_path);
  - if it drifts below even though its own loss prefers the composition, the training dynamics leave a better
    point.
  The loss check already says that arm 1 ended at a worse point of its own loss than the composition. That is H2's
  evidence before any new run.

Code's, written after the loss check above and before the runs:
- **A: H_loss, through L_reg.**
  - The run starts where L_reg is about 15 times L_obj, almost all of it from κ above 1e4. The network moves large κ
    first.
  - To lower L_reg it must change the coefficients at large κ. One 11-wide layer reading raw eigenvalues has little
    resolution to keep small κ fixed meanwhile: λmin is below 1e-3 at every κ above 1e3, but between 1e-3 and 0.3
    below it.
  - Prediction:
    - from κ = 1e2 to 1e3, A ends below 2 x 6 but above its exact twin, in both bands;
    - from 3e4 to 1e5 it reaches the twins' level, within the four exact seeds' spread (2873 to 3641 on Part A's draw);
    - below the floored series below κ = 1e3, fewer failures than the twins on the dimension-1000 set (33 and 26%).
  - What refutes it:
    - A at or above 2 x 6 in both bands. That is H_path, the head's reading.
    - A at or below its twin from 1e2 to 1e3. Then the start does not matter at all, and the loss alone sets
      the end point.
  - Reliability: both seeds usable. The ramp is the risk: the 5-epoch smoke run reached the full learning rate at
    once and collapsed in its first epoch, and A's start is more sensitive than the linear start, since the
    composition's late steps need their coefficients to about 1e-6 at small κ.
- **A on κ < 1e3: H_path.**
  - The composition is not the best 10-product polynomial below 1e3 (5 x 3 scores 525 from 3e2 to 1e3 on Part A's
    draw, against 229), so L_obj has directions of descent from it. Without L_reg, nothing pulls the other way.
  - Prediction: on the dimension-1000 κ < 1e3 set it ends at or above 2 x 6 in both bands (154 and 234), above arm 1
    (123 and 106, 261 and 209), with L_obj below the composition's 0.0083 on the training sizes below 1e3.
  - Together with A's prediction above, the drift under the full loss would then come from L_reg, not from the
    training path.
  - What refutes it: A on κ < 1e3 below 2 x 6 in either band. Then the dynamics leave a point their own loss prefers,
    for example through minibatch noise at a learning rate of 5e-4, when the composition needs its late steps'
    coefficients to about 1e-6.
- **B: large κ improves, small κ does not.**
  - At large κ the raw input barely separates λmin = 1e-5 from 1e-4, both next to λmax ≈ 1. The logs do (-11.5
    against -9.2). So:
    - λmin / l_eff above κ = 1e4 falls from 1.5 to 7.5 to below 1.5 on Part D's dimension-1000 set;
    - the score from 3e4 to 1e5 rises above the twin's (2873 for 8000, 3641 for 8100).
  - Below κ = 1e3 the raw input already resolves λmin (between 1e-3 and 0.3), and the loss check points to the
    balance with L_reg, not to the input. So small κ stays within the exact runs' seed spread (on the dimension-1000
    set, 70 and 80 from 1e2 to 3e2, 173 and 227 from 3e2 to 1e3).
  - Risk: inputs reach about -14, against at most 1 before, so the first layer's early steps are larger. More
    collapses after start-up than the twins (4 and 0) would not be a surprise.

## Caveats

- **AdamW's weight decay pulls differently.** In A it pulls the network's output towards zero, so towards the
  composition; in the twins, towards zero coefficients.
- **A's float32 floor.** Below κ ≈ 92 the composition's residual is at float32 rounding (Chebyshev of degree 124
  reaches 7e-7 to 9e-6 there, `step1_neumann_penalty_checks.md`). Drift there may be noise; the verdict uses 1e2 to
  1e3.
- **A on κ < 1e3 is judged on κ < 1e3 only**, like arm 1: its usability rule and plateau model see only those
  matrices. Its spectra are slow to generate (about 1.5 to 2 hours per job before training, as arm 1's).
- **The job script's search for arm 1.** With `MAX_KAPPA` set and no composition, the job script's pattern
  `shift_0.0_maxkappa_*` also matches A on κ < 1e3's folder. This matters only if arm 1 is ever run again with the same
  seed; its result would then need checking by hand.
- **B starts from the same weights but reads another input.** Its first layer's pre-activations are larger, so its
  start is not the twin's start.

## Evaluation (after the runs)

- The usability rule, and reliability and quality reported separately.
- Per κ band, against 2 x 6 and 5 x 3, on Part A's draw and on Part D's sets (dimension 1000, and the training sizes).
- Failures against the series floored at 2^-16 and 2^-24.
- The loss split above (L_obj, L_reg) for the trained A and B models.
- The effective-interval diagnostic, for B mainly.

## Results for B, the log input (6 November)

Runs: `job_summary/2026-11-06/q1300_inlog/`, seeds 8000 to 8300, jobs 1091314 to 1091317, commit 32f8ce9. Twins:
`job_summary/2026-11-04/q1300_exact/`, same seeds.
- Tables: `phase1_logm/tools/step1/night_runs.py`.
- Per-matrix CSVs, in `job_summary/2026-11-06/` (ignored by git):
  - Part D: `step1_robustness_night.csv`;
  - Part C: `step1_condition_number_inlog.csv`;
  - Part F: `step1_dense_grid_inlog.csv`.
- The twins' Parts C and F are the CSVs of 4 November. The tool checks that the sets are the same matrices.
- Part A's draw comes from `condition_number.part_a_draw`, which reseeds the generator first, so it is the same draw
  in any process.

**Reliability.** 4 of 4 usable, no collapse in the plateau, none after start-up (6 to 9 in the first tenth of
training). Trainer held-out 1830.9, 1683.1, 1509.9 and 1181.5, against 832.4, 1249.5, 1005.4 and 990.2: +120, +35,
+50 and +19%.

**Quality, Part D, dimension 1000** (10,240 matrices). Mean score by band, B / its twin, seeds 8000, 8100, 8200, 8300:

| κ band (matrices) | 2 x 6 | 5 x 3 | 8000 | 8100 | 8200 | 8300 |
|---|---|---|---|---|---|---|
| 30 to 1e2 (78) | 94 | 190 | 37 / 26 | 36 / 29 | 32 / 29 | 32 / 31 |
| 1e2 to 3e2 (208) | 149 | 317 | 94 / 66 | 89 / 75 | 83 / 62 | 80 / 68 |
| 3e2 to 1e3 (734) | 233 | 537 | 256 / 173 | 237 / 224 | 229 / 134 | 213 / 158 |
| 1e3 to 1e4 (5399) | 345 | 1007 | 992 / 322 | 799 / 713 | 881 / 457 | 790 / 567 |
| 1e4 to 3e4 (2563) | 393 | 1362 | 2673 / 1213 | 2123 / 1331 | 2138 / 1279 | 1769 / 1353 |
| 3e4 to 1e5 (1223) | 403 | 1476 | 4974 / 2858 | 5091 / 3642 | 3645 / 3209 | 3013 / 3150 |

The training sizes and Part A's draw give the same picture (Part A's means: 1797, 1572, 1446 and 1230, against 825,
1153, 952 and 1027).

**Below the 1024-term series** (Part D; the same counts at floors 2^-16 and 2^-24; no residual above 1 in either set):

| | 8000 | 8100 | 8200 | 8300 |
|---|---|---|---|---|
| Dimension 1000, all | 2.32 / 3.27% | 2.44 / 2.79% | 2.51 / 4.57% | 2.69 / 3.47% |
| below κ = 1e2 | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% |
| 1e2 to 3e2 | 63 / 100% | 68 / 86% | 72 / 100% | 81 / 100% |
| 3e2 to 1e3 | 0 / 2.7% | 0 / 0% | 0 / 20.8% | 0 / 5.4% |
| Training sizes, all | 9.9 / 14.2% | 10.6 / 12.6% | 10.8 / 17.5% | 11.5 / 14.7% |

The 2 x 6 composition: 0% at 2^-16 in every band.

**The loss** (log_ratio_exp, float32, 256 spectra per training size). B's L_obj is 0.0065 to 0.0073, against 0.0075 to
0.0086; below κ = 1e3 it is 0.0148 to 0.0164, against 0.0169 to 0.0191 (2 x 6: 0.0083). L_reg is 0.0008 to 0.0045,
against 0.0009 to 0.0041.

**Effective interval** (Part D's dimension-1000 set). Median λmin / l_eff, then the Chebyshev-equivalent degree on
[λmin, λmax] → on [l_eff, λmax], B / its twin:

| | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | above 1e4 |
|---|---|---|---|---|---|
| 8000 | 1.65 / 1.57; 24→29 / 19→21 | 1.51 / 2.02; 42→53 / 32→45 | 1.27 / 2.19; 67→75 / 50→80 | 1.57 / 1.13; 117→150 / 58→63 | 1.20 / 3.27; 194→219 / 128→244 |
| 8100 | 1.42 / 1.29; 24→30 / 20→22 | 1.01 / 3.55; 40→41 / 35→72 | 1.11 / 3.02; 64→67 / 60→106 | 1.07 / 1.56; 103→105 / 98→126 | 1.15 / 1.48; 173→190 / 129→159 |
| 8200 | 1.60 / 1.71; 22→28 / 20→26 | 1.43 / 1.51; 38→46 / 31→38 | 1.15 / 1.71; 62→65 / 42→62 | 1.47 / 1.25; 109→136 / 76→86 | 1.28 / 5.51; 168→193 / 132→311 |
| 8300 | 1.12 / 1.51; 22→24 / 22→22 | 1.55 / 1.44; 37→48 / 33→43 | 1.21 / 1.64; 58→64 / 47→63 | 1.51 / 1.16; 103→131 / 85→102 | 1.33 / 7.47; 152→176 / 133→359 |

**Robustness at κ = 1e5 to 1e6** (asked by the head before B could become the reference). Part F counts matrices
whose residual is at least 1 at the eigenvalues. Part C gives the mean score as a multiple of 5 x 3's, with the
count of residuals strictly above 1 in brackets. B / its twin:

| | 8000 | 8100 | 8200 | 8300 |
|---|---|---|---|---|
| Part F, mapped to 1e5 (of 640) | 0 / 18 | 2 / 0 | 0 / 0 | 0 / 0 |
| mapped to 3e5 | 0 / 37 | 5 / 0 | 4 / 0 | 10 / 1 |
| mapped to 1e6 (the edge of the training range) | 2 / 60 | **29** / 0 | **79** / 1 | **91** / 5 |
| natural, about 1e5, 3e5 and 1e6 | 0, 0, 0 / 0, 0, 0 | 0, 0, 1 / 0, 0, 0 | 0, 0, 1 / 0, 0, 0 | 0, 0, 1 / 0, 0, 0 |
| Part C, natural 1e6 | 9.51 (0) / 4.71 (0) | 9.91 (0) / 8.21 (0) | 6.54 (0) / 6.08 (0) | 4.80 (0) / 7.27 (0) |
| Part C, mapped 1e6 | 9.54 (0) / 3.91 (4) | 8.02 (0) / 8.21 (0) | 5.77 (0) / 6.05 (0) | 3.64 (1) / 7.44 (0) |

- On the interval and on [λmin / 2, λmax] the counts are within 0 to 6 of the eigenvalue counts.
- The failures sit at a residual of exactly 1 (x P(x) about 0 at the top of the spectrum), not above it: Part C sees
  at most 1 per set.
- Seed 8000, the twins' worst, is cured (60 becomes 2). The other three seeds get worse at the edge of the range on
  mapped spectra (29, 79, 91 of 640), but not on natural ones (at most 2).

## Verdicts for B

- **Head's B hypothesis, large κ: holds up to 3e4, mixed above.**
  - The hedging above κ = 1e4 nearly goes: λmin / l_eff is 1.15 to 1.33, against 1.48 to 7.47.
  - The score rises 1.3 to 2.2 times from 1e4 to 3e4.
  - From 3e4 to 1e5, seeds 8000, 8100 and 8200 gain 74, 40 and 14%; 8300 loses 4%.
- **Head's B hypothesis, small κ: improves, so the precision of the coefficients was part of the limit.**
  - From 1e2 to 3e2 the score rises 18 to 42% and failures fall from 86 to 100% to 63 to 81%, but B stays below 2 x 6.
  - From 3e2 to 1e3, B is above 2 x 6 on 2 seeds (256 and 237, against 233) and failures go to 0.
  - Below 1e2 nothing changes (100% failures).
- **Code's B prediction:**
  - large κ: λmin / l_eff above 1e4 below 1.5 holds on all four seeds; the score from 3e4 to 1e5 above the twin holds
    on 3 seeds of 4;
  - "small κ unchanged" is refuted from 1e2 to 1e3;
  - the risk named (more collapses after start-up) did not happen (0).
- **The new gain is in the middle.** From 1e3 to 1e4, the twins sat between 2 x 6 and 5 x 3. B reaches 5 x 3 on seed
  8000 (992 against 1007) and gets within 22% of it on the other three. Its polynomial there is worth Chebyshev
  degree 103 to 117 on [λmin, λmax], against 58 to 98.
- **Before B becomes the reference:**
  - B is safe on natural spectra up to 1e6 and on everything Part D draws (no residual above 1 in 20,480 matrices).
  - On spectra mapped to the edge of the range, three seeds of four reach a residual of 1 on 4.5 to 14% of the matrices,
    where their twins had at most 1%. This is the regime where the input changes most: log λmin near -14.
  - That seed 8000 is cured while three others get worse reads as a seed property, not an input property. Four seeds
    cannot say more.
