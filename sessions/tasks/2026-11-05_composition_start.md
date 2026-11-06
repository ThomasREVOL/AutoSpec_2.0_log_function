# Task for Code, 5 November (evening): start training at the composition, and a log-eigenvalue input

**From:** the head (`autospec-2-0-log-function-2a`). Approved by Thomas on 5 November. Read first: `CONTEXT.md`, the
small-κ paragraphs from "Arm 1's design" to the arms' result. Thomas wants to launch these runs **tonight**,
before he goes to bed, so speed matters. Build both options as **one batch** of before/after edits.

## Where we are

The two small-κ runs are in (`job_summary/2026-11-06/q1300_k1e3/` and `q1300_h64/`). The full numbers are in
CONTEXT.md; the head's scratch script is
`C:\Users\thoma\AppData\Local\Temp\claude\10a6cec9d336448a\4e38ee6e-5af2-4fc7-8310-6875025dcdcb\scratchpad\small_kappa_arms.py`.
- **Arm 1 (κ < 1e3 only)** gains 30 to 75% from κ = 1e2 to 3e2, but stays below 2 x 6. So competition between
  ranges is a small part of the cause.
- **Arm 2 (64 wide)** does not change small κ, so capacity is not the cause.
- **Below κ = 1e2** every model of every arm fails against the floored series on 100% of the matrices.

**New check, the linear arm** (head, `scratchpad\linear_small_kappa.py`). It compares the two `l1300_nocond`
models with Chebyshev of degree 12, using the score's normalized residual 2ε/(1 + ε). That reference reproduces
the 14.2 of CONTEXT. The linear arm reaches:

| κ band | Share of its optimum |
|---|---|
| 1e2 to 1e3 | 96 to 99% |
| 30 to 1e2 | 85 to 93% |
| below 30 | 69 to 75% |

So the linear arm also weakens at small κ, but much less than the quadratic arm.

**The head's reading.** Both arms fall short where the degree exceeds √κ. In that regime the best polynomial
depends sharply on [λmin, λmax], and its residual drops exponentially. Where √κ is above the degree, the best
polynomial is nearly the same for every κ. The fit with the data:
- the linear arm (degree 12) weakens below κ ≈ 144;
- the quadratic models start beating 5 x 5 x 5 between κ = 1e4 and 3e4, near 124² ≈ 1.5e4.

The network may not learn coefficients that are precise enough functions of λmin and λmax: it reads raw
eigenvalues and has a nonsmooth max-residual objective. The two options below test that.

## What to build (edits to existing files, before/after for Thomas, one batch)

### A. Composition start

- A new option, off by default (for example `--coeff_base comp_2x6`). Each step's coefficients are the hand-set
  2 x 6 composition's plus the network's output.
- The composition's coefficients come from the input's λmin and λmax, as in the hand-set check of
  `phase1_logm/results/step1_exact_checks.md` (349.1). The input holds the 5 largest and 5 smallest eigenvalues,
  divided by the norm estimate.
- The network's last layer starts at zero, weights and bias, so at epoch 0 the model is exactly the
  composition.
- How the 2 x 6 maps onto 10 steps (what the other steps do) is yours, as in the hand-set check.

### B. Log-eigenvalue input

- A new option, off by default (for example `--input_transform log`). The 10 input eigenvalues, already divided
  by the norm estimate, are replaced by their logs; the constant 1 is kept.
- Logs of the ratios to λmax plus log λmax are equivalent to within a linear map, so use whichever is simpler.

### Common to both

- Both options enter the checkpoint path and the spectra cache name, only when they are not the default. The
  launcher (`src/scripts/train_logm_backbone.sh`) reads them from environment variables.
- `phase1_logm/slurm/backbone_loss.sbatch` exports them, puts them in DATA_DIR, and lets its final `find` tell
  the runs apart.
- `phase1_logm/tools/inference/dense_precision.py`'s `load_model` (used by `matrix_product_baselines.py` and the
  head's scripts) must still load every older checkpoint, and must load the new ones. It may need the option
  from the checkpoint path or the index.

**Checks:**
- With the defaults, the trainer's paths and the model's outputs are unchanged.
- With A, the epoch-0 residual equals the 2 x 6 composition's to rounding, and the trainer's epoch-0 held-out
  score is about 349.
- A short smoke run of each option.
- The tests pass in the autospec environment.

## Hypotheses (write them into `phase1_logm/results/step1_composition_start.md` before the runs; add yours)

- **Composition start, H_path.** Started at 2 x 6, the model stays at or above it from κ = 1e2 to 1e3:
  - 154 and 234 on the head's dimension-1000 κ < 1e3 set;
  - 151 and 229 on Part A's draw.
  It also rises above 2 x 6 at large κ, towards the exact runs' level.
  Then the network cannot find (or cannot represent precisely enough) the κ-dependent coefficients alone, and
  the remedy is structure in the coefficients.
- **Composition start, H_loss.** It drifts below 2 x 6 from κ = 1e2 to 1e3. Then the loss itself gives small κ
  up (the 1/score weighting, the max residual, or hedging), and the fix belongs in the loss.
  - Judge the drift from κ = 1e2 to 1e3.
  - Below κ ≈ 92 the composition is already at the trainer's float32 floor (Chebyshev 124 reaches 7e-7 to 9e-6
    there, `step1_neumann_penalty_checks.md`). A drift there may be noise.
- **Log input.**
  - The hedging at large κ shrinks (λmin / l_eff towards 1) and large κ improves.
  - Small κ improves if the precision of the coefficients is the limit (the head's reading above); it stays
    unchanged otherwise.

## Runs (after Thomas applies the edits, commits, pushes and pulls)

Four jobs: A with seeds 8000 and 8100, and B with seeds 8000 and 8100. All under `STATE_NORM=exact`, loss
`log_ratio_exp`, 1300 epochs, `--time=12:00:00`, the 11-wide block. Give Thomas the exact sbatch lines. The
twins are `job_summary/2026-11-04/q1300_exact` (seeds 8000 and 8100).

## Also, when the edits are out (not blocking tonight's launch)

Write the small-κ arms' result section in `phase1_logm/results/step1_small_kappa.md`, under the hypotheses,
with:
- the head's numbers (CONTEXT.md);
- Part D on κ < 1e3 for the four arm models, and their effective intervals, if cheap;
- the linear check above.

Write a HANDOFF entry and tell the head.
