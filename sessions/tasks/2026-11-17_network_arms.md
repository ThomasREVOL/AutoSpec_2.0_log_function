# Task (Code): can a network carry the table's precision? Spread initialisation first, then two hidden layers

Head, 17 November evening. Approved by Thomas ("Brief Code to build both runs, spread init first"). Results go in
`phase1_logm/results/step2_plan_b.md`, new section "Network arms: spread initialisation and two hidden layers".

## Why

The table (stage 1) is 3 to 18 times more accurate than every network at realistic κ ≤ 1e4. The capacity check found
the cause: at λmax = 0.5 each step's network (Linear, ReLU, Linear) is a broken line in log κ with one bend per unit
that switches inside the range. WK has only 2 to 11 bends per step, because most units are never on in the range and
get no gradient. Width does not fix it: W256 has about twice the bends and 0.75 of WK's error; W1024 has the most bends
(182 and 262) and is 1.7 to 2 times worse than W256, with a worse training loss (T105, its learning-rate rerun, is
running). So the question is placement and precision of the bends, not their number.

These arms matter if Q24 rules out the table, and because Thomas wants the method to stay a network as far as possible
(AutoSpec's spirit): a precise network base would make stage 3 all networks. Stage 3 still waits on Thomas's go: do not
start it.

## Constraints

- **T105 is running on step2k** (`phase1_logm/slurm/step2k.sbatch`, `src/scripts/train_logm_step2k.sh`,
  `src/train_logm_step2k.py`, `src/train_logm_step2r.py` and their imports): do not modify any of them. New files
  only; if you need a change in a shared module, copy it into a new module.
- Hypotheses (yours, below the head's) written in the results file before any run. Nothing chosen on T94 or the
  held-out matrices.
- At least 2 seeds per arm, both reported (reliability and consistency separately, D114/D145 usability rule).
- Smoke test locally; then give Thomas the exact `sbatch` commands. Concurrency: 4 jobs at once, T105 holds 2, so
  order the commands spread arms first.

## Arm S: spread switch points (first)

**Idea.** Choose the first layer instead of drawing it: every unit's switch point inside the κ range, evenly spread,
so every unit is on for part of the range from the first step and gets gradient.

(Head, as built: Code did not space the knots evenly, because even knots lose 7.6 times below κ = 28. It kept 64 of
the table's rows by backward elimination on training spectra, 13, 15, 15, 10, 5, 5, 1 per decade. Accepted. The
hypotheses below stand; S-random's bend positions therefore come from the table, a weak prior to state for Q24.)

**Input and scale.** As the table: A rescaled with its true λmax to λmax = 0.5 (exact), so the network reads κ alone.
Use log κ (or the interval input at λmax = 0.5, which is equivalent), your choice; say which.

**Two variants, both with the spread first layer (64 units per step, as WK):**
- **S-table:** output layer set so that the network starts equal to the table resampled at its 64 knots (a broken line
  with knots at the switch points reproduces linear interpolation between them exactly; `table_knots.py` already
  resamples at K = 64: within 1.12 times of the full table from κ = 1e2 up for seed 8100's family, 1.94 below). Then
  train end to end with the step 2 loss on WK's κ-matched mix, in stage 2's precision regime (low learning rate,
  large batches, L-BFGS finish). Question: does a network started at table precision keep or improve it?
  - Hazard: the chosen table switches family at κ = 28, and coefficients interpolated across two families diverge.
    No segment may interpolate across the switch (a knot on each side of it, or one family throughout); say what you
    did.
  - "Seeds" here only change the training data order and batches if the start is fixed; say what the seed changes.
- **S-random:** same spread first layer, output layer initialised as WK's, trained with WK's recipe (step2k
  settings: κ-matched mix, lr 5e-4, 1300 epochs). Question: does spreading the switch points alone let ordinary training
  reach the table's precision, with no table as teacher? This is the purer test for Q24.

Choose the knot positions over the table's range (log10 κ from 0.1 to 6.2) and say how you handle the linear term (for
example one unit always on in the range).

## Arm D: two hidden layers (second; Oleg's suggestion, 17 November meeting)

Each step's network Linear, ReLU, Linear, ReLU, Linear, otherwise WK's configuration and recipe (κ-matched mix, interval
input, the usual norm-estimate scaling, lr 5e-4, 1300 epochs). Choose the widths (for example 64 and 64) and state the
parameter count against WK and W256. If W1024 has shown that lr 5e-4 is too large at large sizes, say whether D should
use a smaller one; T105's result may not be back in time, so pick and justify before it.

## Evaluation (as `width_eval.py`)

T94's 25 and the 13 held-out (float32 dense), the built set (10,240), in distribution. Ratios to the table, to WK of
the same seed and to W256 of the same seed; per κ and at κ ≤ 1e4; failures against s_1024 per band (table 17.8% from
1e2 to 3e2); divergences; Chebyshev-PS products to match. Bends per step inside log10 κ ∈ [0.3, 6] (for D, count slope
changes on a fine grid of log κ). Rows into `job_summary/2026-11-15/methods_by_kappa.csv`.

## The head's hypotheses (before any run)

1. **S-table** stays within 1.3 times of the table at realistic κ ≤ 1e4 and on built spectra from κ = 1e2 up (within
   2 times below 1e2), on both seeds. If it does, a network can carry the table's precision once started there.
2. **S-random** uses most of its 64 units in the range (at least 3 times WK's 4 to 22 active units) and beats W256
   (S-random / W256 below 0.8 at realistic κ ≤ 1e4), but stays 1.5 to 3 times above the table: placement helps,
   precision of the slopes still needs the precision regime or the table start.
3. **D** is no better than width: D / W256 between 0.7 and 1.3 at realistic κ ≤ 1e4. Depth adds possible bends, as
   width did, without placing them.
4. A network "carries the table" if it is within 1.3 times of the table at realistic κ ≤ 1e4 on both test families and
   both seeds. Only that would make the table unnecessary for stage 3's base.

## Report

Tell the head when the code is smoke-tested (with the commands for Thomas), and again with the results. HANDOFF entry
as usual.
