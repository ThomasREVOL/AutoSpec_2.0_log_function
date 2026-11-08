# Step 1: the log input with the penalty at weight 0.3

Written by Code on 6 November. Thomas made the log input the standard configuration on 6 November. These runs decide
the penalty's weight for that configuration and for step 2.

## The runs

- `job_summary/2026-11-06/q1300_inlog_neu03/`, seeds 8000 to 8300: quadratic, exact, log input, loss
  `log_ratio_exp_neu_0.3`, 1300 epochs.
- Twins:
  - `q1300_inlog` (the log input without the penalty; `step1_composition_start.md`), same seeds;
  - `q1300_neu03` (the penalty without the log input; `step1_linear_log_and_neu03.md`), seeds 8000 and 8100.
- Tables from `phase1_logm/tools/step1/night_runs.py`. Per-matrix CSVs in `job_summary/2026-11-06/`, ignored by git:
  - Part D: `step1_robustness_inlog_neu03.csv`;
  - Part C: `step1_condition_number_inlog_neu03.csv`;
  - Part F: `step1_dense_grid_inlog_neu03.csv`.
  Part D's sets are drawn by seed, so they are the same matrices as in `step1_robustness_night.csv`. Part F's mapped
  and natural sets are checked to be the same.
- The start of training: `phase1_logm/tools/step1/startup_trace.py`.

**Hypothesis (head, CONTEXT.md, before the results).** Failures fall below the log input's 2.3 to 2.7% at dimension
1000, large κ is kept, and the edge (κ = 1e6, mapped) is unknown.

## Reliability: 3 of 4 runs learned; seed 8100 did not

| Seed | Rule's verdict | Collapses in the plateau | Held-out (plateau model) | Learned |
|---|---|---|---|---|
| 8000 | usable | 0 | 1196.2 | yes |
| 8100 | usable | 0 | **7.23** | **no** |
| 8200 | usable | 0 | 1584.5 | yes |
| 8300 | usable | 0 | 1166.3 | yes |

None has a collapse after start-up. The log input alone held out 1830.9, 1683.1, 1509.9 and 1181.5.

**Seed 8100 never took off.**
- Its held-out score is 0.04 at epoch 0, 2 to 7 from epoch 20 on, and 7.23 at the plateau.
- It is below the series on 100% of the matrices in every band, on every set. Part C gives 0.01 times 5 x 3.
- The rule calls it usable because it only looks for collapses below 0 (D114).

The trace of the first epochs, against the runs that differ from it by one thing (no gradient norm is logged):

| Epoch | Held-out: log input + w = 0.3, 8100 | log input alone, 8100 | w = 0.3 alone, 8100 | log input + w = 0.3, 8000 |
|---|---|---|---|---|
| 0 | 0.04 | 0.04 | -914 | -853 |
| 10 | 0.29 | 0.13 | 0.27 | 4.2 |
| 20 | 2.3 | -914 (collapse) | 3.7 | 11.2 |
| 50 | 4.9 | 6.4 | 4.4 | 44 |
| 100 | 6.7 | 17.8 | 39 | 198 |
| 150 | 6.6 | 58 | 119 | 242 |
| 300 | 6.8 | 199 | 472 | 752 |
| 1299 | 7.2 | 1680 | 1120 | 1200 |

- All four runs pass through the same low stage: held-out 4 to 8, every matrix below the series, L_reg about 0.65,
  and the penalty about 0.27, its value when ρ ≈ 0 everywhere.
- The other three leave that stage between epochs 20 and 100. Seed 8100 with both changes never does: at epoch 1299
  L_obj is 0.17, L_reg 0.63 and the penalty 0.26. Its new coefficients still grow like the others' (mean |a| 0.62,
  |b| 1.30).
- **Is the penalty what trapped it? Not visibly.**
  - At this stage the penalty is flat in value but not in gradient: 2w(1 - ρ), about 0.6.
  - Both twins of this seed passed the same stage: the log input alone and w = 0.3 alone.
  - One run cannot separate a penalty effect from chance. A rerun of this configuration on seed 8100 and one or two new seeds
    would. (Correction, 7 November: the cluster rerun of seed 8100 is bit-identical to this run, same held-out scores
    at every epoch and the same plateau model, so cluster training is deterministic and a rerun does not give a new
    path; the head's check. The new seeds are the test.)
- **No earlier Phase 1 run sat this low and passed.** Of the 68 quadratic logs in `job_summary` (D117's 26 seeds at
  400 epochs, the 1300-epoch runs, the penalty runs, the arms), the lowest usable plateau median before this one is
  140.6. The only other run this low, seed 6000 at 1300 epochs (D116, 9.67), failed the rule through its collapses.
  A take-off condition would separate them cleanly: for example, a plateau median above the trainer's own Chebyshev
  10 reference (about 12), which every other quadratic run passes by a factor of 10 or more.

The quality numbers below are over the three runs that learned.

## Quality, Part D, dimension 1000 (10,240 matrices)

Log input + w = 0.3 / log input alone, seeds 8000, 8200 and 8300:

| | 8000 | 8200 | 8300 |
|---|---|---|---|
| Below the floored series, all | **2.14** / 2.32% | **2.17** / 2.51% | **2.22** / 2.69% |
| below κ = 1e2 | 100 / 100% | 100 / 100% | 100 / 100% |
| 1e2 to 3e2 | 54 / 63% | 55 / 72% | 58 / 81% |
| 3e2 to 1e3, above 1e3 | 0 / 0% | 0 / 0% | 0 / 0% |
| Training sizes, all | 9.2 / 9.9% | 8.6 / 10.8% | 8.9 / 11.5% |
| Mean score, 1e2 to 3e2 (2 x 6: 149) | 102 / 94 | 101 / 83 | 98 / 80 |
| 3e2 to 1e3 (2 x 6: 233) | 231 / 256 | 227 / 229 | 221 / 213 |
| 1e3 to 1e4 (5 x 3: 1007) | 617 / 992 | 830 / 881 | 724 / 790 |
| 1e4 to 3e4 | 1631 / 2673 | 2222 / 2138 | 1762 / 1769 |
| 3e4 to 1e5 | 3641 / 4974 | 4255 / 3645 | 3204 / 3013 |

- The counts are the same at floors 2^-16 and 2^-24, and there is no residual above 1 in either set.
- Part A's means: 1182, 1511 and 1216, against 1797, 1446 and 1230.
- The loss, 256 per training size: L_obj 0.0061 to 0.0065, against 0.0065 to 0.0073; below κ = 1e3 it is 0.0139 to
  0.0147, against 0.0148 to 0.0164.

## Robustness at κ = 1e5 to 1e6

Part F counts matrices whose residual is at least 1 at the eigenvalues, per 640. Part C gives the mean score as a
multiple of 5 x 3's, with the count of residuals strictly above 1 in brackets. Log input + w = 0.3 / log input alone:

| | 8000 | 8200 | 8300 |
|---|---|---|---|
| Part F, mapped to 1e5 | 0 / 0 | 0 / 0 | 0 / 0 |
| mapped to 3e5 | 0 / 0 | 0 / 4 | 0 / 10 |
| mapped to 1e6 (the edge of the training range) | **0** / 2 | **0** / 79 | **0** / 91 |
| natural, about 1e5, 3e5 and 1e6 | 0, 0, 0 / 0, 0, 0 | 0, 0, 0 / 0, 0, 1 | 0, 0, 1 / 0, 0, 1 |
| Part C, mapped 1e6 | 8.29 (0) / 9.54 (0) | 8.40 (0) / 5.77 (0) | 6.20 (0) / 3.64 (1) |
| Part C, natural 1e6 | 8.48 (0) / 9.51 (0) | 7.93 (0) / 6.54 (0) | 6.36 (1) / 4.80 (0) |

On the interval and on [λmin / 2, λmax], seed 8300 has 1 matrix at the mapped 1e6 set, and the others none.

## Verdicts

- **The head's hypothesis holds on the three runs that learned.**
  - Failures at dimension 1000 are 2.14 to 2.22%, below the log input's 2.32 to 2.69% and at w = 0.3's level without
    the log input (2.21 and 2.24%). From 1e2 to 3e2 they fall from 63 to 81% to 54 to 58%.
  - Below κ = 1e2: 100%, unchanged.
  - Large κ is kept on 2 of 3 seeds. Seed 8000, the log input's best above 1e3, loses 27 to 39% from 1e3 up and now
    scores like the other two.
- **The edge: the penalty removes the log input's edge failures.** At the mapped 1e6 set, 0, 0 and 0 of 640, against
  2, 79 and 91. Part C at 1e6 is 6.2 to 8.5 times 5 x 3.
- **Reliability is the open cost.** One run in four never took off. The logs do not show the penalty as the cause,
  and both of its one-change twins trained. But this is the first Phase 1 run to stay this low, and the rule passed
  it. Two things follow:
  - a rerun of seed 8100 and one or two more seeds before w = 0.3 becomes the default;
  - a take-off condition in the rule (Thomas's decision).

## Replication on seeds 8400 to 8900 (7 November)

Thomas's cluster runs of 6 November: log input plus w = 0.3 (`job_summary/2026-11-07/q1300_inlog_neu03`, with seed 8100
again) and the log input alone (`job_summary/2026-11-07/q1300_inlog`), seeds 8400 to 8900, paired by seed. The start-up
and the stuck seed are in `step1_stuck_seed.md`. Tools: `robustness.py` (Part D), `condition_number.py` (Part C) and
`dense_grid.py` (Part F) on both folders, then new `phase1_logm/tools/step1/paired_eval.py`. Output:
`job_summary/2026-11-07/paired_eval_n7.md` and the `*_n7` CSVs and reports beside it.

- **The 8100 rerun** is the stuck model again (score 7, 100% below the series everywhere), as the head's bit-identity
  check implies.
- **Part D, dimension 1000 (10,240 spectra), below the floored 1024-term series:**

| seed | 8400 | 8500 | 8600 | 8700 | 8800 | 8900 |
|---|---|---|---|---|---|---|
| combined | 2.11% | 2.14% | 2.30% | 2.23% | 2.19% | 2.29% |
| alone | 2.24% | 2.44% | 3.42% | 2.37% | 2.28% | 2.13% |
| combined, κ 1e2 to 3e2 | 52% | 54% | 62% | 58% | 56% | 61% |
| alone, κ 1e2 to 3e2 | 59% | 69% | 100% | 65% | 61% | 53% |

  - Lower with the penalty on 5 of 6 seeds (not 8900). Combined 2.11 to 2.30% (the 6 November three: 2.14 to 2.22%);
    alone 2.13 to 3.42% (6 November: 2.32 to 2.69%). So the small gain in failures replicates.
  - All failures are below κ = 1e3 (100% below 1e2 for every model; alone 8600 also 4.8% from 3e2 to 1e3), except one
    matrix of combined 8700 from 3e4 to 1e5.
  - Training sizes: combined 8.4 to 9.4%, alone 8.9 to 14.1%; lower with the penalty on 5 of 6 (not 8900). A few
    matrices above κ = 1e5 fail at these sizes (0.1 to 0.3%, at most 2 of 759), in both arms.
- **Large κ costs about 10% with the penalty.** Mean score at dimension 1000, κ 3e4 to 1e5, combined against alone: -10,
  -9, +23, -15, -8 and -13% (the +23% is seed 8600, whose alone run is the weakest model). Overall mean: lower on 5 of 6.
  On the training sizes the same pattern. Small κ gains a little: from 1e2 to 3e2, 94 to 102 against 70 to 103.
- **Part F, the edge: the penalty's clean edge does not replicate.** Residual at least 1 at the eigenvalues, per 640,
  mapped to κ = 1e6:

| seed | 8400 | 8500 | 8600 | 8700 | 8800 | 8900 |
|---|---|---|---|---|---|---|
| combined | 0 | 32 | 2 | 51 | 0 | 11 |
| alone | 0 | 51 | 36 | 24 | 36 | 0 |

  - Mapped to 3e5: combined 0, 0, 0, 11, 0, 0; alone 0, 0, 0, 6, 5, 0. Mapped to 1e5: only combined 8700, 2.
  - Natural spectra: at most 2 per set (alone 8600 at 1e6), none for the combined runs.
  - Over the 9 pairs that learned (with 8000, 8200 and 8300 of 6 November: 0, 0, 0 against 2, 79, 91): combined runs
    fail at the edge on 4 of 9 seeds, 96 matrices in total; alone runs on 7 of 9, 319 in total. So the penalty reduces the
    edge failures on average but does not remove them, and on seed 8700 it has more (51 against 24). The 6 November
    reading ("the penalty removes the log input's edge failures") rested on 3 seeds and is withdrawn.
- **Part C at κ = 1e6 mapped**, as a multiple of 5 x 3: combined 9.0, 4.7, 2.4, 4.3, 8.6, 5.9; alone 9.5, 3.3, 4.1, 9.6,
  8.4, 10.3. Lower with the penalty on 4 of 6.
- **Reading.** Over 9 seeds that learned, the penalty at w = 0.3 with the log input gives slightly fewer failures (about
  2.2% against 2.4% at dimension 1000, all below κ = 1e3), costs about 10% at large κ, and reduces the edge failures
  without removing them. With one stuck run in 10 (a chance event, `step1_stuck_seed.md`), it is not a clear improvement
  over the log input alone.
