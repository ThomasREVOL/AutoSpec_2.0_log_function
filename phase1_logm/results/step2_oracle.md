# Step 2 oracle check: how much could any spectral input gain this recurrence?

Code (autospec-2-0-log-function-fb), 15 November. Task `sessions/tasks/2026-11-15_oracle.md` (head, approved by Thomas).
Hypotheses written before any run. **The oracle is a diagnostic, not a model:** its coefficients are fitted on each
test matrix's own eigenvalues, so it is an upper bound on what any input could give this recurrence.

## Question

With WK's training, no richer input beats WK on realistic matrices (`step2_wk_inputs.md`). Two explanations:
- **(a)** this 10-step recurrence cannot use a spectrum's shape much;
- **(b)** it could, but the network does not learn to use the information on realistic matrices.

## Method

**Part 1, oracle coefficients** (`phase1_logm/tools/step2/oracle_coeffs.py`, stage `part1`):
- **Parameters:** for each test matrix, the 10 × 13 step coefficients of QuadraticBackbone's recurrence. The recurrence
  is unchanged: exact state rescaling (`run_exact`), the same scaled eigenvalues λ / (2 est) as every evaluation (u
  seeded by the matrix's name for realistic matrices, by Generator 12345 for the built set). Only the network is
  replaced.
- **Objective:** log of the squared error of the recurrence's polynomial at the eigenvalues, in float64. That is the
  log of the squared relative Frobenius error of log A, up to a constant.
- **Starts:** the coefficients that WK (seeds 8000 and 8100) and method 1 (s2int, seeds 8000 and 8100) output for that
  matrix.
- **Optimization:** Adam on all 4 starts, then L-BFGS (strong Wolfe) from the best of them. The oracle is the best of
  the 4 starts and the optimized set, by the float64 diagonal error, so it is never worse than WK there.
- **Flattening:** the loss's decrease over the last fifth of the L-BFGS iterations, reported per matrix.
- **Evaluation:**
  - realistic matrices: the float32 dense recurrence (`apply_quadratic_dense`, as in every realistic evaluation) against
    Q diag(log λ) Qᵀ;
  - built spectra: the float32 diagonal recurrence (as `fixed_accuracy.model_errors` for every arm);
  - the float64 diagonal value too. Where the two disagree, the coefficients rely on cancellation that float32 cannot
    hold.
- **Test sets:** T94's 25 matrices; the 13 held-out matrices of `heldout_dense.py`; a built sample of up to 60 spectra
  per κ band of `kappa_bands.py`'s set (seed 1 for the choice; 366 spectra).
- **Report per κ:** oracle error, oracle / WK, oracle / method 1, the products Chebyshev-PS (true extremes) and ISS-NS
  need to match it, and the oracle against s_1024 below κ = 1e2.

**Part 2, feature ranges** (stage `part2`):
- **Features**, computed from the scaled eigenvalues:
  - the 5+5 input (logs of the 5 largest and 5 smallest);
  - the 4 log moments (C1, WKM);
  - the 8 log quantiles (Q);
  - the 8 log Ritz values with the evaluation probe (R, and the first step of P and WKP).
- **Training reference:** WK's mix, 600 spectra per size (100, 200, 500, 1000, 2000) from the generator and 600 from the
  κ-matched realistic generator, scaled by 2 λmax u, u uniform in [0.5, 1.5] as in training.
- **Per realistic matrix:** its κ neighbourhood in training, |Δ log10 κ| ≤ 0.25 (widened to 0.5 when fewer than 200
  neighbours).
  - Per feature group: is any feature outside the neighbourhood's 1st to 99th percentile?
  - Joint: the distance to the nearest neighbour in the standardized concatenated features, against the neighbourhood's
    own leave-one-out nearest-neighbour distances (flagged above their 99th percentile).

**Part 3 (optional), the best coefficients given the interval only,** fitted on training-mix spectra only, never on a
test matrix:
- per test matrix (`oracle_interval.py`): one coefficient set for that matrix's exact interval and scale, fitted on 128
  spectra of WK's mix set to it;
- on a κ grid (`oracle_grid.py`, the head's addition of 16 November): one set per κ, 20 per decade from 1e2 to 1e5, at
  λmax = 0.5, to test whether these coefficients are a smooth function of κ.

## Hypotheses (before any run)

**The head's:**
1. On realistic matrices at κ = 1e3 to 1e4, oracle / WK is below 0.1. If it is above 0.5, case (a) holds.
2. On built spectra the gap is smaller than on realistic matrices.
3. Part 2: the moments (k ≥ 2) and the Ritz values of most realistic matrices fall outside the training range at the same
   κ, even with the realistic mix (case b).
4. Below κ = 1e2, the oracle beats s_1024 (floored at float32) on most matrices.

**Code's:**
- **C1 (on 1):** a large gain, but not 10 times. Median oracle / WK of 0.1 to 0.3 on realistic matrices at κ = 1e3 to
  1e4.
  - The isolated top and the bunched bulk let a fitted polynomial spend its degree where the eigenvalues are.
  - But the recurrence's polynomials form a restricted, non-convex family, and a local optimizer from WK's start will
    not find its best member. Earlier, the least-squares optimum gained only 1.5 times over Chebyshev at a fixed degree
    on built spectra.
  - Below 0.1 would mean the start was far from what this recurrence can do.
- **C2 (on 2):** agree. On the built sample, oracle / WK is 0.3 to 0.6, twice the realistic ratio or more.
- **C3 (on 3):** partly disagree. The κ-matched mix contains isolated tops and bunched bulks, so at κ ≤ 1e4 fewer than
  half of the realistic matrices fall outside in each group. At κ = 1e5 and 1e6 most do, since training shows realistic
  shapes there only at size 2000. The joint measure flags more than any single group.
- **C4 (on 4):** in float64 the oracle beats s_1024 on most built spectra below κ = 1e2. In float32, which every arm
  uses, it beats s_1024 on fewer than half: below 1e2, s_1024 sits at the float32 floor, and 10 float32 steps lose more
  than that floor.
- **C5 (precision):** at κ ≥ 1e3, the float32 dense and float64 diagonal oracle errors agree within 1.5 times. At κ = 1e2
  the dense error is several times the float64 one.

## Results (final, 16 November 15:55: Parts 1, 2 and 3 on all matrices, the κ grid and its seed 8100 check)

- **Tables:** `job_summary/2026-11-15/oracle/oracle.md` (regenerated with Part 3 on all 38); per-matrix data in
  `oracle_t94.json`, `oracle_heldout.json`, `features.json` and `interval_opt.json` (log `part3_all.log`; the 5-matrix
  run is kept as `interval_opt_partial5.json`); the κ grid in `interval_grid.json` and `grid.log`, and its rerun from
  seed 8100 alone in `interval_grid_s8100.json` and `grid_s8100.log`.
- **Rows** in the `methods_by_kappa.csv` format: `oracle_by_kappa.csv`. The 17 rows (T94, heldout, built; arm "oracle")
  are also appended to `job_summary/2026-11-15/methods_by_kappa.csv`, whose earlier rows are unchanged.
  - Built rows' ratio to method 1: band-median errors on the 366-spectrum sample, not the full set.
- **Run notes:**
  - Part 1 was suspended from about 22:00 to 09:58 while the laptop slept, then resumed; this did not affect the results.
  - Part 3 was stopped after 5 matrices because running it beside Part 1 slowed both. It was rerun alone on all 38 on
    16 November (13:47 to 15:41), with a larger fit budget.

### Part 1 on realistic matrices: the oracle is about 10 times more accurate than WK at κ ≤ 1e4

Median over the matrices at each κ (WK and method 1: median over seeds 8000 and 8100). Errors are relative Frobenius
errors of log A, float32 dense recurrence.

| κ | T94 oracle | T94 oracle / WK | T94 oracle / method 1 | held-out oracle | held-out oracle / WK | held-out oracle / method 1 |
|---|---|---|---|---|---|---|
| 1e2 | 1.9e-6 | 0.04 (0.01 to 0.09) | 0.01 | 8.8e-7 | 0.02 (0.01 to 0.02) | 0.01 |
| 1e3 | 4.9e-5 | 0.09 (0.04 to 0.17) | 0.03 | 4.5e-5 | 0.10 (0.04 to 0.13) | 0.02 |
| 1e4 | 8.7e-4 | 0.10 (0.07 to 0.15) | 0.03 | 4.5e-4 | 0.08 (0.04 to 0.08) | 0.03 |
| 1e5 | 5.8e-3 | 0.15 (0.10 to 0.29) | 0.11 | 9.8e-3 | 0.21 (0.16 to 0.27) | 0.19 |
| 1e6 | 2.9e-2 | 0.25 (0.12 to 0.46) | 0.23 | 5.2e-2 | 0.42 (1 matrix) | 0.41 |

- The oracle beats WK on all 38 matrices.
- **Precision:** float32 dense / float64 diagonal is 1.00 in the median and 1.12 at most, even at κ = 1e2 (1.9e-6 against
  1.8e-6). The oracle's coefficients do not rely on cancellation that float32 cannot hold.
- **Convergence:** in the last fifth of the L-BFGS iterations the error fell by a median of 0.03 to 0.07 digits (at most
  0.38, held-out at κ = 1e2). So the loss has nearly flattened, and the oracle is if anything a slight underestimate of
  what the recurrence can do.
- **Products** Chebyshev-PS (true extremes) and ISS-NS need to match each, median, the same on both test sets within a
  few products:

| κ | oracle: Chebyshev / ISS-NS | WK | method 1 |
|---|---|---|---|
| 1e2 | 13 / 50 to 60 | 10 / 45 | 9 to 10 / 45 |
| 1e3 | 19 / 70 | 16 / 60 | 14 / 50 |
| 1e4 | 27 to 28 / 80 | 20 / 50 | 16 / 45 to 50 |
| 1e5 | 30 to 36 / 100 | 21 to 25 / 60 | 21 / 50 to 60 |
| 1e6 | 38 / 100 | 25 to 26 / 70 | 22 to 24 / 55 to 70 |

  ISS-NS cannot reach the oracle on one matrix (T94's shampoo_R at κ = 1e6) even with its largest configuration (140
  products); that matrix is left out of the median there.

### Part 1 on built spectra: the gap to WK is as large in distribution (refitted 17 November)

> **Refit, 17 November (Code).** Part 1 first fitted the built sample with one L-BFGS on the summed objective of 64
> spectra (`oracle_coeffs.lbfgs_joint`). On the coefficient table (Plan B, `step2_plan_b.md`) that procedure stopped 4
> to 5 times short of separate fits. All 366 spectra were refitted with one L-BFGS per spectrum (`oracle_depth.py
> --sample all`: same starts, same 2000 Adam steps, then 1000 L-BFGS iterations per spectrum; 58 minutes).
> - The refit is better on 364 of 366 spectra (refit / first fit per spectrum: median 0.27, from 0.01 to 2.66; the
>   first fit was better by more than 1.2 times on 2).
> - The table below is the refit. The first fit's records are kept in `job_summary/2026-11-15/oracle/oracle_built_joint.json`
>   (report `oracle_joint.md`). Its band medians were 6.9e-5, 1.1e-4, 2.3e-4, 1.2e-3, 4.2e-3, 8.0e-3, 1.3e-2, with
>   oracle / WK 0.28 to 0.44 and 93% / 12% worse than s_1024 below 1e2 / from 1e2 to 3e2.
> - The 7 "built, oracle" rows of `methods_by_kappa.csv` are replaced by the refit's (the first fit's file:
>   `methods_by_kappa_before_refit.csv`).
> - The realistic-matrix oracle (T94, held-out) used one L-BFGS per matrix and stands, as does Part 3.
> - The fits are still local: the L-BFGS gained a median of 0.02 to 0.07 digits per band over its last fifth (up to
>   0.65), so these errors are upper bounds and the headroom lower bounds.

366 spectra of dimension 1000 (60 per band, 6 above 1e5), float32 diagonal recurrence as every arm on the built set
(refit; first fit's numbers in the box above):

| κ band | oracle | WK | method 1 | oracle / WK | oracle / method 1 | Chebyshev / ISS-NS for oracle (WK) | worse than s_1024: oracle f32 / f64 / WK |
|---|---|---|---|---|---|---|---|
| below 1e2 | 3.0e-6 | 2.0e-4 | 2.8e-4 | 0.02 (0.00 to 0.24) | 0.01 | 10 / 45 (8 / 40) | 58% / 58% / 100% |
| 1e2 to 3e2 | 1.8e-5 | 3.8e-4 | 3.4e-4 | 0.04 (0.01 to 0.19) | 0.05 | 13 / 55 (10 / 45) | 5% / 5% / 28% |
| 3e2 to 1e3 | 3.9e-5 | 5.6e-4 | 8.1e-4 | 0.08 (0.02 to 0.27) | 0.04 | 16 / 60 (13 / 50) | 0 / 0 / 2% |
| 1e3 to 1e4 | 3.6e-4 | 3.7e-3 | 6.5e-3 | 0.09 (0.06 to 0.15) | 0.05 | 22 / 70 (16 / 55) | 0 |
| 1e4 to 3e4 | 1.6e-3 | 1.3e-2 | 1.9e-2 | 0.12 (0.08 to 0.15) | 0.09 | 26 / 80 (17 / 50) | 0 |
| 3e4 to 1e5 | 3.9e-3 | 2.6e-2 | 3.1e-2 | 0.15 (0.10 to 0.22) | 0.13 | 28 / 80 (18 / 50) | 0 |
| above 1e5 | 8.6e-3 | 4.4e-2 | 4.1e-2 | 0.18 (0.17 to 0.22) | 0.20 | 29 / 100 (18 / 52) | 0 |

- The oracle beats WK on every spectrum.
- float32 and float64 agree (median ratio 1.00; at most 3.96 on one spectrum).
- **Below κ = 1e2 (κ = 4 to 100):** the oracle is worse than s_1024 on 35 of 60 spectra (58%), in float32 and float64
  alike; WK on 60 of 60. The side check of `step2_plan_b.md` fitted the same 60 alone and found 32: the fits are local,
  so the count moves by a few between runs. s_1024 sits at the float32 floor on 38 of the 60.
- **Against the coefficient table** (Plan B, built set, other spectra of the same bands): the table's band medians are
  5.6e-5, 1.1e-4, 1.4e-4, 1.1e-3, 4.4e-3, 1.1e-2, 1.8e-2, so oracle / table is about 0.05, 0.16, 0.28, 0.33, 0.36,
  0.35, 0.48. What the shape can add over the table is 3 to 6 times from κ = 1e2 up on built spectra (2.5 to 3.5 on
  realistic matrices at κ ≤ 1e4), and about 20 times below 1e2.

### Part 2: the realistic matrices' features are near the edge of the training range, not outside it

Matrices with any feature of a group outside the training neighbourhood's 1st to 99th percentiles (same κ, WK's mix),
against the same test on 600 fresh spectra of the training mix:

| | 5+5 | moments | quantiles | Ritz values | joint (nearest neighbour above the 99th percentile) | joint nearest-neighbour percentile, median |
|---|---|---|---|---|---|---|
| T94 (25) | 4 | 5 | 2 | 5 | 0 | 93 |
| held-out (13) | 1 | 1 | 1 | 3 | 0 | 89 |
| realistic, share (38) | 13% | 16% | 8% | 21% | 0% | about 90 |
| training mix, fresh draw (600) | 7% | 3% | 3% | 9% | 0% | 52 (realistic half: 75) |

- The shift is real but modest. Moments and Ritz values fall outside 2 to 5 times as often as by chance, yet no matrix
  is outside jointly.
- By κ: at κ = 1e6 the 5+5 and the quantiles flag 2 of 5 T94 matrices; elsewhere at most 3 of 5 in any group (moments,
  T94 κ = 1e3).

### Part 3, all 38 matrices: given only λmin and λmax, the best coefficients beat WK about 5 times at κ ≤ 1e4

The best single coefficient set for each matrix's exact interval, fitted on 128 spectra of WK's mix at that interval
(Adam 600 steps from both WK seeds' coefficients, then L-BFGS 5 × 50).
- **It is fitted on training-mix spectra only, never on the test matrix.** So, unlike the per-matrix oracle, it is a
  valid method in principle (a lookup from the interval to the coefficients, using exactly the information WK uses),
  though no such table has been built yet.
- **Its input is what WK reads in evaluation:** the true extremes after the norm-estimate scaling λ / (2 est), with u
  seeded by the matrix's name.
- **Errors:** float32 dense recurrence on the matrix, as in Part 1. "In distribution" means 128 fresh spectra of WK's mix
  at the same interval.
- **Test before the run:** the task set no numerical hypothesis for Part 3. The test written before this rerun was
  whether the 5-matrix result (WK / interval optimum 1.6 to 5.5) holds on all 38.

Median over the T94 and held-out matrices at each κ (per-matrix ratios, then their median and range):

| κ | matrices | WK | interval optimum | oracle | WK / interval optimum | interval optimum / oracle | share of WK's gap to the oracle closed (digits) | interval optimum / method 1 | in distribution: WK / interval optimum |
|---|---|---|---|---|---|---|---|---|---|
| 1e2 | 8 | 6.4e-5 | 4.2e-6 | 1.7e-6 | 14 (7.6 to 35) | 3.7 (1.2 to 6.1) | 0.72 | 0.03 | 7.2 |
| 1e3 | 8 | 4.7e-4 | 8.3e-5 | 4.7e-5 | 4.9 (3.8 to 8.4) | 2.3 (1.1 to 3.5) | 0.68 | 0.05 | 4.8 |
| 1e4 | 8 | 9.6e-3 | 1.9e-3 | 7.8e-4 | 4.3 (3.2 to 5.1) | 2.9 (1.8 to 4.9) | 0.58 | 0.09 | 3.3 |
| 1e5 | 8 | 3.8e-2 | 1.3e-2 | 8.1e-3 | 3.0 (2.5 to 3.4) | 1.8 (1.4 to 3.0) | 0.66 | 0.26 | 2.8 |
| 1e6 | 6 | 1.2e-1 | 5.7e-2 | 3.2e-2 | 2.1 (1.5 to 2.3) | 1.7 (1.1 to 4.0) | 0.55 | 0.51 | 2.5 |

- **The 5-matrix result holds, and is stronger.** The interval optimum beats WK on all 38 matrices and in distribution
  at all 38 intervals, and beats method 1 on all 38 matrices.
  - At κ ≤ 1e4 it is 5.1 times more accurate than WK in the median (T94 4.6, held-out 7.5), and 19 times more accurate
    than method 1 (interval optimum / method 1 0.053; WK / method 1 is 0.29 to 0.35 there).
  - T94 and held-out agree (separate tables in `oracle.md`).
- **The interval closes most of WK's gap to the oracle:** 55 to 72% of it in digits, per κ (median 0.63 at κ ≤ 1e4).
  The spectrum's shape is worth the rest: the oracle beats the interval optimum 2.3 to 3.7 times at κ ≤ 1e4, and 1.7
  to 1.8 times above.
- **The gain is the same on realistic matrices as in distribution.** On the matrix, WK / interval optimum is 1.12 times
  its value on the training mix (median; 0.62 to 3.06). The network loses about as much on its own training
  distribution as on realistic matrices.
- **Precision:** float32 dense / float64 diagonal is 1.00 in the median and 1.08 at most.
- **Fit budget:** the larger budget (600 Adam steps and 5 L-BFGS rounds, against 400 and 4 in the 5-matrix run) lowered
  those 5 matrices' errors by 6 to 28%. The ordering and the conclusion did not change, but these errors are still upper
  bounds on what an interval-only set can do.

### Part 3b, κ grid: the interval-only coefficients are a smooth function of κ, close to WK's

- **Setup.** 61 values of κ from 1e2 to 1e5, 20 per decade, at λmax = 0.5.
  - Each point is fitted independently on 64 spectra of WK's mix: it starts from both WK seeds' coefficients for that
    interval and keeps the better one, then runs Adam (300 steps) and L-BFGS (3 × 50).
  - Errors are measured on 64 fresh spectra of the mix.
  - At each interior point, the coefficients interpolated linearly in log κ between its two neighbours (1/10 decade
    apart) are evaluated on the same fresh spectra.

| κ | points | fitted / WK: median (range) | interpolated / fitted: median (max) | interpolated / WK: median (max) |
|---|---|---|---|---|
| 1e2 to 1e3 | 20 | 0.30 (0.20 to 0.55) | 1.15 (1.81), 16 points | 0.32 (0.49) |
| 1e3 to 1e4 | 20 | 0.34 (0.31 to 0.37) | 1.21 (2.64) | 0.41 (0.87) |
| 1e4 to 1e5 | 21 | 0.40 (0.35 to 0.44) | 1.02 (1.46) | 0.41 (0.58) |

- **Smooth: yes.** Within one seed's family, interpolation loses 13% at the median (90th percentile 1.32 times, worst
  2.64 at κ ≈ 1.6e3).
  - The coefficient vector moves 1.4% per twentieth of a decade (at most 1.9%).
  - The interpolated coefficients beat WK at all 56 such points: 2.5 times at the median, 1.15 times at worst.
- **The only breaks are artefacts of the two starts.** At κ = 112 and 224 the better start changes seed (seed 8000 from
  112 to 200, seed 8100 elsewhere).
  - The two seeds' solutions are different coefficient sets (step 2's β is about −4 in one and +30 in the other; they
    are 1.9 apart in relative norm).
  - Coefficients interpolated across them diverge.
  - **Check from seed 8100 alone, κ = 100 to 251 (9 points, `interval_grid_s8100.json`): the family is continuous.**
    - Neighbouring sets differ by 1.9 to 2.2% (1.4% median elsewhere on the grid).
    - Interpolation loses 6% at the median and 57% at most (κ = 112 and 126). It stays below WK's error at every interior
      point (interpolated / WK 0.41 median, 0.75 at most).
    - So a table taken from one seed's family has no break there (seed 8100 checked from κ = 100 to 251, seed 8000
      from 112 to 200).
  - **But the two families are not equally good there.** From κ = 112 to 200, seed 8100's fits are 1.5 to 1.9 times
    worse than seed 8000's (5.9e-5 to 9.5e-5 against 3.4e-5 to 6.2e-5). They still beat WK 2.0 to 3.3 times. A table
    from one family therefore gives up to 1.9 times in places, and which family is best can change with κ.
- **The fits stay very close to WK's coefficients,** yet the error falls 2.3 to 5 times.
  - Per coefficient, the median change is 0.1 to 0.3% at κ ≤ 1e3 (90th percentile 1 to 4%), and 2 to 6% at 1e4 to 1e5.
  - So WK has the right function of the interval and misses only its precision, to which the error is very sensitive.
- **Caveats:**
  - The fits are local, from WK's start, so the smoothness partly reflects WK's own smooth map. What the grid shows is
    that a smooth map 2.5 times better than WK exists next to it, not that the interval optimum is unique.
  - The fits are not fully converged, so their errors are upper bounds.
    - At κ = 316 the fitted error is 1.1e-4, against 8.2e-5 and 8.5e-5 at its neighbours.
    - At 11 of the 56 points the interpolated set beats the fitted one, by up to 1.23 times.
    - The fit is sensitive to tiny changes. The seed 8100 check's end point is κ = 251.190 against 251.189 in the
      original grid; from there the L-BFGS path diverged, and the error differs by 1.22 times (9.7e-5 against 8.0e-5).
    - Part 3's per-matrix fits, with a larger budget (128 spectra, 600 Adam steps, 5 L-BFGS rounds), are 2.7 times
      better than the grid's at κ = 1e2 (2.0e-5 against 5.4e-5) and 1.4 times at 1e5. They are level at 1e3 and 1e4.
      (The two draw different spectrum samples, so this is approximate.) So the grid's 2.5 times over WK is a lower
      bound; Part 3 gives 2.8 to 7.2 times in distribution at κ = 1e2 to 1e5.
  - The scale is fixed. Since the interval input gives the true λmax, a table can rescale A to λmax = 0.5 exactly
    (log(cA) = log A + (log c) I), so κ alone indexes it.

### Hypotheses

1. **Head's 1 (oracle / WK below 0.1 at κ = 1e3 to 1e4): holds at the boundary,** with 0.09 and 0.10 on T94 and 0.10
   and 0.08 held-out. Case (a) is clearly refuted: the recurrence is not the limit.
2. **Code's C1 (0.1 to 0.3): refuted on the low side.** The gain is larger than I expected, about 10 times at 1e3 and
   1e4, and 25 to 50 times at 1e2.
3. **Head's 3 (most realistic matrices outside the training range for moments and Ritz values): refuted.** 16% and 21%,
   against 3% and 9% by chance, and none jointly.
4. **Code's C3:** "fewer than half outside at κ ≤ 1e4" holds. "Most outside at 1e5 and 1e6" and "the joint measure flags
   more than any group" are refuted.
5. **Code's C5 (float32 several times worse at κ = 1e2): refuted.** It agrees with float64 within 1.14 times.
6. **Head's 2 (smaller gap on built spectra): refuted after the refit (17 November).** Oracle / WK on built spectra
   is 0.02 to 0.18 per band, 0.09 at κ = 1e3 to 1e4, the same as on realistic matrices there (0.08 to 0.10). **Code's
   C2 (0.3 to 0.6): refuted.** The first fit had given 0.28 to 0.44 ("holds"); that verdict rested on the
   under-converged fit.
7. **Head's 4 (below κ = 1e2 the oracle beats s_1024 on most matrices): refuted.** The oracle is worse than s_1024 on 93%
   of built spectra below 1e2, in float32 and in float64 alike.
   - **Code's C4:** "float64 beats s_1024 on most" is refuted; "float32 beats it on fewer than half" holds (7%).
   - The cause is not float32 precision. Below κ = 1e2 the limit is this recurrence with 10 steps, as far as our
     optimizer can tell (a better basin cannot be excluded).
   - So Oleg's target (beat s_1024 in every band) is out of reach at κ < 1e2 for this 10-step recurrence whatever the
     input. It is within reach from κ = 3e2 up, where the oracle never fails.
   - **Corrected 17 November:** this rested on an under-converged fit (see the correction under "Part 1 on built
     spectra"). Refitted with one L-BFGS per spectrum, the oracle is worse than s_1024 on 32 to 35 of 60 (two runs),
     3 of 14 below κ = 30. Head's 4 is still refuted ("most"), narrowly; the conclusion "out of reach whatever the
     input" is withdrawn.
8. **Part 3 (no numerical hypothesis in the task; the test written before the rerun was whether the 5-matrix result
   holds on all 38): holds, and the gain is larger.** WK / interval optimum is 14, 4.9, 4.3, 3.0 and 2.1 at κ = 1e2 to
   1e6 (5.5, 3.8, 2.9, 2.3 and 1.6 on the 5 matrices), and the interval optimum wins on every matrix.

### Reading

- **The recurrence is not the limit.** With coefficients fitted to the matrix, the same 10 products give about 10 times
  smaller error than WK at κ = 1e3 to 1e4, and 25 to 50 times at 1e2, with no precision problem in float32.
- **The headroom is about 10 times at κ = 1e3 to 1e4, on realistic matrices and in distribution alike** (oracle / WK
  0.08 to 0.10 and 0.09). In distribution it is larger at small κ (about 50 times below 1e2, 25 from 1e2 to 3e2) and
  smaller at large κ (5 to 8 times from 1e4 up). *Corrected 17 November: the first fit of the built sample was
  under-converged and gave "about 3 times".*
- ~~Below κ = 1e2, the recurrence itself is the limit against s_1024.~~ *Withdrawn 17 November: refitted, the oracle
  beats s_1024 on 25 to 28 of 60 spectra below κ = 1e2 (two runs; 11 of 14 below κ = 30).*
- **The inputs are not far out of distribution.** So the failure of richer inputs is not explained by out-of-range
  features.
- **The network's mapping from the interval to the coefficients is where most of the loss is,** on realistic matrices
  and in distribution alike.
  - Given only λmin and λmax, the best coefficients beat WK about 5 times at κ ≤ 1e4 on the 38 realistic matrices (14
    times at 1e2, 2 to 3 times at 1e5 and 1e6). They beat it by about as much on spectra of WK's own training mix.
  - They close 55 to 72% of WK's gap to the per-matrix oracle, in digits.
  - Within one start's family they are a smooth function of κ, within a fraction of a percent to a few percent of WK's
    coefficients. WK has the right function and misses its precision.
  - That is step 1's lesson (the network sets its coefficients imprecisely) at a larger scale than measured before.
- **The spectrum's shape is worth the remaining 1.7 to 3.7 times** (oracle against interval optimum). So far richer
  inputs were measured through WK's imprecise map, so this experiment does not rule them out once the map is precise.
- **The next lever is the network and its training, not the inputs.** Candidates, for Thomas to decide:
  - a coefficient table on log κ, fitted within one start's family and with Part 3's budget; the grid is a first one
    (61 sets, at least 2.5 times better than WK in distribution, interpolation losing 13% at the median);
  - a network distilled from that table;
  - longer training, or a lower learning-rate floor.
- **Not yet a method for the slides.** The interval optimum is fitted at each test matrix's exact interval (on training
  spectra), so it shows what a table could reach. No table has been built and evaluated on the realistic matrices yet.
