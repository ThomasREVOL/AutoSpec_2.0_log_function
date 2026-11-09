# Step 2 before the first runs: the float32 floor, the spread of r, and the range threshold (9 November)

Code, at the head's request (9 November). Three measurements for `phase1_logm/DESIGN_STEP2.md` (sections 3 and 5), on
spectra from `generate_linsolve` at the five training sizes, scaled as in training (largest eigenvalue in [1/3, 1]).
Tools: `phase1_logm/tools/step2/floor_and_spread.py` (tables in `job_summary/2026-11-09/step2_floor_and_spread_tables.md`)
and `phase1_logm/tools/step2/range_margin.py` (`job_summary/2026-11-09/step2_range_margin.md`).

## 1. delta_f, the float32 floor: 2^-20 (about 9.5e-7)

Measured as step 1's NEU_FLOOR was. On each spectrum, the Chebyshev interpolant of log of degree 60 on the exact
interval, coefficients in float64, evaluated in float32 (Clenshaw), against log in float64; the root-mean-square error
per eigenvalue. 256 spectra per size.

| κ band | spectra | degree 60, float64 | degree 60, float32 | log λ rounded to float32 | s_1024 |
|---|---|---|---|---|---|
| 1 to 10 | 6 | 7.1e-15 | 6.1e-8 (90%: 8.8e-8) | 3.8e-8 | 1.2e-16 |
| 10 to 100 | 57 | 1.4e-8 | 2.8e-7 (90%: 4.4e-7) | 6.2e-8 | 2.4e-6 |
| 100 to 1e3 | 360 | 2.3e-4 | 2.3e-4 | 7.7e-8 | 1.7e-2 |
| 1e3 and above | 857 | 1.7e-2 to 0.55 | the same | 1e-7 | 0.23 to 1.3 |

(Medians, with the 90th percentile where it matters.)
- Where degree 60 has converged in float64 (κ below 100), float32 evaluation leaves 6e-8 to 4.4e-7 per eigenvalue. The
  target itself, log λ rounded to float32, carries 4e-8 to 1.4e-7.
- **δ_f = 2^-20 ≈ 9.5e-7**, a margin of about 2 over the worst measured float32 floor (90th percentile, κ 10 to 100).
  The 10-step recurrence may lose more to rounding than a Clenshaw sum. If the first runs show the floor binding at
  small κ (every matrix there worse than the reference), 2^-18 is the next value. It is `DELTA_F` in
  `src/utils/logm_loss.py`.
- The floor replaces s_1024's error below κ ≈ 30 (s_1024 is 1.2e-16 at κ below 10, and 2.4e-6 at the median from 10 to
  100).

## 2. The spread of r: the log form is the right one

r = e_rec / e_ser, against s_1024 floored at δ_f, for methods of known quality, over 1,280 spectra (log10 r: minimum,
10th percentile, median, 90th percentile, maximum).

| method | min | 10% | median | 90% | max |
|---|---|---|---|---|---|
| s_11 | 0.69 | 0.97 | 1.88 | 5.05 | 11.5 |
| Chebyshev 11 (exact interval) | -18.5 | 0.21 | 0.58 | 2.65 | 8.59 |
| Chebyshev 36 (exact interval) | -17.5 | -1.71 | -0.93 | -0.39 | 3.5 |
| untrained network, seeds 8000 to 8300 | 7.9 to 8.9 | 8.5 to 9.6 | 9.4 to 10.8 | 12.1 to 13.8 | 17.8 to 21.7 |

Median log10 r by κ band:

| method | 1 to 10 | 10 to 100 | 100 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | 1e5 and above |
|---|---|---|---|---|---|---|
| (spectra) | 6 | 57 | 360 | 520 | 240 | 97 |
| s_11 | 7.6 | 10.5 | 3.6 | 1.8 | 1.1 | 0.83 |
| Chebyshev 11 | -0.6 | 6.1 | 1.6 | 0.53 | 0.26 | 0.20 |
| Chebyshev 36 | -16.9 | -0.65 | -1.43 | -1.04 | -0.60 | -0.38 |

- Even a fixed method of one quality spreads r over about 10 decades across the training spectra, and the untrained
  network over 13 to 14. A loss linear in r (r + w max(0, r − 1)²) would be ruled by the few worst matrices: at the
  start by matrices at r ≈ 1e20, later by the small-κ ones, where the floor makes r ≈ 1e6 to 1e10 for any method at 10
  products. **The measurement argues for the log form**, the one Thomas confirmed; nothing here argues for the form
  without logs.
- The bands show where the difficulty is. At κ below 100 the cost-matched methods are 6 to 10 decades above the floored
  reference: only a much higher degree beats it there (Chebyshev 36 does from κ = 10). Above κ = 1e3, Chebyshev 11 is
  within a factor of 2 to 3 of s_1024. So failures against s_1024 should again sit at small κ (hypothesis 4 of section 8).
- At the start, log r is about 22 to 25 (natural log; log10 r about 10) on every matrix. The penalty 0.3 (log r)² is
  then about 150 to 190, about 7 times the log r term, so it dominates the first epochs. The smoke run (below) went
  through that start without trouble.

## 3. The range threshold τ: 12 decades, with the 10% quantile

R_t = log10( max |q_t| / low |q_t| ) over the real eigenvalues, after each step t of `run_exact` (float64), on 45 healthy
step 1 models under exact (q1300_exact, neu1, neu03, k1e3, h64, the log-input runs with and without the penalty, the 8
normal no-warm-up runs) and 1,152 spectra (512 at dimension 1000, 128 at each training size).

| definition of the low end | largest R_t, 45 healthy models | median of their largest | wrecked w0001 seed 8500 | stuck and 8300 |
|---|---|---|---|---|
| minimum of \|q_t\| | 10.6 | 8.3 | 271 | 5.6 to 6.7 |
| 10% quantile of \|q_t\| | 5.9 | 5.4 | 254 | 5.3 to 5.6 |
| minimum of \|q_t λ\| (the measure of `step1_warmup.md`) | 15.9 | 10.0 | 273 | 5.9 to 8.7 |

Largest R_t per step over the healthy models, with the 10% quantile: 4.4, 3.5, 3.8, 3.3, 3.7, 4.4, 5.1, 4.8, 5.9, 5.6
(steps 1 to 10). With the minimum: 10.6, 9.3, 9.2, 8.1, 8.0, 8.8, 9.0, 9.1, 9.4, 5.9.

- **With the minimum, τ = 12 leaves only 1.4 decades** over the worst healthy model (exact seed 8300, step 1), because a
  root of a state polynomial landing near one eigenvalue makes min |q_t| tiny without any degeneration.
- **With the 10% quantile, τ = 12 leaves 6 decades**, and the wrecked run is at 254. The step 2 trainer counts a
  matrix as degenerate when R_t > 12 with the 10% quantile (`--range_quantile 0.1`, the default), and also logs the
  minimum-based range. The hinge, if it is ever switched on, uses the same definition.
- **A correction.** The draft's "healthy models stay below 7.5 decades" (section 5) came from my median over matrices
  of the |q_t λ| measure on five models (8 November). On the maximum over spectra that measure reaches 15.9, and τ = 12
  would flag healthy models. The trainer does not use that measure.
- These are step 1's states (an inverse); step 2's states approximate other functions. The margin carries over only
  roughly. The first runs' logs (median and maximum of R per evaluation) will show step 2's own healthy range.

## The smoke run (local, 9 November)

`src/train_logm_step2.py`, quadratic arm, seed 8000, 5,000 spectra per size (one batch per size after step 1's subset),
12 epochs (warm-up of 1 epoch), with the edits of `sessions/tasks/2026-11-09_step2_edits.md` applied to a scratch copy.
- References on the held-out half (digits over s_1024): s_11 -1.82 (the take-off line), Chebyshev 11 -0.63, Chebyshev 36
  +0.89.
- The objective goes from -10.8 at epoch 0 to -0.29 at epoch 11. It is above Chebyshev 11 from epoch 6, and worse than
  s_11 on at most 3 of 640 held-out matrices from epoch 2.
- One transient matrix had a range of 39 decades at epoch 1. No other evaluation had a matrix above 12.
- Verdict: usable, took off; `report_backbones.py --check` agrees with `plateau.json`.
