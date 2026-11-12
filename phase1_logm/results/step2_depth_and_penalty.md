# Step 2: more and fewer steps (T = 6, 15, 20) and a heavier penalty (w = 1)

Code, 11 November (first 5 runs by autospec-2-0-log-function-a3; completed by -43 with all 8). The runs and their
hypotheses (written before the runs) are in `sessions/tasks/2026-11-10_tonight_runs.md`. Launched 10 November evening at
commit 0548850; quadratic arm, exact, log input, s_1024 floored at 2^-20, 1300 epochs; seeds 8000 and 8100.

- **Tool:** `phase1_logm/tools/step2/t_curve.py`, on the 10,240 spectra of dimension 1000 of `kappa_bands.py`. Tables:
  `job_summary/2026-11-11/step2_t_curve.md` (all 8 runs; `step2_t_curve_partial.md` was the first 5).
- **Baseline:** T = 10 with w = 0.3 is s2_first (`job_summary/2026-11-10/s2_first`, seeds 8000 to 8300).

## Training

| run | take-off epoch | plateau median, digits over s_1024 | plateau range, max (decades) | evaluations with a matrix above τ = 12 | largest training penalty |
|---|---|---|---|---|---|
| T = 6, seed 8000 | 2 | 0.89 | 2.30 | 0 | 72 (epoch 0) |
| T = 6, seed 8100 | 18 | 0.59 | 2.97 | 11 (up to epoch 18) | 156 (epoch 0) |
| T = 10, seed 8000 (s2_first) | 8 | 1.92 | 3.59 | 1 (epoch 116) | 472 (epoch 125) |
| T = 10, seed 8100 (s2_first) | 14 | 2.09 | 3.27 | 13 (up to epoch 13) | 3.3e3 (epoch 4) |
| T = 15, seed 8000 | 18 | 3.11 | 3.99 | 9 (up to epoch 22) | 3.7e4 (epoch 57) |
| T = 15, seed 8100 | 16 | 2.87 | 3.79 | 15 (up to epoch 15) | 5.2e6 (epoch 6) |
| T = 20, seed 8000 | 9 | 3.45 | 4.57 | 17 (the last at epoch 794) | 1.8e8 (epoch 41) |
| T = 20, seed 8100 | 7 | 3.61 | 3.64 | 5 (up to epoch 5) | 2.8e9 (epoch 3) |
| T = 10, w = 1, seed 8000 | 10 | 1.77 | 3.76 | 0 | 705 (epoch 0) |
| T = 10, w = 1, seed 8100 | 23 | 1.46 | 4.03 | 20 (up to epoch 23) | 1.6e4 (epoch 9) |

- All 8 new runs are usable, took off, and have 0 collapses.
- **Deeper recurrences diverge on some training matrices early, then recover.** The training penalty peaks grow with T.
  Nothing degenerates in the plateau (largest range 4.6, against τ = 12), but seed 8000 at T = 20 still had transient
  degenerate states at epoch 794. F35's risk grows with depth, and these runs came through it.

## A. Depth: the learned method's curve of products against accuracy

The learned models' relative Frobenius error of log A (λmax = 1, as in `step2_fixed_accuracy.md`), the median over
seeds of each band's median. Then the products Chebyshev on the exact interval (the true extremes, by Paterson-Stockmeyer)
and ISS-NS need to reach that error, for the median matrix of the band. A recurrence of T steps costs T products.

| κ band | T = 6 | Cheb / ISS | T = 10 (4 seeds) | Cheb / ISS | T = 15 | Cheb / ISS | T = 20 | Cheb / ISS |
|---|---|---|---|---|---|---|---|---|
| below 1e2 | 4.6e-4 | 7 / 35 | 2.4e-4 | 7 / 35 | 2.3e-4 | 7 / 35 | 1.8e-4 | 8 / 40 |
| 1e2 to 3e2 | 2.0e-3 | 8 / 40 | 3.3e-4 | 10 / 45 | 2.9e-4 | 10 / 45 | 1.9e-4 | 10 / 45 |
| 3e2 to 1e3 | 7.4e-3 | 9 / 30 | 7.6e-4 | 14 / 50 | 4.0e-4 | 14 / 50 | 2.2e-4 | 14 / 55 |
| 1e3 to 1e4 | 2.7e-2 | 10 / 35 | 5.4e-3 | 16 / 50 | 1.3e-3 | 18 / 70 | 5.8e-4 | 20 / 70 |
| 1e4 to 3e4 | 5.6e-2 | 12 / 40 | 1.8e-2 | 16 / 50 | 6.3e-3 | 20 / 55 | 3.7e-3 | 23 / 80 |
| 3e4 to 1e5 | 7.7e-2 | 12 / 45 | 3.2e-2 | 18 / 50 | 1.3e-2 | 23 / 60 | 8.7e-3 | 26 / 80 |
| above 1e5 (6 matrices) | 9.2e-2 | 14 / 45 | 4.4e-2 | 18 / 50 | 2.0e-2 | 23 / 60 | 1.5e-2 | 26 / 60 |

Chebyshev's products are searched on a ladder (..., 9, 10, 12, 14, 16, 18, 20, 23, 26, 30, ...), so a count means
"reached at this step of the ladder, not at the one before".

**Chebyshev's products per learned product, from κ = 1e3 up:**

| T | 6 | 10 | 15 | 20 |
|---|---|---|---|---|
| Chebyshev / T | 1.7 to 2.3 | 1.6 to 1.8 | 1.2 to 1.5 | 1.0 to 1.3 |
| ISS-NS / T | 5.8 to 7.5 | 5.0 | 3.7 to 4.7 | 3.0 to 4.0 |

So the advantage over both baselines falls steadily with depth. Below κ = 1e3, Chebyshev is cheaper than the learned
recurrence at T ≥ 10 (7 to 14 products).

Mean digits over s_1024, all bands: T = 6, 0.90 and 0.58; T = 10, 1.93 to 2.16 (4 seeds); T = 15, 3.11 and 2.87;
T = 20, 3.45 and 3.60.

**Hypothesis A1 (the advantage over Chebyshev grows with T, more than 2T Chebyshev products at T = 20 from κ = 1e3):
refuted by its own test.**
- At T = 20 Chebyshev reaches the learned error with 20 to 26 products from κ = 1e3 up, fewer than the line of 30.
- The ratio falls with T over the whole curve, from 1.7 to 2.3 at T = 6 to 1.0 to 1.3 at T = 20.
- **Why.** Each extra step buys less than each extra Chebyshev product. From κ = 1e3 to 1e4, going from T = 10 to 20
  lowers the learned error by about 1 decade, about 0.1 decade per step. Chebyshev covers the same range of error from 16
  to 20 products, about 0.24 decade per product. So training does not use the step's ability to double the degree at each
  step: the learned recurrence gains like a polynomial whose degree grows slowly.

**Hypothesis A2 (fewer failures against s_1024 at T = 15 and 20, from κ = 1e2 to 1e3 first, less below 1e2): holds in
direction, marginally in size.**

Worse than s_1024, paired by seed:

| seed | T | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | above 1e3 | all |
|---|---|---|---|---|---|---|
| 8000 | 6 | 100% | 73.1% | 10.4% | 0.3% | 3.4% |
| 8000 | 10 | 100% | 33.2% | 0.7% | 0 | 1.8% |
| 8000 | 15 | 99.1% | 29.8% | 0.1% | 0 | 1.7% |
| 8000 | 20 | 100% | 24.0% | 0.0% | 0 | 1.5% |
| 8100 | 6 | 100% | 90.4% | 27.9% | 0.2% | 5.1% |
| 8100 | 10 | 100% | 34.1% | 0.3% | 0 | 1.8% |
| 8100 | 15 | 100% | 33.7% | 0.1% | 0 | 1.7% |
| 8100 | 20 | 100% | 29.3% | 0.1% | 0 | 1.7% |

- The drop is all from κ = 1e2 to 1e3, and below 1e2 nothing changes, as predicted. But it is only 0.1 to 0.3 points
  from T = 10 to T = 20: depth alone does not bring the failures near Oleg's 0.1%.

**Hypothesis A3 (T = 6 is worse than T = 10 in every band): holds.**
- Its error is 1.9 to 9.7 times T = 10's, by band.
- Its failures against s_1024 are 3.4 and 5.1%, against 1.8%.
- It gives the curve's low end.

## B. Penalty weight 1 at T = 10 (seeds 8000 and 8100, paired with s2_first)

| κ band | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 | all |
|---|---|---|---|---|---|---|---|
| digits, w = 1 (8000 / 8100) | −3.84 / −4.11 | 0.16 / 0.01 | 1.92 / 1.49 | 2.03 / 1.67 | 1.69 / 1.42 | 1.51 / 1.27 | 1.78 / 1.45 |
| digits, w = 0.3 (8000 / 8100) | −4.11 / −4.24 | 0.37 / 0.32 | 2.25 / 2.35 | 2.23 / 2.36 | 1.77 / 1.98 | 1.54 / 1.77 | 1.93 / 2.08 |
| worse than s_1024, w = 1 | 100% / 100% | 35.6% / 40.4% | 0.1% / 1.6% | 0 / 0 | 0 / 0 | 0 / 0.2% | 1.8% / 2.0% |
| worse than s_1024, w = 0.3 | 100% / 100% | 33.2% / 34.1% | 0.7% / 0.3% | 0 / 0 | 0 / 0 | 0 / 0 | 1.8% / 1.8% |

**Hypothesis B (w = 1 cuts the failures from κ = 1e2 to 1e3 by a third or more, at a cost of 10 to 30% at large κ; no
change below 1e2): refuted on both seeds.**
- From κ = 1e2 to 1e3 the failures are 75 against 74 (seed 8000) and 96 against 73 (seed 8100). The heavier penalty does
  not reduce them, and on seed 8100 it increases them.
- It costs accuracy in every band from 1e2 up: 0.2 to 0.33 digits (8000) and 0.3 to 0.86 digits (8100). Overall it is
  0.15 and 0.63 digits worse.
- Below 1e2 it is 0.13 to 0.27 digits better, but still fails on every matrix, as predicted.

## Reading

- **Depth buys accuracy but not uniformity, and the lead over Chebyshev shrinks with it.**
  - From T = 6 to T = 20, the error falls 3 to 47 times from κ = 1e3 up.
  - Chebyshev with the same spectral information goes from 1.7 to 2.3 times the learned products (T = 6) to 1.0 to 1.3
    times (T = 20).
  - Failures fall from 3.4 to 5.1% (T = 6) to 1.5 to 1.7% (T = 20), all from κ = 1e2 to 1e3; below 1e2 every model
    fails every matrix.
- **A heavier penalty does not help the band it targets, and costs accuracy** (both seeds).
- **So neither depth nor the penalty's weight fixes small κ.** It is the same limit as in step 1: how precisely the network
  sets the coefficients where the best polynomial depends sharply on λmin and λmax.
- Combined with T94 (`step2_realistic_dense.md`): the trained network uses essentially λmin and λmax alone, which is why
  it tracks Chebyshev given the same two numbers.
