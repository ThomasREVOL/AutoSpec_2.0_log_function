# Step 2: more steps (T = 6, 15, 20) and a heavier penalty (w = 1)

Code (autospec-2-0-log-function-a3), 11 November. The runs and their hypotheses (written before the runs) are in
`sessions/tasks/2026-11-10_tonight_runs.md`. Launched 10 November evening at commit 0548850; quadratic arm, exact, log
input, s_1024 floored at 2^-20, 1300 epochs; seeds 8000 and 8100.

- **Tool:** `phase1_logm/tools/step2/t_curve.py`, on the 10,240 spectra of dimension 1000 of `kappa_bands.py`. Tables:
  `job_summary/2026-11-11/step2_t_curve_partial.md`.
- **Baseline:** T = 10 with w = 0.3 is s2_first (`job_summary/2026-11-10/s2_first`, seeds 8000 to 8300).
- **Status (11 November):** 5 of the 8 runs are in. T = 20 (seeds 8000 and 8100), T = 15 (8000) and w = 1 (8000). Still
  running: T = 15 seed 8100, w = 1 seed 8100, and both T = 6 seeds. This file is updated when they land.

## Training

| run | take-off epoch | plateau median, digits over s_1024 | plateau range, max (decades) | evaluations with a matrix above τ = 12 | largest training penalty |
|---|---|---|---|---|---|
| T = 10, w = 0.3, seed 8000 (s2_first) | 8 | 1.92 | 3.59 | 1 (epoch 116) | 472 (epoch 125) |
| T = 10, w = 0.3, seed 8100 (s2_first) | 14 | 2.09 | 3.27 | 13 (up to epoch 13) | 3.3e3 (epoch 4) |
| T = 15, w = 0.3, seed 8000 | 18 | 3.11 | 3.99 | 9 (up to epoch 22) | 3.7e4 (epoch 57) |
| T = 20, w = 0.3, seed 8000 | 9 | 3.45 | 4.57 | 17 (the last at epoch 794) | 1.8e8 (epoch 41) |
| T = 20, w = 0.3, seed 8100 | 7 | 3.61 | 3.64 | 5 (up to epoch 5) | 2.8e9 (epoch 3) |
| T = 10, w = 1, seed 8000 | 10 | 1.77 | 3.76 | 0 | 705 (epoch 0) |

- All 5 are usable, took off, and have 0 collapses.
- **Deeper recurrences diverge on some training matrices early, then recover.** The training penalty spikes are 4 to 6
  orders of magnitude above T = 10's. Seed 8000 at T = 20 still had transient degenerate states at epoch 794.
  Nothing degenerates in the plateau (largest range 4.6, against the 12 of τ), and the final training penalty is
  lower at T = 20 (1.4, against 1.6 at T = 10). F35's risk is real at T = 20, but the runs came through it.

## A. Depth: the learned method's curve of products against accuracy

The learned models' relative Frobenius error of log A (λmax = 1, as in `step2_fixed_accuracy.md`), the median over
seeds of each band's median. Then the products Chebyshev on the exact interval (the true extremes, by Paterson-Stockmeyer)
and ISS-NS need to reach that error, for the median matrix of the band. A recurrence of T steps costs T products.

| κ band | T = 10 (4 seeds) | Chebyshev / ISS-NS | T = 15 (seed 8000) | Chebyshev / ISS-NS | T = 20 (2 seeds) | Chebyshev / ISS-NS |
|---|---|---|---|---|---|---|
| below 1e2 | 2.4e-4 | 7 / 35 | 2.3e-4 | 7 / 35 | 1.8e-4 | 8 / 40 |
| 1e2 to 3e2 | 3.3e-4 | 10 / 45 | 2.5e-4 | 10 / 45 | 1.9e-4 | 10 / 45 |
| 3e2 to 1e3 | 7.6e-4 | 14 / 50 | 3.3e-4 | 14 / 55 | 2.2e-4 | 14 / 55 |
| 1e3 to 1e4 | 5.4e-3 | 16 / 50 | 1.0e-3 | 20 / 70 | 5.8e-4 | 20 / 70 |
| 1e4 to 3e4 | 1.8e-2 | 16 / 50 | 5.9e-3 | 23 / 55 | 3.7e-3 | 23 / 80 |
| 3e4 to 1e5 | 3.2e-2 | 18 / 50 | 1.2e-2 | 23 / 70 | 8.7e-3 | 26 / 80 |
| above 1e5 (6 matrices) | 4.4e-2 | 18 / 50 | 1.8e-2 | 26 / 60 | 1.5e-2 | 26 / 60 |

Chebyshev's products are searched on a ladder (..., 14, 16, 18, 20, 23, 26, 30, ...), so a count means "reached at this
step of the ladder, not at the one before".

Mean digits over s_1024 (per seed), all bands together: T = 10, 1.93 to 2.16 (4 seeds); T = 15, 3.11; T = 20, 3.45 and
3.60. From T = 10 to T = 20 the error falls in every band:

| κ band | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 |
|---|---|---|---|---|---|---|
| error falls by | 1.3 times | 1.7 times | 3.5 times | 9.3 times | 4.9 times | 3.7 times |

**Hypothesis A1 (the advantage over Chebyshev grows with T, more than 2T Chebyshev products at T = 20 from κ = 1e3):
refuted by its own test.**
- At T = 20, Chebyshev reaches the learned error with 20, 23, 26 and 26 products from κ = 1e3 up: fewer than 30.
- Chebyshev's products per learned product are 1.6 to 1.8 at T = 10, 1.3 to 1.7 at T = 15, and 1.0 to 1.3 at T = 20. So
  the advantage shrinks with depth. Below κ = 1e3 Chebyshev is cheaper at every T (7 to 14 products).
- **Why.** Each extra step buys less than each extra Chebyshev product. From κ = 1e3 to 1e4, going from T = 10 to 20
  lowers the learned error by about 1 decade, about 0.1 decade per step. Over the same range of error, Chebyshev goes
  from 16 to 20 products, about 0.24 decade per product.
  - So training does not use the quadratic step's capacity to double the degree at each step. The learned recurrence
    gains like a polynomial whose degree grows slowly.
- Against ISS-NS the ratio also shrinks, from 3.5 to 5 at T = 10 to 2 to 4 at T = 20.

**Hypothesis A2 (fewer failures against s_1024 at T = 15 and 20, from κ = 1e2 to 1e3 first, less below 1e2): holds in
direction, marginally in size.**

Worse than s_1024, paired by seed:

| seed | configuration | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | above 1e3 | all |
|---|---|---|---|---|---|---|
| 8000 | T = 10 | 100% | 33.2% | 0.7% | 0 | 1.8% |
| 8000 | T = 15 | 99.1% | 29.8% | 0.1% | 0 | 1.7% |
| 8000 | T = 20 | 100% | 24.0% | 0.0% | 0 | 1.5% |
| 8100 | T = 10 | 100% | 34.1% | 0.3% | 0 | 1.8% |
| 8100 | T = 20 | 100% | 29.3% | 0.1% | 0 | 1.7% |

- The drop is all from κ = 1e2 to 1e3, as predicted, and below 1e2 nothing changes, as predicted. But it is 0.1 to 0.3
  points overall: depth alone does not bring the failures near Oleg's 0.1%.
- In digits over s_1024 by band, paired by seed, T = 20 gains +0.2 to +0.3 below 1e2, about +0.5 from 1e2 to 3e2,
  +1.0 to +1.2 from 3e2 to 1e3, and +1.0 to +1.8 above 1e3.

**Hypothesis A3 (T = 6 worse everywhere):** waits on the T = 6 runs.

## B. Penalty weight 1 at T = 10 (seed 8000; seed 8100 still running)

Paired with s2_first's seed 8000 (w = 0.3):

| κ band | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 | all |
|---|---|---|---|---|---|---|---|
| digits over s_1024, w = 1 | −3.84 | 0.16 | 1.92 | 2.03 | 1.69 | 1.51 | 1.78 |
| digits over s_1024, w = 0.3 | −4.11 | 0.37 | 2.25 | 2.23 | 1.77 | 1.54 | 1.93 |
| worse than s_1024, w = 1 | 100% | 35.6% (74) | 0.1% (1) | 0 | 0 | 0 | 1.8% |
| worse than s_1024, w = 0.3 | 100% | 33.2% (69) | 0.7% (5) | 0 | 0 | 0 | 1.8% |

**Hypothesis B (w = 1 cuts the failures from κ = 1e2 to 1e3 by a third or more, at a cost of 10 to 30% at large κ; no
change below 1e2): refuted on seed 8000.**
- From κ = 1e2 to 1e3 the failures are 75 matrices against 74, so the penalty does not reduce them.
- The cost is not where predicted:
  - from 1e2 to 1e4, w = 1 is 0.2 to 0.33 digits worse (a Frobenius error 1.3 to 1.5 times larger);
  - from 1e4 up it is only 0 to 0.08 worse (0 to 10%).
- Below 1e2 it is slightly better (+0.27 digits), but still fails on every matrix, as predicted.
- One seed. Seed 8100 decides whether this holds.

## Reading so far

- **Depth buys accuracy but not uniformity, and not a growing lead over Chebyshev.**
  - From T = 10 to T = 20, the error falls 4 to 9 times from κ = 1e3 up and 1.3 to 3.5 times below. The failures fall by
    0.1 to 0.3 points.
  - Chebyshev with the same spectral information needs 1.0 to 1.3 times the learned products at T = 20, against 1.6 to
    1.8 at T = 10.
- **A heavier penalty does not help the band it targets** (one seed), and costs accuracy from κ = 1e2 to 1e4.
- **So the small-κ failures are not fixed by depth or by the penalty's weight.** It is the same limit as in step 1:
  how precisely the network sets the coefficients where the best polynomial depends sharply on λmin and λmax.
